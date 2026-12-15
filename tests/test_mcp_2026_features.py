from __future__ import annotations

import json
from typing import Any

import anyio
import httpx2
import jsonschema
import pytest

from mcp.client.session import ClientSession
from mcp.shared.memory import create_client_server_memory_streams

from mcp_server.compact import CompactOptions, CompactSerializer
from mcp_server.config import ServerConfig
from mcp_server.registry import (
    TOOL_RESPONSE_OUTPUT_SCHEMA,
    TOOL_SPECS,
    build_mcp_tools,
    build_tool_result,
)
from mcp_server.schemas.common import ActiveContext, ActiveObjectSummary, ErrorDetail, ToolResponse
from mcp_server.server import (
    CTX_RESOURCE_URI,
    _load_config,
    create_server,
    create_streamable_http_app,
)


def test_tool_annotations_and_output_schema():
    tools = {t.name: t for t in build_mcp_tools(TOOL_SPECS, ServerConfig())}
    assert len(tools) == 15

    # Read-only tools
    for ro_name in ("scene.inspect", "spatial.verify", "viewport.capture"):
        ann = tools[ro_name].annotations
        assert ann is not None
        assert ann.read_only_hint is True
        assert ann.destructive_hint is False
        assert ann.idempotent_hint is True
        assert ann.open_world_hint is False

    # Additive mesh.create is non-destructive
    mc_ann = tools["mesh.create"].annotations
    assert mc_ann is not None
    assert mc_ann.read_only_hint is False
    assert mc_ann.destructive_hint is False

    # io.transfer interacts with host filesystem -> open_world_hint=True
    io_ann = tools["io.transfer"].annotations
    assert io_ann is not None
    assert io_ann.open_world_hint is True
    assert io_ann.destructive_hint is True

    # Every tool exposes output_schema by default
    for t in tools.values():
        assert t.output_schema == TOOL_RESPONSE_OUTPUT_SCHEMA

    # read_only mode flips history.undo annotation to read-only / non-destructive
    ro_tools = {t.name: t for t in build_mcp_tools(TOOL_SPECS, ServerConfig(read_only=True))}
    hu_ann = ro_tools["history.undo"].annotations
    assert hu_ann is not None
    assert hu_ann.read_only_hint is True
    assert hu_ann.destructive_hint is False

    # Disabling structured content omits output_schema
    no_sc_tools = build_mcp_tools(TOOL_SPECS, ServerConfig(emit_structured_content=False))
    assert all(t.output_schema is None for t in no_sc_tools)


def test_structured_content_schema_validation_and_single_pass_rev_collapse():
    ser = CompactSerializer(CompactOptions(enabled=True))
    ctx = ActiveContext(
        rev=4,
        mode="OBJECT",
        active=ActiveObjectSummary(
            name="Housing",
            type="MESH",
            dims=(0.2, 0.15, 0.1),
            loc=(0.0, 0.0, 0.05),
            scale_applied=True,
        ),
        selected=["Housing"],
        selected_total=1,
        cursor=(0.0, 0.0, 0.0),
        frame=1,
        unit_system="METRIC",
        unit_scale=1.0,
    )

    # First call must emit full ctx (verifies to_mcp_payload does NOT double-serialize!)
    r1 = build_tool_result(
        "viewport.capture",
        ToolResponse(
            ok=True,
            rev=4,
            data={"mime_type": "image/webp", "width": 320, "height": 240, "data_b64": "UklGRg=="},
            ctx=ctx,
        ),
        ser,
    )
    assert r1.is_error is False
    assert r1.structured_content is not None
    jsonschema.validate(instance=r1.structured_content, schema=TOOL_RESPONSE_OUTPUT_SCHEMA)
    assert "active" in r1.structured_content["ctx"]
    assert "data_b64" not in r1.structured_content["data"]
    assert json.loads(r1.content[0].text) == r1.structured_content

    # Second call at same rev collapses ctx cleanly
    r2 = build_tool_result(
        "scene.inspect",
        ToolResponse(ok=True, rev=4, data={"objects": []}, ctx=ctx),
        ser,
    )
    assert r2.structured_content is not None
    jsonschema.validate(instance=r2.structured_content, schema=TOOL_RESPONSE_OUTPUT_SCHEMA)
    assert r2.structured_content["ctx"] == {"rev": 4, "unchanged": True}

    # Error response also validates against output_schema
    r_err = build_tool_result(
        "mesh.create",
        ToolResponse(
            ok=False,
            rev=4,
            error=ErrorDetail(code="ERR_VALIDATION", message="Invalid dims", rolled_back=True),
            ctx=ctx,
        ),
        ser,
    )
    assert r_err.is_error is True
    assert r_err.structured_content is not None
    jsonschema.validate(instance=r_err.structured_content, schema=TOOL_RESPONSE_OUTPUT_SCHEMA)
    assert r_err.structured_content["error"]["code"] == "ERR_VALIDATION"


@pytest.mark.asyncio
async def test_mcp_cache_hints_subscriptions_and_progress_notifications():
    cfg = ServerConfig(dry_run_validate=True)
    mcp_app, _ipc = create_server(cfg, manage_ipc_lifespan=True)

    async with create_client_server_memory_streams() as (client_streams, server_streams):
        client_read, client_write = client_streams
        server_read, server_write = server_streams

        async with anyio.create_task_group() as tg:
            tg.start_soon(
                mcp_app.run,
                server_read,
                server_write,
                mcp_app.create_initialization_options(),
            )
            async with ClientSession(client_read, client_write) as session:
                await session.initialize()

                # CacheHint configured on server; annotations exposed on tools/list
                assert mcp_app.cache_hints["tools/list"].ttl_ms == 60_000
                tools_res = await session.list_tools()
                assert any(t.annotations and t.annotations.read_only_hint for t in tools_res.tools)

                # Resource subscribe & unsubscribe on active context
                await session.subscribe_resource(CTX_RESOURCE_URI)
                await session.unsubscribe_resource(CTX_RESOURCE_URI)

                # Progress notifications emitted on call_tool when client passes progress_callback
                progress_events: list[tuple[float, float | None, str | None]] = []

                async def _on_progress(progress: float, total: float | None, message: str | None) -> None:
                    progress_events.append((progress, total, message))

                call_res = await session.call_tool(
                    "scene.batch",
                    {
                        "steps": [
                            {"op": "mesh.create", "args": {"name": "A", "spec": {"primitive": "box"}}},
                            {"op": "mesh.create", "args": {"name": "B", "spec": {"primitive": "box"}}},
                        ]
                    },
                    progress_callback=_on_progress,
                )
                assert call_res.is_error is False
                assert call_res.structured_content is not None
                jsonschema.validate(instance=call_res.structured_content, schema=TOOL_RESPONSE_OUTPUT_SCHEMA)
                assert len(progress_events) == 2
                assert progress_events[0][0] == 0.0 and progress_events[0][1] == 2.0
                assert progress_events[1][0] == 2.0 and progress_events[1][1] == 2.0

            tg.cancel_scope.cancel()


@pytest.mark.asyncio
async def test_streamable_http_stateless_endpoint():
    cfg = _load_config(
        [
            "--transport",
            "streamable-http",
            "--stateless-http",
            "--dry-run-validate",
        ]
    )
    assert cfg.transport == "streamable-http"
    assert cfg.stateless_http is True

    asgi_app, mcp_app, _ipc = create_streamable_http_app(cfg, manage_ipc_lifespan=True)
    assert mcp_app.get_tool_input_schema is not None
    assert mcp_app.get_tool_input_schema("mesh.create") is not None

    # Drive the Starlette lifespan + Streamable HTTP /mcp POST directly in-process
    async with asgi_app.router.lifespan_context(asgi_app):
        transport = httpx2.ASGITransport(app=asgi_app)
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "Host": "127.0.0.1:8765",
        }
        async with httpx2.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as http:
            # 1. Initialize
            r_init = await http.post(
                "/mcp",
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "pytest-client", "version": "1.0"},
                    },
                },
            )
            assert r_init.status_code == 200
            init_body = r_init.json()
            assert init_body["result"]["serverInfo"]["name"] == "blender-mcp"

            # 2. List tools over Streamable HTTP
            r_tools = await http.post(
                "/mcp",
                headers=headers,
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            )
            assert r_tools.status_code == 200
            tools_body = r_tools.json()["result"]
            assert len(tools_body["tools"]) == 15
            assert tools_body["tools"][0]["outputSchema"] == TOOL_RESPONSE_OUTPUT_SCHEMA

            # 3. Call tool over Streamable HTTP and verify structuredContent
            r_call = await http.post(
                "/mcp",
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "mesh.create",
                        "arguments": {"name": "HttpBox", "spec": {"primitive": "box"}},
                    },
                },
            )
            assert r_call.status_code == 200
            call_body = r_call.json()["result"]
            assert call_body["isError"] is False
            assert call_body["structuredContent"]["ok"] is True
            assert call_body["structuredContent"]["data"]["dry_run"] is True

            # 4. 2026-07-28 stateless request with Mcp-Method header returns CacheHint (ttlMs/cacheScope)
            r_v2 = await http.post(
                "/mcp",
                headers={
                    **headers,
                    "MCP-Protocol-Version": "2026-07-28",
                    "Mcp-Method": "tools/list",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/list",
                    "params": {
                        "_meta": {
                            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                            "io.modelcontextprotocol/clientCapabilities": {},
                        }
                    },
                },
            )
            assert r_v2.status_code == 200
            v2_result = r_v2.json()["result"]
            assert v2_result["ttlMs"] == 60_000
            assert v2_result["cacheScope"] == "private"
            assert len(v2_result["tools"]) == 15
