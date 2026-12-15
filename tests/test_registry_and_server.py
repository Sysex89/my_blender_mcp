from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mcp.types import ImageContent, TextContent

from mcp_server.compact import CompactOptions, CompactSerializer
from mcp_server.config import ServerConfig
from mcp_server.ipc_client import IPCClientError
from mcp_server.registry import TOOL_SPECS, build_mcp_tools, dispatch_tool_call
from mcp_server.server import (
    CTX_RESOURCE_URI,
    SKILLS_INDEX_URI,
    _load_config,
    create_server,
)


class _FakeIPCClient:
    def __init__(self, handler: Any | None = None, *, rev: int = 3) -> None:
        self.handler = handler
        self.latest_rev = rev
        self.calls: list[tuple[str, dict[str, Any], int | None, str | None]] = []

    async def call(
        self,
        op: str,
        args: dict[str, Any],
        *,
        expected_rev: int | None = None,
        undo_label: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        self.calls.append((op, args, expected_rev, undo_label))
        if self.handler is not None:
            return self.handler(op, args, expected_rev, undo_label)
        return {"id": "req_1", "ok": True, "rev": self.latest_rev, "data": {"echo": op}}


def test_build_mcp_tools_default_and_filtering():
    cfg_all = ServerConfig()
    tools = build_mcp_tools(TOOL_SPECS, cfg_all)
    names = {t.name for t in tools}
    assert len(tools) == 15
    assert "scene.batch" in names
    assert "curve.manage" in names
    assert "armature.edit" in names
    assert "anim.keyframe" in names

    # Lean batch schema stays small & Draft-07 safe
    batch_tool = next(t for t in tools if t.name == "scene.batch")
    assert "$defs" not in batch_tool.input_schema
    assert batch_tool.input_schema["properties"]["steps"]["maxItems"] == cfg_all.max_batch_steps

    # read_only exposes only the 4 non-mutating tools
    cfg_ro = ServerConfig(read_only=True)
    ro_names = {t.name for t in build_mcp_tools(TOOL_SPECS, cfg_ro)}
    assert ro_names == {"scene.inspect", "spatial.verify", "viewport.capture", "history.undo"}

    # Subset of toolsets
    cfg_core = ServerConfig(enabled_toolsets=["core", "verify"])
    core_names = {t.name for t in build_mcp_tools(TOOL_SPECS, cfg_core)}
    assert core_names == {"scene.inspect", "scene.batch", "object.manage", "history.undo", "spatial.verify"}


@pytest.mark.asyncio
async def test_dispatch_tool_call_policies_and_validation(tmp_path: Path):
    spec_by_name = {s.name: s for s in TOOL_SPECS}
    audit_path = tmp_path / "audit.jsonl"
    cfg = ServerConfig(
        read_only=False,
        require_expected_rev=True,
        max_batch_steps=2,
        workspace_roots=[tmp_path],
        audit_log=audit_path,
    )
    ser = CompactSerializer(CompactOptions.from_config(cfg))
    fake_ipc = _FakeIPCClient(rev=5)

    # 1. Unknown tool
    res = await dispatch_tool_call("nope.tool", {}, spec_by_name, fake_ipc, ser, 5, cfg=cfg)
    assert res.is_error is True
    assert json.loads(res.content[0].text)["error"]["code"] == "ERR_NOT_FOUND"

    # 2. Validation error on bad args
    res = await dispatch_tool_call(
        "mesh.create", {"name": "", "spec": {"primitive": "box"}}, spec_by_name, fake_ipc, ser, 5, cfg=cfg
    )
    assert res.is_error is True
    assert json.loads(res.content[0].text)["error"]["code"] == "ERR_VALIDATION"

    # 3. require_expected_rev blocks mutating call without expected_rev
    res = await dispatch_tool_call(
        "mesh.create",
        {"name": "BoxA", "spec": {"primitive": "box", "dims": [1.0, 1.0, 1.0]}},
        spec_by_name,
        fake_ipc,
        ser,
        5,
        cfg=cfg,
    )
    assert res.is_error is True
    assert json.loads(res.content[0].text)["error"]["code"] == "ERR_VALIDATION"
    assert len(fake_ipc.calls) == 0

    # 4. Valid mutating call strips wire "id" and forwards expected_rev + undo_label
    res = await dispatch_tool_call(
        "mesh.create",
        {
            "name": "BoxA",
            "expected_rev": 5,
            "undo_label": "Add BoxA",
            "spec": {"primitive": "box", "dims": [1.0, 1.0, 1.0]},
        },
        spec_by_name,
        fake_ipc,
        ser,
        5,
        cfg=cfg,
    )
    assert res.is_error is False
    assert fake_ipc.calls[-1][0] == "mesh.create"
    assert fake_ipc.calls[-1][2] == 5
    assert fake_ipc.calls[-1][3] == "Add BoxA"
    assert "expected_rev" not in fake_ipc.calls[-1][1]

    # 5. max_batch_steps enforcement
    step = {"op": "mesh.create", "args": {"name": "B", "spec": {"primitive": "box"}}}
    res = await dispatch_tool_call(
        "scene.batch",
        {"expected_rev": 5, "steps": [step, step, step]},
        spec_by_name,
        fake_ipc,
        ser,
        5,
        cfg=cfg,
    )
    assert res.is_error is True
    assert json.loads(res.content[0].text)["error"]["code"] == "ERR_LIMIT_EXCEEDED"

    # 6. workspace_roots injected for io.transfer
    res = await dispatch_tool_call(
        "io.transfer",
        {"expected_rev": 5, "direction": "export", "format": "glb", "path": "out.glb"},
        spec_by_name,
        fake_ipc,
        ser,
        5,
        cfg=cfg,
    )
    assert res.is_error is False
    assert fake_ipc.calls[-1][1]["_workspace_roots"] == [str(tmp_path)]

    # 7. Audit log recorded valid JSONL lines
    lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 6
    parsed_last = json.loads(lines[-1])
    assert parsed_last["op"] == "io.transfer" and parsed_last["ok"] is True


@pytest.mark.asyncio
async def test_dispatch_read_only_history_guard_dry_run_and_viewport_image():
    spec_by_name = {s.name: s for s in TOOL_SPECS}

    # Read-only blocks mutating tools and history.undo(action="undo"), allows inspect_stack
    cfg_ro = ServerConfig(read_only=True)
    ser = CompactSerializer(CompactOptions.from_config(cfg_ro))
    fake_ipc = _FakeIPCClient(rev=2)

    r_mut = await dispatch_tool_call(
        "mesh.create",
        {"name": "X", "spec": {"primitive": "box"}},
        spec_by_name,
        fake_ipc,
        ser,
        2,
        cfg=cfg_ro,
    )
    assert r_mut.is_error is True
    assert json.loads(r_mut.content[0].text)["error"]["code"] == "ERR_SANDBOX_DENIED"

    r_undo = await dispatch_tool_call(
        "history.undo", {"action": "undo", "steps": 1}, spec_by_name, fake_ipc, ser, 2, cfg=cfg_ro
    )
    assert r_undo.is_error is True
    assert json.loads(r_undo.content[0].text)["error"]["code"] == "ERR_SANDBOX_DENIED"

    r_inspect = await dispatch_tool_call(
        "history.undo", {"action": "inspect_stack"}, spec_by_name, fake_ipc, ser, 2, cfg=cfg_ro
    )
    assert r_inspect.is_error is False

    # Dry-run validate skips IPC call
    cfg_dry = ServerConfig(dry_run_validate=True)
    dry_ipc = _FakeIPCClient(rev=2)
    r_dry = await dispatch_tool_call(
        "mesh.create",
        {"name": "DryBox", "spec": {"primitive": "box"}},
        spec_by_name,
        dry_ipc,
        CompactSerializer(CompactOptions.from_config(cfg_dry)),
        2,
        cfg=cfg_dry,
    )
    assert r_dry.is_error is False
    assert len(dry_ipc.calls) == 0
    assert json.loads(r_dry.content[0].text)["data"]["dry_run"] is True

    # viewport.capture extracts data_b64 into ImageContent
    def _vp_handler(_op: str, _args: dict[str, Any], _rev: int | None, _lbl: str | None) -> dict[str, Any]:
        return {
            "id": "req_vp",
            "ok": True,
            "rev": 2,
            "data": {
                "mime_type": "image/webp",
                "width": 320,
                "height": 240,
                "data_b64": "UklGRg==",
            },
        }

    vp_ipc = _FakeIPCClient(handler=_vp_handler, rev=2)
    r_vp = await dispatch_tool_call(
        "viewport.capture",
        {"width": 320, "height": 240},
        spec_by_name,
        vp_ipc,
        CompactSerializer(CompactOptions.from_config(ServerConfig())),
        2,
        cfg=ServerConfig(),
    )
    assert r_vp.is_error is False
    assert len(r_vp.content) == 2
    assert isinstance(r_vp.content[0], TextContent)
    assert isinstance(r_vp.content[1], ImageContent)
    assert r_vp.content[1].data == "UklGRg=="
    assert r_vp.content[1].mime_type == "image/webp"
    assert "data_b64" not in json.loads(r_vp.content[0].text)["data"]

    # IPCClientError maps cleanly to ERR_DISCONNECTED
    def _boom(*_a: Any) -> dict[str, Any]:
        raise IPCClientError("ERR_DISCONNECTED", "Blender closed", hint="Restart Blender.")

    err_ipc = _FakeIPCClient(handler=_boom, rev=9)
    r_err = await dispatch_tool_call(
        "scene.inspect",
        {"scope": "scene_tree"},
        spec_by_name,
        err_ipc,
        CompactSerializer(CompactOptions.from_config(ServerConfig())),
        9,
        cfg=ServerConfig(),
    )
    assert r_err.is_error is True
    err_body = json.loads(r_err.content[0].text)
    assert err_body["error"]["code"] == "ERR_DISCONNECTED"
    assert err_body["error"]["hint"] == "Restart Blender."


def test_create_server_and_cli_config_parsing(tmp_path: Path):
    cfg = _load_config(
        [
            "--no-compact",
            "--read-only",
            "--workspace-root",
            str(tmp_path),
            "--dry-run-validate",
        ]
    )
    assert cfg.compact is False
    assert cfg.read_only is True
    assert cfg.workspace_roots == [tmp_path]
    assert cfg.dry_run_validate is True

    mcp_app, ipc_client = create_server(cfg)
    assert mcp_app.name == "blender-mcp"
    assert ipc_client.cfg == cfg
    assert CTX_RESOURCE_URI == "blender://context/active"
    assert SKILLS_INDEX_URI == "blender://skills/index"


@pytest.mark.asyncio
async def test_mcp_protocol_in_memory_roundtrip():
    import anyio
    from mcp.client.session import ClientSession
    from mcp.shared.memory import create_client_server_memory_streams

    cfg = ServerConfig(dry_run_validate=True)
    mcp_app, _ipc_client = create_server(cfg)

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
                init_res = await session.initialize()
                assert init_res.server_info.name == "blender-mcp"

                tools_res = await session.list_tools()
                assert len(tools_res.tools) == 15

                res_list = await session.list_resources()
                uris = {str(r.uri) for r in res_list.resources}
                assert "blender://context/active" in uris
                assert "blender://skills/index" in uris
                assert "blender://skills/hard_surface_bevel" in uris

                skill_read = await session.read_resource("blender://skills/hard_surface_bevel")
                assert "Hard-Surface Bevel" in skill_read.contents[0].text

                call_res = await session.call_tool(
                    "mesh.create",
                    {"name": "ProtoBox", "spec": {"primitive": "box", "dims": [1.0, 1.0, 1.0]}},
                )
                assert call_res.is_error is False
                payload = json.loads(call_res.content[0].text)
                assert payload["ok"] is True
                assert payload["data"]["dry_run"] is True

            tg.cancel_scope.cancel()
