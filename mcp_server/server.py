from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ListResourcesResult,
    ListResourceTemplatesResult,
    ListToolsResult,
    PaginatedRequestParams,
    ReadResourceRequestParams,
    ReadResourceResult,
    Resource,
    ResourceTemplate,
    TextResourceContents,
)

from .compact import CompactOptions, CompactSerializer
from .config import ServerConfig
from .ipc_client import BlenderIPCClient, IPCClientError
from .registry import TOOL_SPECS, ToolSpec, build_mcp_tools, dispatch_tool_call
from .skills import SkillRegistry

CTX_RESOURCE_URI = "blender://context/active"
SKILLS_INDEX_URI = "blender://skills/index"


def create_bridge(
    cfg: ServerConfig,
    *,
    get_session: Any | None = None,
) -> tuple[BlenderIPCClient, CompactSerializer]:
    serializer = CompactSerializer(CompactOptions.from_config(cfg))

    async def _on_ctx_changed(rev: int, _ctx: dict[str, Any]) -> None:
        if cfg.ctx_delivery not in ("both", "resource_push"):
            return
        if get_session is None:
            return
        session = get_session()
        if session is None:
            return
        try:
            await session.send_resource_updated(CTX_RESOURCE_URI)
        except Exception:
            pass

    def _on_reconnect() -> None:
        # Force full active_context snapshot on the first tool call after reconnect
        serializer.reset_session()

    client = BlenderIPCClient(
        config=cfg,
        on_ctx_changed=_on_ctx_changed,
        on_reconnect=_on_reconnect,
    )
    return client, serializer


def list_skill_resources(
    registry: SkillRegistry,
    cfg: ServerConfig,
    ipc_client: BlenderIPCClient,
) -> list[Resource]:
    resources = [
        Resource(
            uri=SKILLS_INDEX_URI,
            name="Blender Workflow Skills Index",
            description="Context-filtered index of procedural modeling, node, and UV playbooks.",
            mime_type="application/json",
        )
    ]
    for doc, _ in registry.list_eligible(
        cfg,
        blender_version=ipc_client.blender_version,
        active_ctx=ipc_client.latest_ctx,
    ):
        resources.append(
            Resource(
                uri=doc.uri,
                name=doc.meta.id,
                description=doc.meta.summary,
                mime_type="text/markdown",
            )
        )
    return resources


def read_skill_resource(
    uri: str,
    registry: SkillRegistry,
    cfg: ServerConfig,
    ipc_client: BlenderIPCClient,
) -> tuple[str, str]:
    """Returns (content, mime_type)."""
    if uri == SKILLS_INDEX_URI:
        text = registry.render_index(
            cfg,
            blender_version=ipc_client.blender_version,
            active_ctx=ipc_client.latest_ctx,
        )
        return text, "application/json"

    prefix = "blender://skills/"
    if uri.startswith(prefix):
        skill_id = uri.removeprefix(prefix)
        doc = registry.get(skill_id, cfg, blender_version=ipc_client.blender_version)
        if doc is None:
            raise KeyError(f"Skill '{skill_id}' not found or disabled by current server policy.")
        return doc.body, "text/markdown"

    raise KeyError(f"Unsupported skill URI: '{uri}'")


def create_server(cfg: ServerConfig) -> tuple[Server, BlenderIPCClient]:
    active_session: list[Any] = [None]
    ipc_client, serializer = create_bridge(cfg, get_session=lambda: active_session[0])

    bundled_skills_dir = Path(__file__).resolve().parent / "skills"
    skill_registry = SkillRegistry(
        bundled_dir=bundled_skills_dir,
        extra_dirs=cfg.skills_dirs,
    )

    spec_by_name: dict[str, ToolSpec] = {spec.name: spec for spec in TOOL_SPECS}

    async def _on_list_tools(
        ctx: ServerRequestContext[Any],
        _params: PaginatedRequestParams | None,
    ) -> ListToolsResult:
        active_session[0] = ctx.session
        return ListToolsResult(tools=build_mcp_tools(TOOL_SPECS, cfg))

    async def _on_call_tool(
        ctx: ServerRequestContext[Any],
        params: CallToolRequestParams,
    ) -> CallToolResult:
        active_session[0] = ctx.session
        return await dispatch_tool_call(
            name=params.name,
            arguments=dict(params.arguments or {}),
            spec_by_name=spec_by_name,
            ipc_client=ipc_client,
            serializer=serializer,
            current_rev=ipc_client.latest_rev,
            cfg=cfg,
        )

    async def _on_list_resources(
        ctx: ServerRequestContext[Any],
        _params: PaginatedRequestParams | None,
    ) -> ListResourcesResult:
        active_session[0] = ctx.session
        resources: list[Resource] = [
            Resource(
                uri=CTX_RESOURCE_URI,
                name="Active Blender Context",
                description="Live ambient Blender state (mode, active object, selection, cursor, frame, View3D).",
                mime_type="application/json",
            )
        ]
        resources.extend(list_skill_resources(skill_registry, cfg, ipc_client))
        return ListResourcesResult(resources=resources)

    async def _on_list_resource_templates(
        ctx: ServerRequestContext[Any],
        _params: PaginatedRequestParams | None,
    ) -> ListResourceTemplatesResult:
        active_session[0] = ctx.session
        return ListResourceTemplatesResult(
            resource_templates=[
                ResourceTemplate(
                    uri_template="blender://skills/{skill_id}",
                    name="Blender Workflow Skill Playbook",
                    description="On-demand Markdown playbook for a specific Blender workflow.",
                    mime_type="text/markdown",
                )
            ]
        )

    async def _on_read_resource(
        ctx: ServerRequestContext[Any],
        params: ReadResourceRequestParams,
    ) -> ReadResourceResult:
        active_session[0] = ctx.session
        uri_str = str(params.uri)
        if uri_str == CTX_RESOURCE_URI:
            if ipc_client.latest_ctx is None:
                try:
                    await ipc_client.call("ping", {})
                except IPCClientError:
                    pass
            payload = ipc_client.latest_ctx or {
                "rev": ipc_client.latest_rev,
                "connected": ipc_client.connected,
            }
            return ReadResourceResult(
                contents=[
                    TextResourceContents(
                        uri=CTX_RESOURCE_URI,
                        text=json.dumps(payload, separators=(",", ":")),
                        mime_type="application/json",
                    )
                ]
            )

        content, mime = read_skill_resource(uri_str, skill_registry, cfg, ipc_client)
        return ReadResourceResult(
            contents=[
                TextResourceContents(
                    uri=uri_str,
                    text=content,
                    mime_type=mime,
                )
            ]
        )

    mcp_app = Server(
        "blender-mcp",
        version="0.1.0",
        on_list_tools=_on_list_tools,
        on_call_tool=_on_call_tool,
        on_list_resources=_on_list_resources,
        on_list_resource_templates=_on_list_resource_templates,
        on_read_resource=_on_read_resource,
    )
    return mcp_app, ipc_client


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="blender-mcp", description="Blender MCP server")
    parser.add_argument("--compact", dest="compact", action="store_true", default=None)
    parser.add_argument("--no-compact", dest="compact", action="store_false")
    parser.add_argument("--read-only", dest="read_only", action="store_true", default=None)
    parser.add_argument("--ipc-endpoint", type=str, default=None)
    parser.add_argument("--headless-blender-bin", type=Path, default=None)
    parser.add_argument("--headless-startup-blend", type=Path, default=None)
    parser.add_argument("--workspace-root", dest="workspace_roots", action="append", type=Path, default=None)
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default=None)
    parser.add_argument("--http-host", type=str, default=None)
    parser.add_argument("--http-port", type=int, default=None)
    parser.add_argument("--dry-run-validate", dest="dry_run_validate", action="store_true", default=None)
    return parser.parse_args(argv)


def _load_config(argv: list[str] | None = None) -> ServerConfig:
    cli = _parse_cli_args(argv)
    overrides: dict[str, Any] = {}
    for key in (
        "compact",
        "read_only",
        "ipc_endpoint",
        "headless_blender_bin",
        "headless_startup_blend",
        "workspace_roots",
        "transport",
        "http_host",
        "http_port",
        "dry_run_validate",
    ):
        val = getattr(cli, key)
        if val is not None:
            overrides[key] = val
    return ServerConfig(**overrides)


async def _run_stdio(cfg: ServerConfig) -> None:
    mcp_app, ipc_client = create_server(cfg)
    await ipc_client.start()
    try:
        async with stdio_server() as (read_stream, write_stream):
            await mcp_app.run(
                read_stream,
                write_stream,
                mcp_app.create_initialization_options(),
            )
    finally:
        await ipc_client.close()


def main(argv: list[str] | None = None) -> int:
    cfg = _load_config(argv)
    if cfg.transport != "stdio":
        print(
            f"[blender-mcp] Transport '{cfg.transport}' is not enabled in this runner; use --transport stdio.",
            file=sys.stderr,
        )
        return 2
    asyncio.run(_run_stdio(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
