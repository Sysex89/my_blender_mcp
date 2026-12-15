from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import AnyUrl, CallToolResult, Resource, ResourceTemplate, Tool

from .compact import CompactOptions, CompactSerializer
from .config import ServerConfig
from .ipc_client import BlenderIPCClient, IPCClientError
from .registry import TOOL_SPECS, ToolSpec, build_mcp_tools, dispatch_tool_call
from .skills import SkillRegistry

CTX_RESOURCE_URI = AnyUrl("blender://context/active")
SKILLS_INDEX_URI = AnyUrl("blender://skills/index")


def create_bridge(mcp_app: Server, cfg: ServerConfig) -> tuple[BlenderIPCClient, CompactSerializer]:
    serializer = CompactSerializer(CompactOptions.from_config(cfg))

    async def _on_ctx_changed(rev: int, _ctx: dict[str, Any]) -> None:
        if cfg.ctx_delivery not in ("both", "resource_push"):
            return
        # Notify subscribed MCP hosts when the user clicks or switches modes in Blender
        try:
            session = mcp_app.request_context.session
            await session.send_resource_updated(CTX_RESOURCE_URI)
        except LookupError:
            pass  # No active request session bound yet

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
            mimeType="application/json",
        )
    ]
    for doc, _ in registry.list_eligible(
        cfg,
        blender_version=ipc_client.blender_version,
        active_ctx=ipc_client.latest_ctx,
    ):
        resources.append(
            Resource(
                uri=AnyUrl(doc.uri),
                name=doc.meta.id,
                description=doc.meta.summary,
                mimeType="text/markdown",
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
    if uri == "blender://skills/index":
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
    mcp_app = Server("blender-mcp")
    ipc_client, serializer = create_bridge(mcp_app, cfg)

    bundled_skills_dir = Path(__file__).resolve().parent / "skills"
    skill_registry = SkillRegistry(
        bundled_dir=bundled_skills_dir,
        extra_dirs=cfg.skills_dirs,
    )

    spec_by_name: dict[str, ToolSpec] = {spec.name: spec for spec in TOOL_SPECS}

    @mcp_app.list_tools()
    async def _list_tools() -> list[Tool]:
        return build_mcp_tools(TOOL_SPECS, cfg)

    @mcp_app.call_tool()
    async def _call_tool(name: str, arguments: dict[str, Any] | None) -> CallToolResult:
        return await dispatch_tool_call(
            name=name,
            arguments=arguments or {},
            spec_by_name=spec_by_name,
            ipc_client=ipc_client,
            serializer=serializer,
            current_rev=ipc_client.latest_rev,
            cfg=cfg,
        )

    @mcp_app.list_resources()
    async def _list_resources() -> list[Resource]:
        resources: list[Resource] = [
            Resource(
                uri=CTX_RESOURCE_URI,
                name="Active Blender Context",
                description="Live ambient Blender state (mode, active object, selection, cursor, frame, View3D).",
                mimeType="application/json",
            )
        ]
        resources.extend(list_skill_resources(skill_registry, cfg, ipc_client))
        return resources

    @mcp_app.list_resource_templates()
    async def _list_resource_templates() -> list[ResourceTemplate]:
        return [
            ResourceTemplate(
                uriTemplate="blender://skills/{skill_id}",
                name="Blender Workflow Skill Playbook",
                description="On-demand Markdown playbook for a specific Blender workflow.",
                mimeType="text/markdown",
            )
        ]

    @mcp_app.read_resource()
    async def _read_resource(uri: AnyUrl) -> str:
        uri_str = str(uri)
        if uri_str == "blender://context/active":
            if ipc_client.latest_ctx is None:
                try:
                    await ipc_client.call("ping", {})
                except IPCClientError:
                    pass
            payload = ipc_client.latest_ctx or {"rev": ipc_client.latest_rev, "connected": ipc_client.connected}
            return json.dumps(payload, separators=(",", ":"))

        content, _mime = read_skill_resource(uri_str, skill_registry, cfg, ipc_client)
        return content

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
