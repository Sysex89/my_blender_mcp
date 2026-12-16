from __future__ import annotations

import argparse
import asyncio
import json
import weakref
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from mcp.server import CacheHint, Server, ServerRequestContext
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import MCPError
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    EmptyResult,
    ListResourcesResult,
    ListResourceTemplatesResult,
    ListToolsResult,
    PaginatedRequestParams,
    ReadResourceRequestParams,
    ReadResourceResult,
    Resource,
    ResourceTemplate,
    SubscribeRequestParams,
    TextResourceContents,
    UnsubscribeRequestParams,
)

from .compact import CompactOptions, CompactSerializer
from .config import ServerConfig
from .ipc_client import BlenderIPCClient, IPCClientError
from .registry import TOOL_SPECS, ToolSpec, build_mcp_tools, dispatch_tool_call
from .skills import SkillRegistry

CTX_RESOURCE_URI = "blender://context/active"
SKILLS_INDEX_URI = "blender://skills/index"


def _extract_progress_token(meta: Any) -> str | int | None:
    if meta is None:
        return None
    if isinstance(meta, dict):
        tok = meta.get("progress_token")
        if tok is None:
            tok = meta.get("progressToken")
        return tok if isinstance(tok, (str, int)) and not isinstance(tok, bool) else None
    tok = getattr(meta, "progress_token", None)
    return tok if isinstance(tok, (str, int)) and not isinstance(tok, bool) else None


def create_bridge(
    cfg: ServerConfig,
    *,
    get_sessions: Any | None = None,
    on_session_error: Any | None = None,
    on_reconnect_extra: Any | None = None,
) -> tuple[BlenderIPCClient, CompactSerializer]:
    serializer = CompactSerializer(CompactOptions.from_config(cfg))

    async def _notify_sessions() -> None:
        if get_sessions is None:
            return
        for session in list(get_sessions()):
            try:
                await session.send_resource_updated(CTX_RESOURCE_URI)
            except Exception:
                if on_session_error is not None:
                    try:
                        on_session_error(session)
                    except Exception:
                        pass

    async def _on_ctx_changed(rev: int, _ctx: dict[str, Any]) -> None:
        if cfg.ctx_delivery not in ("both", "resource_push"):
            return
        if get_sessions is None:
            return
        asyncio.create_task(_notify_sessions(), name="blender-mcp-ctx-push")

    def _on_reconnect() -> None:
        # Force full active_context snapshot on the first tool call after reconnect
        serializer.reset_session()
        if on_reconnect_extra is not None:
            on_reconnect_extra()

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


def create_server(
    cfg: ServerConfig,
    *,
    manage_ipc_lifespan: bool = True,
) -> tuple[Server[Any], BlenderIPCClient]:
    active_sessions: weakref.WeakSet[Any] = weakref.WeakSet()
    subscribed_ctx_sessions: weakref.WeakSet[Any] = weakref.WeakSet()
    session_serializers: weakref.WeakKeyDictionary[Any, CompactSerializer] = weakref.WeakKeyDictionary()
    compact_opts = CompactOptions.from_config(cfg)

    def _track_session(session: Any) -> None:
        if session is None:
            return
        try:
            active_sessions.add(session)
        except TypeError:
            pass

    def _get_serializer(session: Any, default_ser: CompactSerializer) -> CompactSerializer:
        if cfg.stateless_http or session is None:
            return CompactSerializer(compact_opts)
        try:
            ser = session_serializers.get(session)
            if ser is None:
                ser = CompactSerializer(compact_opts)
                session_serializers[session] = ser
            return ser
        except TypeError:
            return default_ser

    def _target_sessions() -> list[Any]:
        return list(subscribed_ctx_sessions)

    def _prune_session(session: Any) -> None:
        subscribed_ctx_sessions.discard(session)
        active_sessions.discard(session)

    def _reset_all_serializers() -> None:
        for ser in list(session_serializers.values()):
            ser.reset_session()

    ipc_client, default_serializer = create_bridge(
        cfg,
        get_sessions=_target_sessions,
        on_session_error=_prune_session,
        on_reconnect_extra=_reset_all_serializers,
    )

    bundled_skills_dir = Path(__file__).resolve().parent / "skills"
    skill_registry = SkillRegistry(
        bundled_dir=bundled_skills_dir,
        extra_dirs=cfg.skills_dirs,
    )

    spec_by_name: dict[str, ToolSpec] = {spec.name: spec for spec in TOOL_SPECS}
    cached_tools = build_mcp_tools(TOOL_SPECS, cfg)
    tool_schemas_by_name: dict[str, dict[str, Any]] = {
        t.name: t.input_schema for t in cached_tools
    }

    @asynccontextmanager
    async def _lifespan(_server: Server[Any]) -> AsyncIterator[dict[str, Any]]:
        if manage_ipc_lifespan and not cfg.dry_run_validate:
            await ipc_client.start()
        try:
            yield {"ipc_client": ipc_client, "config": cfg}
        finally:
            if manage_ipc_lifespan:
                await ipc_client.close()

    async def _on_list_tools(
        ctx: ServerRequestContext[Any],
        _params: PaginatedRequestParams | None,
    ) -> ListToolsResult:
        _track_session(ctx.session)
        return ListToolsResult(tools=cached_tools)

    async def _on_call_tool(
        ctx: ServerRequestContext[Any],
        params: CallToolRequestParams,
    ) -> CallToolResult:
        _track_session(ctx.session)
        ser = _get_serializer(ctx.session, default_serializer)
        args = dict(params.arguments or {})
        progress_token = _extract_progress_token(ctx.meta)
        total_units = (
            float(len(args["steps"]))
            if params.name == "scene.batch" and isinstance(args.get("steps"), list) and args["steps"]
            else 1.0
        )

        if progress_token is not None:
            try:
                await ctx.session.send_progress_notification(
                    progress_token=progress_token,
                    progress=0.0,
                    total=total_units,
                    message=f"Executing {params.name}",
                )
            except Exception:
                pass

        result = await dispatch_tool_call(
            name=params.name,
            arguments=args,
            spec_by_name=spec_by_name,
            ipc_client=ipc_client,
            serializer=ser,
            current_rev=ipc_client.latest_rev,
            cfg=cfg,
        )

        if progress_token is not None:
            try:
                await ctx.session.send_progress_notification(
                    progress_token=progress_token,
                    progress=total_units,
                    total=total_units,
                    message=f"Completed {params.name}" if not result.is_error else f"Failed {params.name}",
                )
            except Exception:
                pass

        return result

    async def _on_list_resources(
        ctx: ServerRequestContext[Any],
        _params: PaginatedRequestParams | None,
    ) -> ListResourcesResult:
        _track_session(ctx.session)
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
        _track_session(ctx.session)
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
        _track_session(ctx.session)
        uri_str = str(params.uri)
        if uri_str == CTX_RESOURCE_URI:
            if ipc_client.latest_ctx is None and not cfg.dry_run_validate:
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

        try:
            content, mime = read_skill_resource(uri_str, skill_registry, cfg, ipc_client)
        except KeyError as exc:
            raise MCPError(code=-32002, message=str(exc)) from exc
        return ReadResourceResult(
            contents=[
                TextResourceContents(
                    uri=uri_str,
                    text=content,
                    mime_type=mime,
                )
            ]
        )

    async def _on_subscribe_resource(
        ctx: ServerRequestContext[Any],
        params: SubscribeRequestParams,
    ) -> EmptyResult:
        _track_session(ctx.session)
        if str(params.uri) == CTX_RESOURCE_URI and ctx.session is not None:
            try:
                subscribed_ctx_sessions.add(ctx.session)
            except TypeError:
                pass
        return EmptyResult()

    async def _on_unsubscribe_resource(
        ctx: ServerRequestContext[Any],
        params: UnsubscribeRequestParams,
    ) -> EmptyResult:
        if str(params.uri) == CTX_RESOURCE_URI:
            subscribed_ctx_sessions.discard(ctx.session)
        return EmptyResult()

    mcp_app: Server[Any] = Server(
        "blender-mcp",
        version="0.1.0",
        title="Blender MCP Server",
        description="Transactional, schema-validated MCP server for Blender 4.2+ and 5.x.",
        cache_hints={
            "tools/list": CacheHint(ttl_ms=60_000, scope="private"),
            "resources/templates/list": CacheHint(ttl_ms=60_000, scope="private"),
        },
        lifespan=_lifespan,
        get_tool_input_schema=tool_schemas_by_name.get,
        on_list_tools=_on_list_tools,
        on_call_tool=_on_call_tool,
        on_list_resources=_on_list_resources,
        on_list_resource_templates=_on_list_resource_templates,
        on_read_resource=_on_read_resource,
        on_subscribe_resource=_on_subscribe_resource,
        on_unsubscribe_resource=_on_unsubscribe_resource,
    )
    return mcp_app, ipc_client


def create_streamable_http_app(
    cfg: ServerConfig,
    *,
    streamable_http_path: str = "/mcp",
    manage_ipc_lifespan: bool = True,
) -> tuple[Any, Server[Any], BlenderIPCClient]:
    """Builds a Starlette ASGI app serving MCP over Streamable HTTP (2026 spec)."""
    mcp_app, ipc_client = create_server(cfg, manage_ipc_lifespan=manage_ipc_lifespan)
    asgi_app = mcp_app.streamable_http_app(
        streamable_http_path=streamable_http_path,
        json_response=True,
        stateless_http=cfg.stateless_http,
        host=cfg.http_host,
    )
    return asgi_app, mcp_app, ipc_client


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
    parser.add_argument("--stateless-http", dest="stateless_http", action="store_true", default=None)
    parser.add_argument(
        "--no-structured-content",
        dest="emit_structured_content",
        action="store_false",
        default=None,
    )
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
        "stateless_http",
        "emit_structured_content",
        "dry_run_validate",
    ):
        val = getattr(cli, key)
        if val is not None:
            overrides[key] = val
    return ServerConfig(**overrides)


async def _run_stdio(cfg: ServerConfig) -> None:
    mcp_app, _ipc_client = create_server(cfg, manage_ipc_lifespan=True)
    async with stdio_server() as (read_stream, write_stream):
        await mcp_app.run(
            read_stream,
            write_stream,
            mcp_app.create_initialization_options(),
        )


def _run_streamable_http(cfg: ServerConfig) -> None:
    import uvicorn

    asgi_app, _mcp_app, _ipc_client = create_streamable_http_app(cfg, manage_ipc_lifespan=True)
    uvicorn.run(asgi_app, host=cfg.http_host, port=cfg.http_port)


def main(argv: list[str] | None = None) -> int:
    cfg = _load_config(argv)
    if cfg.transport == "streamable-http":
        _run_streamable_http(cfg)
        return 0
    asyncio.run(_run_stdio(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
