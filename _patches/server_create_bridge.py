from mcp.server import Server
from mcp.types import AnyUrl

from .compact import CompactOptions, CompactSerializer
from .config import ServerConfig
from .ipc_client import BlenderIPCClient, IPCClientError
from .schemas.common import ErrorDetail, ToolResponse

CTX_RESOURCE_URI = AnyUrl("blender://context/active")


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