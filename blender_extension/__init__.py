from __future__ import annotations

import atexit
from typing import Any

import bpy

from .context_watcher import ContextWatcher
from .errors import HandlerError
from .handlers.dispatch import dispatch_op
from .ipc_server import IPCServer

_watcher: ContextWatcher | None = None
_server: IPCServer | None = None


def _start_bridge() -> None:
    global _watcher, _server
    if _server is not None:
        return

    def _on_ctx_changed(rev: int, ctx: dict[str, Any]) -> None:
        if _server is not None:
            _server.broadcast_ctx_changed(rev, ctx)

    _watcher = ContextWatcher(on_change=_on_ctx_changed, max_selected=10)
    _server = IPCServer(dispatch_fn=dispatch_op, watcher=_watcher)

    _watcher.register()
    _server.start()


def _stop_bridge() -> None:
    global _watcher, _server
    if _server is not None:
        _server.stop()
        _server = None
    if _watcher is not None:
        _watcher.unregister()
        _watcher = None


class MCP_OT_toggle_server(bpy.types.Operator):
    bl_idname = "mcp.toggle_server"
    bl_label = "Toggle MCP IPC Server"

    def execute(self, context: bpy.types.Context) -> set[str]:
        if _server is None:
            _start_bridge()
        else:
            _stop_bridge()
        return {"FINISHED"}


class MCP_PT_status_panel(bpy.types.Panel):
    bl_label = "Blender MCP"
    bl_idname = "MCP_PT_status_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MCP"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        if _server is None:
            layout.label(text="Status: Stopped", icon="CANCEL")
            layout.operator("mcp.toggle_server", text="Start IPC Server", icon="PLAY")
            return

        info = _server.endpoint_info
        layout.label(text="Status: Listening", icon="CHECKMARK")
        if info.get("transport") == "unix":
            layout.label(text=f"Unix: {info.get('path')}")
        else:
            layout.label(text=f"TCP: 127.0.0.1:{info.get('port')}")
        if _watcher is not None:
            layout.label(text=f"Context rev: {_watcher.rev}")
        layout.operator("mcp.toggle_server", text="Stop IPC Server", icon="PAUSE")


_CLASSES = (MCP_OT_toggle_server, MCP_PT_status_panel)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    _start_bridge()
    atexit.register(_stop_bridge)


def unregister() -> None:
    atexit.unregister(_stop_bridge)
    _stop_bridge()
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)