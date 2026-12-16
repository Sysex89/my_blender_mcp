from __future__ import annotations

import atexit
import os
import secrets
import shutil
import subprocess
import webbrowser
from pathlib import Path
from typing import Any

import bpy

from .context_watcher import ContextWatcher
from .errors import HandlerError
from .handlers.dispatch import dispatch_op
from .ipc_server import IPCServer

_watcher: ContextWatcher | None = None
_server: IPCServer | None = None
_acp_proc: subprocess.Popen[Any] | None = None
_acp_url: str | None = None


def _start_bridge() -> None:
    global _watcher, _server
    if _server is not None:
        return

    def _on_ctx_changed(rev: int, ctx: dict[str, Any]) -> None:
        if _server is not None:
            _server.broadcast_ctx_changed(rev, ctx)

    watcher = ContextWatcher(on_change=_on_ctx_changed, max_selected=10)
    server = IPCServer(dispatch_fn=dispatch_op, watcher=watcher)
    try:
        watcher.register()
        server.start()
    except Exception:
        try:
            server.stop()
        except Exception:
            pass
        try:
            watcher.unregister()
        except Exception:
            pass
        raise

    _watcher = watcher
    _server = server


def _stop_acp_sidecar() -> None:
    global _acp_proc, _acp_url
    proc = _acp_proc
    _acp_proc = None
    _acp_url = None
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except Exception:
            proc.kill()


def _stop_bridge() -> None:
    global _watcher, _server
    _stop_acp_sidecar()
    if _server is not None:
        _server.stop()
        _server = None
    if _watcher is not None:
        _watcher.unregister()
        _watcher = None


def _find_acp_cli() -> str | None:
    env_bin = os.environ.get("BLENDER_MCP_ACP_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    venv_dir = Path(__file__).resolve().parent.parent / ".venv"
    for candidate in (
        venv_dir / "bin" / "blender-mcp-acp",
        venv_dir / "Scripts" / "blender-mcp-acp.exe",
        venv_dir / "Scripts" / "blender-mcp-acp",
    ):
        if candidate.exists():
            return str(candidate)
    return shutil.which("blender-mcp-acp")


def _open_or_start_acp_sidecar() -> str:
    global _acp_proc, _acp_url

    if _acp_proc is not None and _acp_proc.poll() is None and _acp_url is not None:
        webbrowser.open(_acp_url)
        return _acp_url

    if _server is None:
        _start_bridge()

    cli_bin = _find_acp_cli()
    if cli_bin is None:
        raise HandlerError(
            "ERR_NOT_FOUND",
            "Could not locate 'blender-mcp-acp' binary.",
            hint="Install the repo virtualenv or set BLENDER_MCP_ACP_BIN.",
        )

    assert _server is not None
    info = _server.endpoint_info
    port = int(os.environ.get("BLENDER_MCP_ACP_PORT", "8775"))
    token = secrets.token_urlsafe(24)

    cmd = [
        cli_bin,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--token",
        token,
    ]
    if info.get("transport") == "unix" and info.get("path"):
        cmd.extend(["--ipc-endpoint", f"unix://{info['path']}"])
    elif info.get("transport") == "tcp":
        disc_path = getattr(_server, "discovery_path", None)
        if disc_path is not None:
            cmd.extend(["--ipc-endpoint", str(disc_path)])
        elif info.get("host") and info.get("port"):
            cmd.extend(["--ipc-endpoint", f"tcp://{info['host']}:{info['port']}"])

    blend_path = getattr(bpy.data, "filepath", "")
    if blend_path:
        blend_dir = str(Path(blend_path).resolve().parent)
        cmd.extend(["--cwd", blend_dir, "--workspace-root", blend_dir])

    _acp_proc = subprocess.Popen(cmd)
    _acp_url = f"http://127.0.0.1:{port}/?token={token}"
    return _acp_url


class MCP_OT_toggle_server(bpy.types.Operator):
    bl_idname = "mcp.toggle_server"
    bl_label = "Toggle MCP IPC Server"

    def execute(self, context: bpy.types.Context) -> set[str]:
        if _server is None:
            _start_bridge()
        else:
            _stop_bridge()
        return {"FINISHED"}


class MCP_OT_open_acp_sidecar(bpy.types.Operator):
    bl_idname = "mcp.open_acp_sidecar"
    bl_label = "Open ACP Agent Sidecar"

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            url = _open_or_start_acp_sidecar()
            self.report({"INFO"}, f"ACP Sidecar running at {url}")
            return {"FINISHED"}
        except HandlerError as exc:
            self.report({"ERROR"}, exc.message)
            return {"CANCELLED"}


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
        layout.operator("mcp.open_acp_sidecar", text="Open ACP Sidecar (agy)", icon="URL")
        layout.operator("mcp.toggle_server", text="Stop IPC Server", icon="PAUSE")


_CLASSES = (MCP_OT_toggle_server, MCP_OT_open_acp_sidecar, MCP_PT_status_panel)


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
