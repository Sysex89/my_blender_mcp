from __future__ import annotations

import atexit
import os
import secrets
import shutil
import socket
import subprocess
import sys
import textwrap
import time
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
_acp_port: int = 0
_acp_log_path: Path | None = None
_acp_started_at: float = 0.0
# (state, detail) shown in the N-panel; state is "starting", "running" or "failed".
_acp_status: tuple[str, str] | None = None

ACP_START_TIMEOUT_S = 15.0
ACP_POLL_INTERVAL_S = 0.25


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
    global _acp_proc, _acp_url, _acp_status
    if bpy.app.timers.is_registered(_check_sidecar_start):
        bpy.app.timers.unregister(_check_sidecar_start)
    proc = _acp_proc
    _acp_proc = None
    _acp_url = None
    _acp_status = None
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
    """Launches the sidecar without blocking and returns its URL.

    Blender's main thread answers the sidecar's IPC handshake, so waiting here for the
    port would stall that handshake. _check_sidecar_start() follows startup on a timer.
    """
    global _acp_proc, _acp_url, _acp_port, _acp_log_path, _acp_started_at

    if _acp_proc is not None and _acp_proc.poll() is None and _acp_url is not None:
        if _acp_status is not None and _acp_status[0] == "running":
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
    if _port_accepts("127.0.0.1", port):
        raise HandlerError(
            "ERR_VALIDATION",
            f"Port {port} is already in use, possibly by a sidecar from an earlier Blender session.",
            hint="Stop that process or set BLENDER_MCP_ACP_PORT to a free port.",
        )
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

    log_path = _sidecar_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "wb") as log:
        _acp_proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    _acp_url = f"http://127.0.0.1:{port}/?token={token}"
    _acp_port = port
    _acp_log_path = log_path
    _acp_started_at = time.monotonic()
    _set_acp_status("starting", f"Starting on port {port}...")
    if not bpy.app.timers.is_registered(_check_sidecar_start):
        bpy.app.timers.register(_check_sidecar_start, first_interval=ACP_POLL_INTERVAL_S)
    return _acp_url


def _check_sidecar_start() -> float | None:
    """Timer callback: marks the sidecar running once its port answers, or failed if it exits."""
    global _acp_proc, _acp_url
    proc = _acp_proc
    if proc is None:
        return None
    if proc.poll() is not None:
        _acp_proc = None
        _acp_url = None
        detail = f"Sidecar exited: {_log_tail(_acp_log_path)} (log: {_acp_log_path})"
        print(f"[blender-mcp] {detail}", file=sys.stderr)
        _set_acp_status("failed", detail)
        return None
    if _port_accepts("127.0.0.1", _acp_port):
        _set_acp_status("running", f"Running on port {_acp_port}")
        return None
    elapsed = time.monotonic() - _acp_started_at
    if elapsed > ACP_START_TIMEOUT_S:
        _set_acp_status("starting", f"Still starting after {elapsed:.0f}s (log: {_acp_log_path})")
    return ACP_POLL_INTERVAL_S


def _set_acp_status(state: str, detail: str) -> None:
    global _acp_status
    _acp_status = (state, detail)
    try:
        for win in bpy.context.window_manager.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    except Exception:
        pass


def _sidecar_log_path() -> Path:
    # XDG_CACHE_HOME is host-visible under flatpak (~/.var/app/<id>/cache); /tmp is not.
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(cache) / "blender-mcp" / "acp-sidecar.log"


def _port_accepts(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.2):
            return True
    except OSError:
        return False


def _log_tail(path: Path | None, max_lines: int = 2) -> str:
    if path is None:
        return "no output"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "no output"
    meaningful = [ln.strip() for ln in lines if ln.strip() and not ln.startswith("[blender-mcp-acp]")]
    return " | ".join(meaningful[-max_lines:]) or "no output"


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
            _open_or_start_acp_sidecar()
        except HandlerError as exc:
            self.report({"ERROR"}, exc.message)
            return {"CANCELLED"}
        if _acp_status is not None and _acp_status[0] == "starting":
            self.report({"INFO"}, "Starting ACP sidecar; the browser opens when it is ready.")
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
        layout.operator("mcp.open_acp_sidecar", text="Open ACP Sidecar (agy)", icon="URL")
        _draw_acp_status(layout)
        layout.operator("mcp.toggle_server", text="Stop IPC Server", icon="PAUSE")


def _draw_acp_status(layout: Any) -> None:
    if _acp_status is None:
        return
    state, detail = _acp_status
    if state == "running" and (_acp_proc is None or _acp_proc.poll() is not None):
        state, detail = "failed", "Sidecar stopped; click to restart."
    icon = {"starting": "SORTTIME", "running": "CHECKMARK", "failed": "ERROR"}.get(state, "INFO")
    col = layout.column(align=True)
    for i, line in enumerate(textwrap.wrap(f"Sidecar: {detail}", width=40)):
        col.label(text=line, icon=icon if i == 0 else "BLANK1")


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
