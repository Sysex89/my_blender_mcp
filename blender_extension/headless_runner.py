from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import bpy


def _bootstrap_extension_package() -> Any:
    """Allows launching directly via `blender --background --python .../headless_runner.py`."""
    ext_dir = Path(__file__).resolve().parent
    parent_dir = str(ext_dir.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    import importlib

    pkg_name = ext_dir.name
    return importlib.import_module(pkg_name)


def _parse_cli_args(argv: list[str]) -> argparse.Namespace:
    # Blender passes script arguments after `--`
    script_args = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(prog="blender-mcp-headless")
    parser.add_argument("--socket", type=str, default=None, help="Explicit Unix socket path.")
    parser.add_argument("--tcp", action="store_true", help="Force loopback TCP with bearer auth.")
    parser.add_argument("--port", type=int, default=0, help="TCP bind port (0 = ephemeral).")
    parser.add_argument(
        "--discovery-file",
        type=str,
        default=None,
        help="Write endpoint JSON atomically to this path for isolated CI/worker runs.",
    )
    parser.add_argument(
        "--no-global-discovery",
        action="store_true",
        help="Do not touch $XDG_RUNTIME_DIR/blender-mcp.json.",
    )
    parser.add_argument(
        "--parent-pid",
        type=int,
        default=None,
        help="Exit automatically if this parent process terminates.",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=None,
        help="Exit after N seconds with zero connected clients.",
    )
    parser.add_argument(
        "--exit-on-disconnect",
        action="store_true",
        help="Exit cleanly after the first client connects and disconnects (useful for pytest).",
    )
    parser.add_argument(
        "--workspace-roots",
        nargs="*",
        default=None,
        help="Allowed directories for io.transfer.",
    )
    parser.add_argument(
        "--undo-guard",
        choices=("agent_only", "any", "disabled"),
        default="agent_only",
    )
    return parser.parse_args(script_args)


def _parent_still_alive(parent_pid: int | None) -> bool:
    if parent_pid is None or parent_pid <= 0:
        return True
    if os.name == "posix":
        try:
            os.kill(parent_pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    return True


def _write_atomic_private_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, raw)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _seed_headless_undo_baseline(window_override_fn: Any) -> None:
    """Ensures memfile undo has a baseline entry so first-turn AgentUndoTransaction rollback works."""
    prefs = getattr(bpy.context, "preferences", None)
    if prefs is not None:
        prefs.edit.use_global_undo = True
        prefs.edit.undo_steps = max(prefs.edit.undo_steps, 64)
    try:
        with window_override_fn():
            bpy.ops.ed.undo_push(message="Headless Baseline")
    except Exception as exc:
        print(f"[blender-mcp-headless] baseline undo_push warning: {exc}", file=sys.stderr)


def main() -> int:
    args = _parse_cli_args(sys.argv)

    if args.socket:
        os.environ.pop("BLENDER_MCP_TCP", None)
        os.environ["BLENDER_MCP_SOCKET"] = args.socket
    elif args.tcp:
        os.environ.pop("BLENDER_MCP_SOCKET", None)
        os.environ["BLENDER_MCP_TCP"] = "1"
        os.environ["BLENDER_MCP_PORT"] = str(args.port)
    else:
        os.environ.pop("BLENDER_MCP_TCP", None)
        os.environ.pop("BLENDER_MCP_SOCKET", None)
    if args.no_global_discovery:
        os.environ["BLENDER_MCP_NO_GLOBAL_DISCOVERY"] = "1"
    if args.workspace_roots:
        os.environ["BLENDER_MCP_WORKSPACE_ROOTS"] = os.pathsep.join(args.workspace_roots)

    pkg = _bootstrap_extension_package()
    from importlib import import_module

    ctx_mod = import_module(f"{pkg.__name__}.context_watcher")
    ipc_mod = import_module(f"{pkg.__name__}.ipc_server")
    dispatch_mod = import_module(f"{pkg.__name__}.handlers.dispatch")
    tx_mod = import_module(f"{pkg.__name__}.transaction")

    _seed_headless_undo_baseline(tx_mod.window_override)

    stop_requested = False

    def _handle_signal(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    server_ref: list[Any] = []

    def _on_ctx_changed(rev: int, ctx: dict[str, Any]) -> None:
        if server_ref:
            server_ref[0].broadcast_ctx_changed(rev, ctx)

    watcher = ctx_mod.ContextWatcher(on_change=_on_ctx_changed, max_selected=10)
    server = ipc_mod.IPCServer(
        dispatch_fn=dispatch_mod.dispatch_op,
        watcher=watcher,
        undo_guard=args.undo_guard,
    )
    server_ref.append(server)

    disc_path = Path(args.discovery_file) if args.discovery_file else None
    watcher.register()

    try:
        endpoint = server.start(register_timer=False)
        if disc_path is not None:
            _write_atomic_private_json(disc_path, endpoint)

        ever_connected = False
        idle_since = time.monotonic()
        last_parent_check = time.monotonic()

        while not stop_requested:
            interval = server.pump_once()
            now = time.monotonic()

            clients = server.active_client_count
            if clients > 0:
                ever_connected = True
                idle_since = now
            else:
                if args.exit_on_disconnect and ever_connected:
                    break
                if args.idle_timeout is not None and (now - idle_since) >= args.idle_timeout:
                    break

            if args.parent_pid is not None and (now - last_parent_check) >= 1.0:
                last_parent_check = now
                if not _parent_still_alive(args.parent_pid):
                    break

            time.sleep(interval if interval is not None else 0.05)

        return 0
    finally:
        server.stop()
        watcher.unregister()
        if disc_path is not None and disc_path.exists():
            try:
                disc_path.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())