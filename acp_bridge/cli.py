from __future__ import annotations

import argparse
import importlib.util
import os
import secrets
import shlex
import shutil
import socket
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path

import uvicorn

from mcp_server.config import ServerConfig

from .session import BlenderACPSessionManager
from .web_ui import create_sidecar_app

DEFAULT_AGENT_CMD = "agy acp --stdio"

# Per-user install locations searched when the agent is not on PATH. A sandboxed
# launcher (flatpak Blender runs the sidecar with PATH=/app/bin:/usr/bin) hides them.
USER_BIN_DIRS = (".local/bin", "bin", ".nix-profile/bin")


def _require_websocket_library() -> None:
    """Exits unless uvicorn can serve /ws; without a library it serves the page but rejects every upgrade."""
    if importlib.util.find_spec("websockets") is None and importlib.util.find_spec("wsproto") is None:
        raise SystemExit(
            "Error: no WebSocket library installed, so the sidecar page cannot connect. "
            "Run `uv pip install -e .` (or `pip install websockets`) in the blender-mcp virtualenv."
        )


def _resolve_agent_cmd(agent_cmd: list[str], *, path: str | None = None, home: Path | None = None) -> list[str]:
    """Returns agent_cmd with its executable located, or exits with a message saying how to fix it."""
    exe = agent_cmd[0]
    if os.sep in exe or (os.altsep and os.altsep in exe):
        return agent_cmd
    search_path = path if path is not None else os.environ.get("PATH", "")
    if shutil.which(exe, path=search_path):
        return agent_cmd
    user_dirs = [(home or Path.home()) / d for d in USER_BIN_DIRS]
    found = shutil.which(exe, path=os.pathsep.join(str(d) for d in user_dirs))
    if found:
        return [found, *agent_cmd[1:]]
    raise SystemExit(
        f"Error: ACP agent '{exe}' not found on PATH ({search_path}) "
        f"or in {', '.join(str(d) for d in user_dirs)}. "
        "Pass --agent-cmd or set BLENDER_MCP_ACP_AGENT_CMD with the agent's full path."
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="blender-mcp-acp",
        description="Local ACP Client Sidecar UI hosting an ACP agent (default: agy) connected to Blender.",
    )
    parser.add_argument(
        "--agent-cmd",
        type=str,
        default=os.environ.get("BLENDER_MCP_ACP_AGENT_CMD", DEFAULT_AGENT_CMD),
        help="ACP agent command to spawn (default: 'agy acp --stdio').",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Sidecar bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8775, help="Sidecar bind port (default: 8775).")
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Explicit bearer token (default: random per-launch token).",
    )
    parser.add_argument(
        "--cwd",
        type=Path,
        default=Path.cwd(),
        help="Working directory passed to ACP session/new.",
    )
    parser.add_argument(
        "--ipc-endpoint",
        type=str,
        default=None,
        help="Blender IPC endpoint (auto, unix://..., tcp://..., or discovery .json path).",
    )
    parser.add_argument(
        "--headless-blender-bin",
        type=Path,
        default=None,
        help="Optional Blender binary to auto-spawn headlessly if no GUI Blender is running.",
    )
    parser.add_argument(
        "--workspace-root",
        dest="workspace_roots",
        action="append",
        type=Path,
        default=None,
        help="Allowed workspace root for io.transfer (repeatable).",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        default=None,
        help="Run the injected Blender MCP server in read-only mode.",
    )
    parser.add_argument(
        "--no-auto-approve-readonly",
        dest="auto_approve_readonly",
        action="store_false",
        default=True,
        help="Prompt for permission even on read-only Blender inspection tools.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        default=False,
        help="Do not automatically open the sidecar URL in the default browser.",
    )
    return parser.parse_args(argv)


def _build_browser_url(host: str, port: int, token: str) -> tuple[str, str]:
    connect_host = host
    if host == "0.0.0.0":
        connect_host = "127.0.0.1"
    elif host == "::":
        connect_host = "::1"
    url_host = f"[{connect_host}]" if ":" in connect_host and not connect_host.startswith("[") else connect_host
    q_token = urllib.parse.quote(token, safe="")
    return connect_host, f"http://{url_host}:{port}/?token={q_token}"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        agent_cmd = shlex.split(args.agent_cmd, posix=(os.name != "nt"))
    except ValueError as exc:
        raise SystemExit(f"Error: invalid --agent-cmd: {exc}") from exc
    if not agent_cmd:
        raise SystemExit("Error: --agent-cmd must not be empty.")
    agent_cmd = _resolve_agent_cmd(agent_cmd)
    _require_websocket_library()

    cfg_overrides: dict[str, object] = {}
    if args.ipc_endpoint is not None:
        cfg_overrides["ipc_endpoint"] = args.ipc_endpoint
    if args.read_only is not None:
        cfg_overrides["read_only"] = args.read_only
    if args.headless_blender_bin is not None:
        cfg_overrides["headless_blender_bin"] = args.headless_blender_bin
    if args.workspace_roots:
        cfg_overrides["workspace_roots"] = args.workspace_roots

    mcp_cfg = ServerConfig(**cfg_overrides)  # type: ignore[arg-type]
    manager = BlenderACPSessionManager(
        agent_cmd=agent_cmd,
        cwd=args.cwd.resolve(),
        mcp_config=mcp_cfg,
        auto_approve_readonly=args.auto_approve_readonly,
    )

    token = args.token if args.token is not None else secrets.token_urlsafe(24)
    app, bound_token = create_sidecar_app(manager, auth_token=token, manage_lifespan=True)
    connect_host, url = _build_browser_url(args.host, args.port, bound_token)

    print(f"[blender-mcp-acp] Agent command : {' '.join(agent_cmd)}", flush=True)
    print(f"[blender-mcp-acp] Blender IPC   : {mcp_cfg.ipc_endpoint}", flush=True)
    print(f"[blender-mcp-acp] Sidecar URL   : {url}", flush=True)

    if not args.no_browser:
        def _open_soon() -> None:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    with socket.create_connection((connect_host, args.port), timeout=0.1):
                        break
                except OSError:
                    time.sleep(0.05)
            try:
                webbrowser.open(url)
            except Exception:
                pass

        threading.Thread(target=_open_soon, daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
