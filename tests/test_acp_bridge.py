from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx2
import pytest

from acp_bridge.cli import _parse_args
from acp_bridge.client import ACPClient
from acp_bridge.session import BlenderACPSessionManager
from acp_bridge.web_ui import create_sidecar_app
from mcp_server.config import ServerConfig
from tests.test_async_ipc_and_handlers import _setup_mock_blender_modules

MOCK_ACP_AGENT_SCRIPT = r"""
import json
import sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

sessions = {}
perm_counter = 100

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "mock-agy", "version": "0.1.0"},
                "agentCapabilities": {},
            },
        })
    elif method == "session/new":
        sid = f"sess_{len(sessions) + 1}"
        sessions[sid] = params
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": sid}})
    elif method == "session/prompt":
        sid = params["sessionId"]
        blocks = params.get("prompt") or []
        has_image = any(b.get("type") == "image" for b in blocks)
        has_ctx = any("[Ambient Blender Context" in b.get("text", "") for b in blocks if b.get("type") == "text")
        user_text = next((b.get("text", "") for b in reversed(blocks) if b.get("type") == "text"), "")

        # 1. Stream a thought chunk
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": "Checking Blender context."},
                },
            },
        })

        # 2. Request permission on a read-only tool (should auto-approve when enabled)
        if "ask_readonly" in user_text:
            perm_counter += 1
            pid = perm_counter
            send({
                "jsonrpc": "2.0",
                "id": pid,
                "method": "session/request_permission",
                "params": {
                    "sessionId": sid,
                    "title": "Run scene.inspect",
                    "toolCall": {"title": "blender/scene.inspect", "toolCallId": "tc_ro"},
                    "options": [
                        {"optionId": "allow_once", "name": "Allow Once", "kind": "allow_once"},
                        {"optionId": "reject_once", "name": "Reject", "kind": "reject_once"},
                    ],
                },
            })
            perm_reply = json.loads(sys.stdin.readline())
            chosen = perm_reply["result"]["outcome"].get("optionId", "none")
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": f"readonly_perm={chosen}"},
                    },
                },
            })

        # 3. Request interactive permission on a mutating tool
        if "ask_mutating" in user_text:
            perm_counter += 1
            pid = perm_counter
            send({
                "jsonrpc": "2.0",
                "id": pid,
                "method": "session/request_permission",
                "params": {
                    "sessionId": sid,
                    "title": "Create mesh Box",
                    "toolCall": {"title": "blender/mesh.create", "toolCallId": "tc_mut"},
                    "options": [
                        {"optionId": "allow_once", "name": "Allow Once", "kind": "allow_once"},
                        {"optionId": "reject_once", "name": "Reject", "kind": "reject_once"},
                    ],
                },
            })
            perm_reply = json.loads(sys.stdin.readline())
            outcome = perm_reply["result"]["outcome"]
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": f"mut_perm={outcome.get('optionId', outcome.get('outcome'))}"},
                    },
                },
            })

        # 4. Echo injected MCP server count & flags
        mcp_names = [m["name"] for m in sessions[sid].get("mcpServers", [])]
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {
                        "type": "text",
                        "text": f"mcps={mcp_names} ctx={has_ctx} img={has_image}",
                    },
                },
            },
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
"""


@pytest.fixture
def mock_acp_agent_path(tmp_path: Path) -> Path:
    script = tmp_path / "mock_acp_agent.py"
    script.write_text(MOCK_ACP_AGENT_SCRIPT, encoding="utf-8")
    return script


@pytest.mark.asyncio
async def test_acp_client_direct_initialize_session_and_updates(mock_acp_agent_path: Path, tmp_path: Path):
    updates: list[dict[str, Any]] = []

    async def _on_update(_sid: str, upd: dict[str, Any]) -> None:
        updates.append(upd)

    client = ACPClient(
        [sys.executable, str(mock_acp_agent_path)],
        cwd=str(tmp_path),
        on_update=_on_update,
    )
    try:
        init_res = await client.start()
        assert init_res["protocolVersion"] == 1
        assert client.agent_info["name"] == "mock-agy"

        sess = await client.new_session(
            cwd=str(tmp_path),
            mcp_servers=[{"name": "blender", "command": sys.executable, "args": ["-m", "mcp_server.server"], "env": []}],
        )
        sid = sess["sessionId"]
        assert sid == "sess_1"

        res = await client.prompt(
            session_id=sid,
            prompt_blocks=[{"type": "text", "text": "hello"}],
        )
        assert res["stopReason"] == "end_turn"
        texts = [
            u["content"]["text"]
            for u in updates
            if u.get("sessionUpdate") == "agent_message_chunk"
        ]
        assert any("mcps=['blender']" in t for t in texts)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_session_manager_with_blender_ipc_permissions_and_viewport(
    monkeypatch: pytest.MonkeyPatch,
    mock_acp_agent_path: Path,
    tmp_path: Path,
):
    _setup_mock_blender_modules(monkeypatch)
    sock_path = tmp_path / "blender.sock"
    disc_path = tmp_path / "endpoint.json"
    monkeypatch.delenv("BLENDER_MCP_TCP", raising=False)
    monkeypatch.setenv("BLENDER_MCP_SOCKET", str(sock_path))
    monkeypatch.setenv("BLENDER_MCP_NO_GLOBAL_DISCOVERY", "1")

    from blender_extension.context_watcher import ContextWatcher
    from blender_extension.ipc_server import IPCServer
    from blender_extension.transaction import handle_history_undo, reset_agent_undo_ledger

    reset_agent_undo_ledger()
    watcher = ContextWatcher(max_selected=10)
    watcher.register()

    def _dispatch(op: str, args: dict[str, Any]) -> dict[str, Any]:
        if op == "viewport.capture":
            return {"mime_type": "image/webp", "width": 512, "height": 384, "data_b64": "UklGRg=="}
        if op == "history.undo":
            return handle_history_undo(args)
        return {"ok": True}

    server = IPCServer(dispatch_fn=_dispatch, watcher=watcher)
    endpoint = server.start(register_timer=False)
    disc_path.write_text(json.dumps(endpoint), encoding="utf-8")

    stop_pump = threading.Event()
    pumper = threading.Thread(
        target=lambda: [server.pump_once() or time.sleep(0.005) for _ in iter(stop_pump.is_set, True)],
        daemon=True,
    )
    pumper.start()

    events: list[dict[str, Any]] = []
    perm_received = asyncio.Event()
    last_perm_id: list[str] = []

    async def _sink(ev: dict[str, Any]) -> None:
        events.append(ev)
        if ev.get("type") == "permission_request":
            last_perm_id.append(ev["perm_id"])
            perm_received.set()

    manager = BlenderACPSessionManager(
        agent_cmd=[sys.executable, str(mock_acp_agent_path)],
        cwd=tmp_path,
        mcp_config=ServerConfig(ipc_endpoint=str(disc_path)),
        auto_approve_readonly=True,
    )
    manager.subscribe(_sink)

    try:
        await manager.start()
        snap = manager.snapshot_state()
        assert snap["blender_connected"] is True
        assert snap["agent_running"] is True

        # 1. Read-only permission auto-approves + context & viewport image attach
        res1 = await manager.send_prompt(
            "please ask_readonly",
            include_context=True,
            include_viewport=True,
        )
        assert res1["stop_reason"] == "end_turn"
        msg_texts = [
            e["update"]["content"]["text"]
            for e in events
            if e.get("type") == "acp_update" and e["update"].get("sessionUpdate") == "agent_message_chunk"
        ]
        assert any("readonly_perm=allow_once" in t for t in msg_texts)
        assert any("ctx=True img=True" in t for t in msg_texts)

        # 2. Mutating permission blocks until UI resolves it
        events.clear()
        perm_received.clear()
        turn_task = asyncio.create_task(manager.send_prompt("please ask_mutating", include_context=True))
        await asyncio.wait_for(perm_received.wait(), timeout=3.0)
        resolved = await manager.resolve_permission(last_perm_id[-1], "allow_once")
        assert resolved is True
        res2 = await asyncio.wait_for(turn_task, timeout=3.0)
        assert res2["stop_reason"] == "end_turn"

        msg_texts2 = [
            e["update"]["content"]["text"]
            for e in events
            if e.get("type") == "acp_update" and e["update"].get("sessionUpdate") == "agent_message_chunk"
        ]
        assert any("mut_perm=allow_once" in t for t in msg_texts2)
    finally:
        await manager.close()
        stop_pump.set()
        pumper.join(timeout=2.0)
        server.stop()
        watcher.unregister()


@pytest.mark.asyncio
async def test_sidecar_http_auth_and_cli_args(mock_acp_agent_path: Path, tmp_path: Path):
    cli_args = _parse_args(["--agent-cmd", "agy acp --stdio", "--port", "8779", "--no-browser"])
    assert cli_args.agent_cmd == "agy acp --stdio"
    assert cli_args.port == 8779
    assert cli_args.no_browser is True

    manager = BlenderACPSessionManager(
        agent_cmd=[sys.executable, str(mock_acp_agent_path)],
        cwd=tmp_path,
        mcp_config=ServerConfig(ipc_endpoint=str(tmp_path / "missing.json")),
    )
    app, token = create_sidecar_app(manager, auth_token="secret-sidecar-token", manage_lifespan=False)
    assert token == "secret-sidecar-token"

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://127.0.0.1:8775") as http:
        # Missing token rejected
        assert (await http.get("/")).status_code == 401
        assert (await http.get("/health")).status_code == 401

        # Valid token serves HTML UI and health JSON
        r_html = await http.get("/?token=secret-sidecar-token")
        assert r_html.status_code == 200
        assert "Blender ACP Sidecar" in r_html.text

        r_health = await http.get("/health", headers={"X-Bridge-Token": "secret-sidecar-token"})
        assert r_health.status_code == 200
        assert r_health.json()["ok"] is True


def _make_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_cli_finds_agent_in_user_bin_dir_when_path_lacks_it(tmp_path: Path):
    """Flatpak Blender runs the sidecar with PATH=/app/bin:/usr/bin, so ~/.local/bin/agy is invisible."""
    from acp_bridge.cli import _resolve_agent_cmd

    agy = _make_executable(tmp_path / ".local" / "bin" / "agy")
    resolved = _resolve_agent_cmd(["agy", "acp", "--stdio"], path=str(tmp_path / "empty"), home=tmp_path)
    assert resolved == [str(agy), "acp", "--stdio"]


def test_cli_keeps_agent_found_on_path_and_explicit_paths(tmp_path: Path):
    from acp_bridge.cli import _resolve_agent_cmd

    _make_executable(tmp_path / "onpath" / "agy")
    _make_executable(tmp_path / ".local" / "bin" / "agy")
    assert _resolve_agent_cmd(["agy", "acp"], path=str(tmp_path / "onpath"), home=tmp_path) == ["agy", "acp"]
    explicit = ["/opt/agents/agy", "acp"]
    assert _resolve_agent_cmd(explicit, path=str(tmp_path / "empty"), home=tmp_path) == explicit


def test_cli_missing_agent_exits_with_actionable_message(tmp_path: Path):
    from acp_bridge.cli import _resolve_agent_cmd

    with pytest.raises(SystemExit) as exc:
        _resolve_agent_cmd(["agy", "acp", "--stdio"], path="/app/bin:/usr/bin", home=tmp_path)
    msg = str(exc.value)
    assert "'agy'" in msg
    assert "/app/bin:/usr/bin" in msg
    assert "BLENDER_MCP_ACP_AGENT_CMD" in msg


def test_cli_exits_when_no_websocket_library_is_installed(monkeypatch: pytest.MonkeyPatch):
    """Without websockets/wsproto uvicorn serves the page but rejects every /ws upgrade,
    so the UI sat on "Disconnected — retrying" with nothing in Blender."""
    import importlib.util

    from acp_bridge import cli

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        cli.importlib.util,
        "find_spec",
        lambda name, *a: None if name in ("websockets", "wsproto") else real_find_spec(name, *a),
    )
    with pytest.raises(SystemExit) as exc:
        cli._require_websocket_library()
    assert "websockets" in str(exc.value)
    assert "pip install" in str(exc.value)

    monkeypatch.setattr(cli.importlib.util, "find_spec", real_find_spec)
    cli._require_websocket_library()
