from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

from mcp_server.config import ServerConfig
from mcp_server.ipc_client import BlenderIPCClient, IPCClientError
from tests.test_ipc_and_transactions import _install_mock_bpy


def _setup_mock_blender_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_bpy = _install_mock_bpy()
    monkeypatch.setitem(sys.modules, "bpy", mock_bpy)
    monkeypatch.setitem(sys.modules, "bmesh", types.ModuleType("bmesh"))

    mu = types.ModuleType("mathutils")
    mu.Euler = object  # type: ignore[attr-defined]
    mu.Matrix = object  # type: ignore[attr-defined]
    mu.Quaternion = object  # type: ignore[attr-defined]

    class _FakeVec(tuple):
        def __new__(cls, seq=(0.0, 0.0, 0.0)):
            return super().__new__(cls, seq)

        def normalized(self):
            return self

    mu.Vector = _FakeVec  # type: ignore[attr-defined]
    mu_bvh = types.ModuleType("mathutils.bvhtree")
    mu_bvh.BVHTree = object  # type: ignore[attr-defined]
    mu_geo = types.ModuleType("mathutils.geometry")
    mu_geo.intersect_ray_tri = lambda *a, **kw: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mathutils", mu)
    monkeypatch.setitem(sys.modules, "mathutils.bvhtree", mu_bvh)
    monkeypatch.setitem(sys.modules, "mathutils.geometry", mu_geo)

    for mod_name in list(sys.modules):
        if mod_name.startswith("blender_extension"):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)


@pytest.mark.asyncio
async def test_async_ipc_client_unix_socket_and_ctx_push(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _setup_mock_blender_modules(monkeypatch)
    sock_path = tmp_path / "test.sock"
    disc_path = tmp_path / "endpoint.json"

    monkeypatch.delenv("BLENDER_MCP_TCP", raising=False)
    monkeypatch.setenv("BLENDER_MCP_SOCKET", str(sock_path))
    monkeypatch.setenv("BLENDER_MCP_NO_GLOBAL_DISCOVERY", "1")

    from blender_extension.context_watcher import ContextWatcher
    from blender_extension.ipc_server import IPCServer

    watcher = ContextWatcher(max_selected=10)
    watcher.register()

    def _dispatch(op: str, args: dict[str, Any]) -> dict[str, Any]:
        return {"op": op, "args": args}

    server = IPCServer(dispatch_fn=_dispatch, watcher=watcher)
    endpoint = server.start(register_timer=False)
    disc_path.write_text(json.dumps(endpoint), encoding="utf-8")

    stop_pump = threading.Event()
    pumper = threading.Thread(
        target=lambda: [server.pump_once() or time.sleep(0.005) for _ in iter(stop_pump.is_set, True)],
        daemon=True,
    )
    pumper.start()

    pushed: list[tuple[int, dict[str, Any]]] = []
    push_event = asyncio.Event()
    reconnects = 0

    async def _on_ctx(rev: int, ctx: dict[str, Any]) -> None:
        pushed.append((rev, ctx))
        push_event.set()

    def _on_reconnect() -> None:
        nonlocal reconnects
        reconnects += 1

    cfg = ServerConfig(ipc_endpoint=str(disc_path))
    client = BlenderIPCClient(cfg, on_ctx_changed=_on_ctx, on_reconnect=_on_reconnect)

    try:
        await client.ensure_connected()
        assert client.connected is True
        assert client.blender_version == [4, 5, 0]
        assert reconnects == 1

        # Regular call through BlenderIPCClient
        resp = await client.call("scene.inspect", {"scope": "scene_tree"})
        assert resp["ok"] is True
        assert resp["data"]["op"] == "scene.inspect"

        # Server pushes ctx_changed -> client callback fires
        server.broadcast_ctx_changed(42, {"rev": 42, "mode": "EDIT_MESH"})
        await asyncio.wait_for(push_event.wait(), timeout=2.0)
        assert pushed[-1][0] == 42
        assert client.latest_rev == 42
        assert client.latest_ctx == {"rev": 42, "mode": "EDIT_MESH"}
    finally:
        await client.close()
        stop_pump.set()
        pumper.join(timeout=2.0)
        server.stop()
        watcher.unregister()


@pytest.mark.asyncio
async def test_async_ipc_client_tcp_auth_and_bad_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _setup_mock_blender_modules(monkeypatch)
    disc_path = tmp_path / "tcp_endpoint.json"

    monkeypatch.setenv("BLENDER_MCP_TCP", "1")
    monkeypatch.setenv("BLENDER_MCP_PORT", "0")
    monkeypatch.setenv("BLENDER_MCP_NO_GLOBAL_DISCOVERY", "1")

    from blender_extension.context_watcher import ContextWatcher
    from blender_extension.ipc_server import IPCServer

    watcher = ContextWatcher(max_selected=10)
    watcher.register()
    server = IPCServer(dispatch_fn=lambda op, args: {"echo": op}, watcher=watcher)
    endpoint = server.start(register_timer=False)
    disc_path.write_text(json.dumps(endpoint), encoding="utf-8")

    stop_pump = threading.Event()
    pumper = threading.Thread(
        target=lambda: [server.pump_once() or time.sleep(0.005) for _ in iter(stop_pump.is_set, True)],
        daemon=True,
    )
    pumper.start()

    try:
        # Good token via discovery JSON succeeds
        client = BlenderIPCClient(ServerConfig(ipc_endpoint=str(disc_path)))
        try:
            resp = await client.call("scene.inspect", {"scope": "scene_tree"})
            assert resp["ok"] is True
        finally:
            await client.close()

        # Wrong token via explicit tcp:// + token file is rejected with ERR_SANDBOX_DENIED
        bad_token_file = tmp_path / "bad.token"
        bad_token_file.write_text("definitely-wrong-token", encoding="utf-8")
        bad_client = BlenderIPCClient(
            ServerConfig(
                ipc_endpoint=f"tcp://{endpoint['host']}:{endpoint['port']}",
                auth_token_file=bad_token_file,
            )
        )
        try:
            with pytest.raises(IPCClientError) as exc_info:
                await bad_client.ensure_connected()
            assert exc_info.value.code == "ERR_SANDBOX_DENIED"
        finally:
            await bad_client.close()
    finally:
        stop_pump.set()
        pumper.join(timeout=2.0)
        server.stop()
        watcher.unregister()


def test_batch_ref_resolution_and_nested_batch_guard(monkeypatch: pytest.MonkeyPatch):
    _setup_mock_blender_modules(monkeypatch)

    from blender_extension.errors import HandlerError
    from blender_extension.handlers.dispatch import handle_scene_batch, resolve_batch_refs

    prior = [{"name": "Bracket", "count": 4}]
    resolved = resolve_batch_refs(
        {"target": "$0.name", "nested": ["$0.count", "literal"]},
        prior,
    )
    assert resolved == {"target": "Bracket", "nested": [4, "literal"]}

    with pytest.raises(HandlerError) as exc_range:
        resolve_batch_refs("$1.name", prior)
    assert exc_range.value.code == "ERR_VALIDATION"

    with pytest.raises(HandlerError) as exc_missing:
        resolve_batch_refs("$0.nonexistent", prior)
    assert exc_missing.value.code == "ERR_VALIDATION"

    with pytest.raises(HandlerError) as exc_nested:
        handle_scene_batch({"steps": [{"op": "scene.batch", "args": {"steps": []}}]})
    assert exc_nested.value.code == "ERR_VALIDATION"


def test_io_transfer_sandbox_path_jail(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _setup_mock_blender_modules(monkeypatch)

    from blender_extension.errors import HandlerError
    from blender_extension.handlers.io_transfer import _resolve_sandboxed_path

    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "secret.glb"
    outside.write_bytes(b"glTF")

    # Valid relative path inside root
    ok = _resolve_sandboxed_path("models/part.glb", "glb", "export", [root])
    assert ok == (root / "models" / "part.glb").resolve()

    # Empty roots -> ERR_SANDBOX_DENIED
    with pytest.raises(HandlerError) as e_empty:
        _resolve_sandboxed_path("part.glb", "glb", "export", [])
    assert e_empty.value.code == "ERR_SANDBOX_DENIED"

    # Path traversal -> ERR_SANDBOX_DENIED
    with pytest.raises(HandlerError) as e_trav:
        _resolve_sandboxed_path("../secret.glb", "glb", "import", [root])
    assert e_trav.value.code == "ERR_SANDBOX_DENIED"

    # Absolute path outside root -> ERR_SANDBOX_DENIED
    with pytest.raises(HandlerError) as e_abs:
        _resolve_sandboxed_path(str(outside), "glb", "import", [root])
    assert e_abs.value.code == "ERR_SANDBOX_DENIED"

    # Symlink escape -> ERR_SANDBOX_DENIED
    link = root / "escape.glb"
    link.symlink_to(outside)
    with pytest.raises(HandlerError) as e_sym:
        _resolve_sandboxed_path("escape.glb", "glb", "import", [root])
    assert e_sym.value.code == "ERR_SANDBOX_DENIED"

    # Disallowed extension -> ERR_VALIDATION
    with pytest.raises(HandlerError) as e_ext:
        _resolve_sandboxed_path("evil.py", "glb", "export", [root])
    assert e_ext.value.code == "ERR_VALIDATION"
