from __future__ import annotations

import json
import os
import socket
import struct
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any


def _install_mock_bpy() -> types.ModuleType:
    """Installs a lightweight mock bpy module for testing extension IPC and transactions."""
    bpy = types.ModuleType("bpy")

    class _FakeApp:
        version = (4, 5, 0)

        class handlers:
            depsgraph_update_post: list[Any] = []
            undo_post: list[Any] = []
            redo_post: list[Any] = []
            load_post: list[Any] = []

        class timers:
            @staticmethod
            def register(*_a: Any, **_kw: Any) -> None:
                pass

            @staticmethod
            def is_registered(_fn: Any) -> bool:
                return False

            @staticmethod
            def unregister(_fn: Any) -> None:
                pass

    undo_log: list[str] = []

    class _EdOps:
        @staticmethod
        def undo_push(message: str = "") -> set[str]:
            undo_log.append(f"push:{message}")
            return {"FINISHED"}

        @staticmethod
        def undo() -> set[str]:
            undo_log.append("undo")
            return {"FINISHED"}

        @staticmethod
        def redo() -> set[str]:
            undo_log.append("redo")
            return {"FINISHED"}

    class _ObjOps:
        @staticmethod
        def mode_set(*_a: Any, **_kw: Any) -> set[str]:
            return {"FINISHED"}

    class _Ops:
        ed = _EdOps()
        object = _ObjOps()

    class _UnitSettings:
        system = "METRIC"
        scale_length = 1.0

    class _Cursor:
        location = (0.0, 0.0, 0.0)

    class _Collection:
        name = "Scene Collection"

    class _Scene:
        name = "Scene"
        frame_current = 1
        cursor = _Cursor()
        unit_settings = _UnitSettings()
        collection = _Collection()
        view_layers: list[Any] = []

    class _Context:
        mode = "OBJECT"
        scene = _Scene()
        view_layer = None
        collection = _Collection()
        window = None
        window_manager = None

    class _Data:
        scenes = [_Scene()]

    class _Types:
        class LayerObjects:
            pass

        class Object:
            pass

        class Scene:
            pass

        class ID:
            pass

        class Operator:
            pass

        class Panel:
            pass

        class Mesh:
            pass

        class MeshUVLoopLayer:
            pass

        class NodeTree:
            pass

        class NodeSocket:
            pass

        class NodesModifier:
            pass

        class FCurve:
            pass

        class Context:
            pass

    bpy.app = _FakeApp()  # type: ignore[attr-defined]
    bpy.ops = _Ops()  # type: ignore[attr-defined]
    bpy.context = _Context()  # type: ignore[attr-defined]
    bpy.data = _Data()  # type: ignore[attr-defined]
    bpy.types = _Types()  # type: ignore[attr-defined]
    bpy._undo_log = undo_log  # type: ignore[attr-defined]
    return bpy


def _send_frame(sock: socket.socket, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode("utf-8")
    sock.sendall(struct.pack(">I", len(body)) + body)


def _recv_frame(sock: socket.socket) -> dict[str, Any]:
    hdr = b""
    while len(hdr) < 4:
        chunk = sock.recv(4 - len(hdr))
        assert chunk, "Unexpected EOF reading frame header"
        hdr += chunk
    (length,) = struct.unpack(">I", hdr)
    body = b""
    while len(body) < length:
        chunk = sock.recv(length - len(body))
        assert chunk, "Unexpected EOF reading frame body"
        body += chunk
    return json.loads(body.decode("utf-8"))


def test_ipc_server_tcp_auth_ping_dispatch_and_rollback(monkeypatch, tmp_path: Path):
    mock_bpy = _install_mock_bpy()
    monkeypatch.setitem(sys.modules, "bpy", mock_bpy)
    # Stub bmesh and mathutils so blender_extension and all handlers import cleanly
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

    # Clear cached modules if previously imported
    for mod_name in list(sys.modules):
        if mod_name.startswith("blender_extension"):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    monkeypatch.setenv("BLENDER_MCP_TCP", "1")
    monkeypatch.setenv("BLENDER_MCP_PORT", "0")
    monkeypatch.setenv("BLENDER_MCP_NO_GLOBAL_DISCOVERY", "1")

    from blender_extension.context_watcher import ContextWatcher
    from blender_extension.errors import HandlerError
    from blender_extension.ipc_server import IPCServer
    from blender_extension.transaction import handle_history_undo, reset_agent_undo_ledger
    from mcp_server.schemas.common import ToolResponse

    reset_agent_undo_ledger()

    def _dispatch(op: str, args: dict[str, Any]) -> dict[str, Any]:
        if op == "scene.inspect":
            return {"scope": args.get("scope", "scene_tree"), "objects": []}
        if op == "mesh.create":
            return {"name": args.get("name", "Box")}
        if op == "mesh.edit_bmesh":
            raise HandlerError("ERR_VALIDATION", "Simulated failure")
        if op == "history.undo":
            return handle_history_undo(args)
        raise HandlerError("ERR_NOT_FOUND", f"Unknown op {op}")

    watcher = ContextWatcher(max_selected=10)
    watcher.register()
    server = IPCServer(dispatch_fn=_dispatch, watcher=watcher, undo_guard="agent_only")
    endpoint = server.start(register_timer=False)

    stop_pump = threading.Event()

    def _pump_loop() -> None:
        while not stop_pump.is_set():
            server.pump_once()
            time.sleep(0.005)

    pumper = threading.Thread(target=_pump_loop, daemon=True)
    pumper.start()

    try:
        assert endpoint["transport"] == "tcp"
        sock = socket.create_connection((endpoint["host"], endpoint["port"]), timeout=3.0)
        sock.settimeout(3.0)
        try:
            # 1. Authenticate
            _send_frame(sock, {"id": "auth_0", "op": "auth", "token": endpoint["token"]})
            auth_resp = _recv_frame(sock)
            assert auth_resp["ok"] is True

            # 2. Handshake ping
            _send_frame(sock, {"id": "ping_0", "op": "ping", "args": {}})
            ping_resp = _recv_frame(sock)
            assert ping_resp["ok"] is True
            assert ping_resp["data"]["blender_version"] == [4, 5, 0]
            base_rev = ping_resp["rev"]

            # 3. Valid ToolResponse contract on mutating call + rev bump + undo commit
            _send_frame(
                sock,
                {
                    "id": "req_1",
                    "op": "mesh.create",
                    "args": {"name": "Cube"},
                    "expected_rev": base_rev,
                    "undo_label": "Create Cube",
                },
            )
            r1 = _recv_frame(sock)
            assert r1["id"] == "req_1"
            parsed1 = ToolResponse[Any].model_validate({k: v for k, v in r1.items() if k != "id"})
            assert parsed1.ok is True
            assert parsed1.undo == "Agent: Create Cube"
            assert parsed1.rev == base_rev + 1

            # 4. Stale expected_rev rejection
            _send_frame(
                sock,
                {
                    "id": "req_2",
                    "op": "mesh.create",
                    "args": {"name": "Stale"},
                    "expected_rev": base_rev,
                },
            )
            r2 = _recv_frame(sock)
            parsed2 = ToolResponse[Any].model_validate({k: v for k, v in r2.items() if k != "id"})
            assert parsed2.ok is False
            assert parsed2.error is not None
            assert parsed2.error.code == "ERR_STALE_CONTEXT"

            # 5. Failing mutating op triggers rollback
            _send_frame(
                sock,
                {
                    "id": "req_3",
                    "op": "mesh.edit_bmesh",
                    "args": {"target": "Cube", "ops": []},
                    "undo_label": "Broken edit",
                },
            )
            r3 = _recv_frame(sock)
            parsed3 = ToolResponse[Any].model_validate({k: v for k, v in r3.items() if k != "id"})
            assert parsed3.ok is False
            assert parsed3.error is not None
            assert parsed3.error.code == "ERR_VALIDATION"
            assert parsed3.error.rolled_back is True

            # 6. Undo guard blocks undoing more steps than agent committed (only 1 committed)
            _send_frame(
                sock,
                {
                    "id": "req_4",
                    "op": "history.undo",
                    "args": {"action": "undo", "steps": 2},
                },
            )
            r4 = _recv_frame(sock)
            assert r4["ok"] is False
            assert r4["error"]["code"] == "ERR_UNDO_GUARD"
        finally:
            sock.close()
    finally:
        stop_pump.set()
        pumper.join(timeout=2.0)
        server.stop()
        watcher.unregister()


def test_undo_and_redo_never_run_with_scene_or_view_layer_pinned(monkeypatch):
    """Memfile undo/redo rebuilds Scene and ViewLayer data; a temp_override that pins them
    leaves dangling pointers and segfaults real Blender (exit 139) on rollback and history.undo."""
    from contextlib import contextmanager

    from tests.test_async_ipc_and_handlers import _setup_mock_blender_modules

    _setup_mock_blender_modules(monkeypatch)
    import bpy

    from blender_extension.transaction import (
        AgentUndoTransaction,
        handle_history_undo,
        reset_agent_undo_ledger,
        set_undo_guard,
    )

    region = types.SimpleNamespace(type="WINDOW")
    area = types.SimpleNamespace(type="VIEW_3D", regions=[region])
    win = types.SimpleNamespace(
        screen=types.SimpleNamespace(areas=[area]),
        scene=bpy.context.scene,
        view_layer=types.SimpleNamespace(name="ViewLayer"),
    )
    bpy.context.window = None  # as in app timers and headless runs
    bpy.context.window_manager = types.SimpleNamespace(windows=[win])

    active: list[dict[str, Any]] = []

    @contextmanager
    def _temp_override(**kwargs: Any):
        active.append(kwargs)
        try:
            yield
        finally:
            active.pop()

    bpy.context.temp_override = _temp_override

    pinned_at_call: list[tuple[str, set[str]]] = []

    def _record(name: str):
        def _op(*_a: Any, **_kw: Any) -> set[str]:
            keys = set().union(*(o.keys() for o in active)) if active else set()
            pinned_at_call.append((name, keys))
            return {"FINISHED"}

        return staticmethod(_op)

    monkeypatch.setattr(type(bpy.ops.ed), "undo", _record("undo"))
    monkeypatch.setattr(type(bpy.ops.ed), "redo", _record("redo"))

    reset_agent_undo_ledger()
    set_undo_guard("agent_only")

    # Rollback path (scene.batch failure)
    try:
        with AgentUndoTransaction("Failing", rollback_on_error=True):
            raise RuntimeError("boom")
    except RuntimeError:
        pass

    # history.undo / history.redo paths
    with AgentUndoTransaction("Step"):
        pass
    handle_history_undo({"action": "undo", "steps": 1})
    handle_history_undo({"action": "redo", "steps": 1})

    assert [name for name, _ in pinned_at_call] == ["undo", "undo", "redo"]
    for name, keys in pinned_at_call:
        assert not keys & {"scene", "view_layer"}, f"ed.{name} ran with {sorted(keys)} pinned"
        assert "window" in keys, f"ed.{name} ran without a window in context"
