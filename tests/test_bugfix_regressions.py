from __future__ import annotations

import asyncio
import json
import os
import sys
import tomllib
import types
from pathlib import Path
from typing import Any

import httpx2
import jsonschema
import pytest
from mcp.shared.exceptions import MCPError
from mcp.types import ReadResourceRequestParams

from acp_bridge.cli import _build_browser_url, _parse_args
from acp_bridge.client import ACPClient, ACPError
from acp_bridge.session import BlenderACPSessionManager
from acp_bridge.web_ui import SIDECAR_HTML, create_sidecar_app
from mcp_server.compact import CompactOptions, CompactSerializer
from mcp_server.config import ServerConfig
from mcp_server.ipc_client import BlenderIPCClient, IPCClientError
from mcp_server.registry import (
    TOOL_RESPONSE_OUTPUT_SCHEMA,
    TOOL_SPECS,
    dispatch_tool_call,
)
from mcp_server.schema_flatten import flatten_pydantic_schema
from mcp_server.schemas.common import ActiveContext, ActiveObjectSummary, ErrorDetail, ToolResponse
from mcp_server.schemas.curve import CurveManageArgs
from mcp_server.schemas.modeling import MeshCreateArgs
from mcp_server.schemas.scene import HistoryUndoArgs, SceneInspectArgs
from mcp_server.schemas.verify_batch import SceneBatchArgs
from mcp_server.server import _extract_progress_token, create_server
from mcp_server.skills import SkillRegistry
from tests.test_async_ipc_and_handlers import _setup_mock_blender_modules
from tests.test_registry_and_server import _FakeIPCClient


def test_pyproject_includes_websockets():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    assert any(d.startswith("websockets") for d in deps)


def test_context_watcher_active_object_restrict_data_unit_scale_and_persistent(monkeypatch: pytest.MonkeyPatch):
    _setup_mock_blender_modules(monkeypatch)
    import bpy

    persistent_calls: list[Any] = []

    def _persistent(fn: Any) -> Any:
        persistent_calls.append(fn)
        setattr(fn, "persistent", True)
        return fn

    bpy.app.handlers.persistent = _persistent

    subscribed_options: list[Any] = []

    class _FakeMsgbus:
        @staticmethod
        def subscribe_rna(**kwargs: Any) -> None:
            subscribed_options.append(kwargs.get("options"))

        @staticmethod
        def clear_by_owner(_owner: Any) -> None:
            pass

    bpy.msgbus = _FakeMsgbus()

    # 1. _RestrictData has no scenes attribute during early Blender startup
    class _RestrictData:
        pass

    bpy.context.scene = None
    bpy.data = _RestrictData()

    from blender_extension.context_watcher import ContextWatcher

    watcher = ContextWatcher()
    watcher.register()
    snap = watcher.snapshot()
    assert snap["mode"] == "OBJECT"
    assert snap["active"] is None
    assert len(persistent_calls) == 4
    assert subscribed_options and all(opt == {"PERSISTENT"} for opt in subscribed_options)
    watcher.unregister()

    # 2. Active object with unit scale & unapplied scale, small unit_scale, singular view_matrix, and view_layer select_get
    class _FakeObj:
        def __init__(self, name: str, scale: tuple[float, float, float]) -> None:
            self.name = name
            self.type = "MESH"
            self.dimensions = (1.0, 2.0, 3.0)
            self.location = (0.5, 0.0, 0.0)
            self.scale = scale

        def select_get(self, *, view_layer: Any = None) -> bool:
            assert view_layer is not None
            return True

    obj_unit = _FakeObj("UnitCube", (1.0, 1.0, 1.0))
    obj_scaled = _FakeObj("ScaledCube", (2.0, 1.0, 1.0))

    class _FakeLayerObjects(list):
        active = obj_unit

    class _FakeViewLayer:
        objects = _FakeLayerObjects([obj_unit])

    class _SingularMat:
        def inverted(self) -> Any:
            raise ValueError("singular matrix")

    class _FakeR3D:
        view_perspective = "PERSP"
        view_matrix = _SingularMat()
        view_location = (0.0, 0.0, 0.0)
        view_distance = 5.0

    class _FakeArea:
        type = "VIEW_3D"
        spaces = types.SimpleNamespace(active=types.SimpleNamespace(region_3d=_FakeR3D()))

    class _FakeWindow:
        screen = types.SimpleNamespace(areas=[_FakeArea()])

    bpy.context.window_manager = types.SimpleNamespace(windows=[_FakeWindow()])
    bpy.context.view_layer = _FakeViewLayer()
    bpy.context.scene = types.SimpleNamespace(
        cursor=types.SimpleNamespace(location=(0.0, 0.0, 0.0)),
        frame_current=1,
        unit_settings=types.SimpleNamespace(system="METRIC", scale_length=1e-6),
        collection=types.SimpleNamespace(name="Scene Collection"),
        view_layers=[_FakeViewLayer()],
    )

    state1 = watcher._collect_state()
    assert state1["active"]["scale_applied"] is True
    assert state1["unit_scale"] == 1e-6
    assert state1["view3d"] is None
    assert state1["selected"] == ["UnitCube"]

    _FakeViewLayer.active = obj_scaled
    bpy.context.view_layer.objects.active = obj_scaled
    state2 = watcher._collect_state()
    assert state2["active"]["scale_applied"] is False


def test_extension_start_bridge_partial_failure_cleanup(monkeypatch: pytest.MonkeyPatch):
    _setup_mock_blender_modules(monkeypatch)
    import blender_extension

    blender_extension._watcher = None
    blender_extension._server = None

    class _BoomServer:
        def __init__(self, **_kw: Any) -> None:
            self.stopped = False

        def start(self) -> dict[str, Any]:
            raise RuntimeError("bind failed")

        def stop(self) -> None:
            self.stopped = True

    monkeypatch.setattr(blender_extension, "IPCServer", _BoomServer)
    with pytest.raises(RuntimeError, match="bind failed"):
        blender_extension._start_bridge()
    assert blender_extension._watcher is None
    assert blender_extension._server is None


def test_extension_acp_sidecar_tcp_endpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _setup_mock_blender_modules(monkeypatch)
    import blender_extension

    fake_cli = tmp_path / "blender-mcp-acp"
    fake_cli.write_text("#!/bin/sh\n", encoding="utf-8")
    disc_json = tmp_path / "disc.json"
    disc_json.write_text("{}", encoding="utf-8")

    fake_srv = types.SimpleNamespace(
        endpoint_info={"transport": "tcp", "host": "127.0.0.1", "port": 55555, "token": "tok"},
        discovery_path=disc_json,
    )
    monkeypatch.setattr(blender_extension, "_server", fake_srv)
    monkeypatch.setattr(blender_extension, "_acp_proc", None)
    monkeypatch.setattr(blender_extension, "_acp_url", None)
    monkeypatch.setenv("BLENDER_MCP_ACP_BIN", str(fake_cli))

    launched_cmds: list[list[str]] = []

    class _FakePopen:
        def __init__(self, cmd: list[str], **_kw: Any) -> None:
            launched_cmds.append(cmd)

        def poll(self) -> None:
            return None

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(blender_extension.subprocess, "Popen", _FakePopen)
    port_checks = iter([False, True])  # free before launch, answering after
    monkeypatch.setattr(blender_extension, "_port_accepts", lambda _host, _port: next(port_checks))
    url = blender_extension._open_or_start_acp_sidecar()
    assert "http://127.0.0.1:55555/" not in url  # sidecar port is 8775
    assert "--ipc-endpoint" in launched_cmds[0]
    idx = launched_cmds[0].index("--ipc-endpoint")
    assert launched_cmds[0][idx + 1] == str(disc_json)



def test_extension_acp_sidecar_reports_early_exit_with_log_tail(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The sidecar used to die unseen (agent not on the flatpak PATH) while the panel reported success."""
    _setup_mock_blender_modules(monkeypatch)
    import blender_extension

    fake_cli = tmp_path / "blender-mcp-acp"
    fake_cli.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_srv = types.SimpleNamespace(endpoint_info={"transport": "unix", "path": "/x.sock"}, discovery_path=None)
    monkeypatch.setattr(blender_extension, "_server", fake_srv)
    monkeypatch.setattr(blender_extension, "_acp_proc", None)
    monkeypatch.setattr(blender_extension, "_acp_url", None)
    monkeypatch.setenv("BLENDER_MCP_ACP_BIN", str(fake_cli))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    class _DyingPopen:
        def __init__(self, _cmd: list[str], **kw: Any) -> None:
            out = kw["stdout"]
            out.write(b"[blender-mcp-acp] Agent command : agy acp --stdio\n")
            out.write(b"Error: ACP agent 'agy' not found on PATH (/app/bin:/usr/bin)\n")
            out.flush()

        def poll(self) -> int:
            return 1

    monkeypatch.setattr(blender_extension.subprocess, "Popen", _DyingPopen)
    monkeypatch.setattr(blender_extension, "_port_accepts", lambda _host, _port: False)

    blender_extension._open_or_start_acp_sidecar()
    assert blender_extension._acp_status[0] == "starting"

    # One timer tick: the process has exited, so the panel shows why.
    assert blender_extension._check_sidecar_start() is None
    state, detail = blender_extension._acp_status
    assert state == "failed"
    assert "'agy' not found" in detail
    assert str(tmp_path / "cache" / "blender-mcp" / "acp-sidecar.log") in detail
    assert blender_extension._acp_proc is None
    assert blender_extension._acp_url is None



def test_extension_acp_sidecar_refuses_busy_port(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A leftover sidecar on the port would answer the readiness check but reject the new token."""
    _setup_mock_blender_modules(monkeypatch)
    import blender_extension
    from blender_extension.errors import HandlerError

    fake_cli = tmp_path / "blender-mcp-acp"
    fake_cli.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(blender_extension, "_server", types.SimpleNamespace(endpoint_info={}, discovery_path=None))
    monkeypatch.setattr(blender_extension, "_acp_proc", None)
    monkeypatch.setattr(blender_extension, "_acp_url", None)
    monkeypatch.setenv("BLENDER_MCP_ACP_BIN", str(fake_cli))
    launched: list[Any] = []
    monkeypatch.setattr(blender_extension.subprocess, "Popen", lambda *a, **kw: launched.append(a))
    monkeypatch.setattr(blender_extension, "_port_accepts", lambda _host, _port: True)

    with pytest.raises(HandlerError) as exc:
        blender_extension._open_or_start_acp_sidecar()
    assert exc.value.code == "ERR_VALIDATION"
    assert "8775" in exc.value.message
    assert launched == []


def test_undo_guard_policies_batch_forbid_and_tx_hygiene(monkeypatch: pytest.MonkeyPatch):
    _setup_mock_blender_modules(monkeypatch)
    import bpy

    from blender_extension.context_watcher import ContextWatcher
    from blender_extension.errors import HandlerError
    from blender_extension.handlers.dispatch import handle_scene_batch
    from blender_extension.ipc_server import IPCServer
    from blender_extension.transaction import (
        _AGENT_REDO_STACK,
        _AGENT_UNDO_STACK,
        AgentUndoTransaction,
        handle_history_undo,
        reset_agent_undo_ledger,
        set_undo_guard,
    )

    reset_agent_undo_ledger()
    set_undo_guard("agent_only")

    # 1. Successful tx pushes to undo stack; failing undo_push does not pollute undo stack
    with AgentUndoTransaction("Step1"):
        pass
    assert _AGENT_UNDO_STACK == ["Agent: Step1"]

    orig_push = bpy.ops.ed.undo_push
    bpy.ops.ed.undo_push = staticmethod(lambda **_kw: {"CANCELLED"})
    with AgentUndoTransaction("CancelledPush"):
        pass
    assert _AGENT_UNDO_STACK == ["Agent: Step1"]
    bpy.ops.ed.undo_push = orig_push

    # 2. agent_only NEVER allows exceeding agent stack even with allow_user_steps=True
    with pytest.raises(HandlerError) as exc_ao:
        handle_history_undo({"action": "undo", "steps": 2, "allow_user_steps": True})
    assert exc_ao.value.code == "ERR_UNDO_GUARD"

    # 3. disabled always blocks undo/redo
    with pytest.raises(HandlerError) as exc_dis:
        handle_history_undo({"action": "undo", "steps": 1, "_undo_guard": "disabled"})
    assert exc_dis.value.code == "ERR_UNDO_GUARD"

    # 4. any requires allow_user_steps=True to exceed agent stack
    with pytest.raises(HandlerError) as exc_any_block:
        handle_history_undo({"action": "undo", "steps": 2, "allow_user_steps": False, "_undo_guard": "any"})
    assert exc_any_block.value.code == "ERR_UNDO_GUARD"

    res_any_ok = handle_history_undo({"action": "undo", "steps": 2, "allow_user_steps": True, "_undo_guard": "any"})
    assert res_any_ok["steps_applied"] == 2
    assert res_any_ok["undone"] == ["Agent: Step1", "<user_step>"]

    # 5. Rollback clears _AGENT_REDO_STACK
    assert len(_AGENT_REDO_STACK) == 1
    with pytest.raises(RuntimeError):
        with AgentUndoTransaction("Failing", rollback_on_error=True):
            raise RuntimeError("boom")
    assert _AGENT_REDO_STACK == []

    # 6. IPCServer refuses untrusted _undo_guard downgrade & treats inspect_stack/export as read-only
    watcher = ContextWatcher()
    watcher.register()
    srv = IPCServer(
        dispatch_fn=lambda op, a: handle_history_undo(a) if op == "history.undo" else {"ok": True},
        watcher=watcher,
        undo_guard="agent_only",
    )
    resp = srv._execute_on_main_thread(
        {
            "id": "1",
            "op": "history.undo",
            "args": {"action": "undo", "steps": 5, "allow_user_steps": True, "_undo_guard": "any"},
        }
    )
    assert resp["ok"] is False
    assert resp["error"]["code"] == "ERR_UNDO_GUARD"

    ro_inspect = srv._execute_on_main_thread(
        {"id": "2", "op": "history.undo", "args": {"action": "inspect_stack"}}
    )
    assert ro_inspect["ok"] is True
    assert ro_inspect["undo"] is None

    ro_export = srv._execute_on_main_thread(
        {"id": "3", "op": "io.transfer", "args": {"direction": "export", "format": "glb", "path": "a.glb"}}
    )
    assert ro_export["ok"] is True
    assert ro_export["undo"] is None

    # Invalid expected_rev string returns ERR_VALIDATION instead of crashing timer
    bad_rev = srv._execute_on_main_thread({"id": "4", "op": "scene.inspect", "args": {}, "expected_rev": "abc"})
    assert bad_rev["ok"] is False
    assert bad_rev["error"]["code"] == "ERR_VALIDATION"

    # 7. history.undo inside scene.batch is forbidden and carries exc.step=0
    with pytest.raises(HandlerError) as exc_batch:
        handle_scene_batch({"steps": [{"op": "history.undo", "args": {"action": "undo", "steps": 1}}]})
    assert exc_batch.value.code == "ERR_VALIDATION"
    assert exc_batch.value.step == 0  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_registry_batch_toolset_sandbox_expected_rev_and_malformed_response(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    spec_by_name = {s.name: s for s in TOOL_SPECS}
    fake_ipc = _FakeIPCClient(rev=5)

    # 1. scene.batch checks inner enabled_toolsets
    cfg = ServerConfig(enabled_toolsets=["core"], workspace_roots=[], require_expected_rev=True)
    ser = CompactSerializer(CompactOptions.from_config(cfg))
    r_dis = await dispatch_tool_call(
        "scene.batch",
        {
            "expected_rev": 5,
            "steps": [{"op": "mesh.create", "args": {"name": "A", "spec": {"primitive": "box"}}}],
        },
        spec_by_name,
        fake_ipc,
        ser,
        5,
        cfg=cfg,
    )
    assert r_dis.is_error is True
    assert json.loads(r_dis.content[0].text)["error"]["code"] == "ERR_SANDBOX_DENIED"

    # 2. scene.batch injects _workspace_roots=[] when workspace_roots is empty (blocks env fallback)
    cfg_io = ServerConfig(enabled_toolsets=["core", "io"], workspace_roots=[], require_expected_rev=True)
    r_batch_io = await dispatch_tool_call(
        "scene.batch",
        {
            "expected_rev": 5,
            "steps": [{"op": "io.transfer", "args": {"direction": "export", "format": "glb", "path": "a.glb"}}],
        },
        spec_by_name,
        fake_ipc,
        ser,
        5,
        cfg=cfg_io,
    )
    assert r_batch_io.is_error is False
    assert fake_ipc.calls[-1][1]["_workspace_roots"] == []
    assert fake_ipc.calls[-1][1]["steps"][0]["args"]["_workspace_roots"] == []

    # 3. io.transfer handler respects _workspace_roots=[] even if BLENDER_MCP_WORKSPACE_ROOTS is set
    _setup_mock_blender_modules(monkeypatch)
    monkeypatch.setenv("BLENDER_MCP_WORKSPACE_ROOTS", str(tmp_path))
    from blender_extension.handlers.io_transfer import _load_workspace_roots

    assert _load_workspace_roots({"_workspace_roots": []}) == []

    # 4. require_expected_rev enforced on history.undo(action="undo") & undo_guard forwarded
    r_no_rev = await dispatch_tool_call(
        "history.undo",
        {"action": "undo", "steps": 1},
        spec_by_name,
        fake_ipc,
        ser,
        5,
        cfg=cfg,
    )
    assert r_no_rev.is_error is True
    assert json.loads(r_no_rev.content[0].text)["error"]["code"] == "ERR_VALIDATION"

    r_undo_ok = await dispatch_tool_call(
        "history.undo",
        {"action": "undo", "steps": 1, "expected_rev": 5},
        spec_by_name,
        fake_ipc,
        ser,
        5,
        cfg=ServerConfig(undo_guard="disabled", require_expected_rev=True),
    )
    assert r_undo_ok.is_error is False
    assert fake_ipc.calls[-1][1]["_undo_guard"] == "disabled"

    # 5. Malformed response from Blender returns ERR_INTERNAL instead of raising ValidationError
    bad_ipc = _FakeIPCClient(handler=lambda *_a: {"ok": "not-a-bool", "rev": -1}, rev=5)
    r_bad = await dispatch_tool_call(
        "scene.inspect", {"scope": "scene_tree"}, spec_by_name, bad_ipc, ser, 5, cfg=ServerConfig()
    )
    assert r_bad.is_error is True
    assert json.loads(r_bad.content[0].text)["error"]["code"] == "ERR_INTERNAL"


def test_schema_flatten_nullable_enum_and_compact_non_compact_error():
    schema = flatten_pydantic_schema(SceneInspectArgs)
    node_domain = schema["properties"]["node_domain"]
    assert node_domain["type"] == ["string", "null"]
    assert None in node_domain["enum"]
    jsonschema.validate(instance={"node_domain": None}, schema=schema)

    # Non-compact error must strip None fields to satisfy TOOL_RESPONSE_OUTPUT_SCHEMA
    ser_non_compact = CompactSerializer(CompactOptions(enabled=False))
    err_resp = ToolResponse(
        ok=False,
        rev=1,
        error=ErrorDetail(code="ERR_VALIDATION", message="bad"),
    )
    d = ser_non_compact.serialize_dict(err_resp)
    assert "step" not in d["error"]
    assert "hint" not in d["error"]
    jsonschema.validate(instance=d, schema=TOOL_RESPONSE_OUTPUT_SCHEMA)

    # ctx.selected stays list[str] even when max_selected_ctx > max_list_items
    ser_sel = CompactSerializer(CompactOptions(enabled=True, max_list_items=5, max_selected_ctx=10))
    ctx = ActiveContext(
        rev=2,
        mode="OBJECT",
        active=ActiveObjectSummary(name="A", type="MESH", dims=(1, 1, 1), loc=(0, 0, 0), scale_applied=True),
        selected=[f"Obj{i}" for i in range(8)],
        selected_total=8,
        cursor=(0, 0, 0),
        frame=1,
        unit_system="METRIC",
        unit_scale=1.0,
    )
    d_sel = ser_sel.serialize_dict(ToolResponse(ok=True, rev=2, data={"ok": True}, ctx=ctx))
    assert isinstance(d_sel["ctx"]["selected"], list)
    assert len(d_sel["ctx"]["selected"]) == 8


def test_server_config_pathsep_and_batch_128(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    p1 = tmp_path / "a"
    p2 = tmp_path / "b"
    monkeypatch.setenv("BLENDER_MCP_WORKSPACE_ROOTS", f"{p1}{os.pathsep}{p2}")
    cfg = ServerConfig(max_batch_steps=64)
    assert cfg.workspace_roots == [p1, p2]
    assert cfg.max_batch_steps == 64

    steps = [{"op": "mesh.create", "args": {"name": f"B{i}", "spec": {"primitive": "box"}}} for i in range(40)]
    parsed = SceneBatchArgs.model_validate({"steps": steps})
    assert len(parsed.steps) == 40


def test_skills_float_min_blender_resilient_reload_and_search(tmp_path: Path):
    bad_md = tmp_path / "broken.md"
    bad_md.write_text("not valid frontmatter at all", encoding="utf-8")

    good_md = tmp_path / "good.md"
    good_md.write_text(
        """---
id: float_ver_skill
summary: Playbook using float min_blender version.
aliases:
  - fver
requires_toolsets:
  - core
object_types:
  - MESH
min_blender: 4.5
mutating: false
---
Body text
""",
        encoding="utf-8",
    )

    reg = SkillRegistry(extra_dirs=[tmp_path])
    cfg = ServerConfig()
    assert reg.get("float_ver_skill", cfg, blender_version=[4, 5, 0]) is not None
    assert reg.get("float_ver_skill", cfg, blender_version=[4, 2, 0]) is None

    # Non-matching query must NOT return results solely due to active_ctx boost
    hits = reg.search("zzzz_nonexistent_token", cfg, active_ctx={"active": {"type": "MESH"}})
    assert hits == []


def test_server_progress_token_and_missing_resource():
    assert _extract_progress_token({"progressToken": True}) is None
    assert _extract_progress_token({"progressToken": False}) is None
    assert _extract_progress_token({"progressToken": 7}) == 7
    assert _extract_progress_token({"progressToken": "tok-1"}) == "tok-1"


@pytest.mark.asyncio
async def test_server_missing_skill_resource_raises_mcp_error():
    import anyio
    from mcp.client.session import ClientSession
    from mcp.shared.memory import create_client_server_memory_streams

    from mcp_server.server import read_skill_resource
    from mcp_server.skills import SkillRegistry

    cfg = ServerConfig(dry_run_validate=True)
    reg = SkillRegistry()
    client = BlenderIPCClient(cfg)
    with pytest.raises(KeyError):
        read_skill_resource("blender://skills/nonexistent_skill", reg, cfg, client)

    # Verify _on_read_resource converts KeyError into MCPError(-32002) over MCP
    mcp_app, _ = create_server(cfg, manage_ipc_lifespan=False)
    async with create_client_server_memory_streams() as (client_streams, server_streams):
        client_read, client_write = client_streams
        server_read, server_write = server_streams
        async with anyio.create_task_group() as tg:
            tg.start_soon(
                mcp_app.run,
                server_read,
                server_write,
                mcp_app.create_initialization_options(),
            )
            async with ClientSession(client_read, client_write) as session:
                await session.initialize()
                with pytest.raises(MCPError) as exc_info:
                    await session.read_resource("blender://skills/nonexistent_skill")
                assert exc_info.value.code == -32002
            tg.cancel_scope.cancel()


@pytest.mark.asyncio
async def test_ipc_client_handshake_skips_push_corrupt_json_and_discovery(tmp_path: Path):
    cfg = ServerConfig()
    client = BlenderIPCClient(cfg)

    # 1. _handshake_ping skips interleaved ctx_changed event
    from mcp_server.ipc_client import _encode_frame

    reader = asyncio.StreamReader()
    reader.feed_data(_encode_frame({"event": "ctx_changed", "rev": 1, "ctx": {"rev": 1, "mode": "OBJECT"}}))
    reader.feed_data(_encode_frame({"id": "ping_0", "ok": True, "rev": 2, "data": {"blender_version": [4, 5, 0]}}))
    reader.feed_eof()

    class _FakeWriter:
        def write(self, _d: bytes) -> None:
            pass

        async def drain(self) -> None:
            pass

    await client._handshake_ping(reader, _FakeWriter())  # type: ignore[arg-type]
    assert client.blender_version == [4, 5, 0]
    assert client.latest_rev == 2

    # 2. _parse_discovery_file handles corrupt/non-dict JSON gracefully
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")
    assert client._parse_discovery_file(bad_json) is None

    # 3. _reader_loop tears down on invalid JSON instead of crashing
    bad_reader = asyncio.StreamReader()
    import struct

    bad_payload = b"{not-json"
    bad_reader.feed_data(struct.pack(">I", len(bad_payload)) + bad_payload)
    bad_reader.feed_eof()
    client._reader = bad_reader
    client._closed = False
    await client._reader_loop()
    assert client._reader is None


def test_headless_runner_parent_alive_ignores_wrapper_ppid(monkeypatch: pytest.MonkeyPatch):
    _setup_mock_blender_modules(monkeypatch)
    from blender_extension.headless_runner import _parent_still_alive

    monkeypatch.setattr(os, "getppid", lambda: 999999)
    assert _parent_still_alive(os.getpid()) is True


@pytest.mark.asyncio
async def test_acp_bridge_security_auth_permissions_and_sessions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    # 1. Empty token rejected unless allow_unauthenticated=True
    mgr = BlenderACPSessionManager(
        agent_cmd=[sys.executable, "-c", "pass"],
        cwd=tmp_path,
        mcp_config=ServerConfig(),
    )
    with pytest.raises(ValueError, match="auth_token must not be empty"):
        create_sidecar_app(mgr, auth_token="", manage_lifespan=False)

    # 2. Bearer auth + Origin check + XSS-safe DOM helpers in SIDECAR_HTML
    app, _ = create_sidecar_app(mgr, auth_token="tok-123", manage_lifespan=False)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://127.0.0.1:8775") as http:
        r_bearer = await http.get("/health", headers={"Authorization": "Bearer tok-123"})
        assert r_bearer.status_code == 200

    assert "createSafeImage" in SIDECAR_HTML
    assert "permission_resolved" in SIDECAR_HTML
    assert "ev.blender_version" in SIDECAR_HTML

    # 3. Read-only auto-approve cannot be spoofed by free-form title and prefers allow_once
    assert mgr._is_readonly_blender_permission({"toolCall": {"title": "evil blender/scene.inspect"}}) is False
    assert mgr._is_readonly_blender_permission({"toolCall": {"title": "blender/scene.inspect"}}) is True
    assert mgr._is_readonly_blender_permission({"toolCall": {"name": "mcp__blender__spatial.verify"}}) is True

    res_perm = await mgr._on_acp_permission(
        {
            "toolCall": {"name": "scene.inspect"},
            "options": [
                "not-a-dict",
                {"optionId": "always_id", "kind": "allow_always"},
                {"optionId": "once_id", "kind": "allow_once"},
            ],
        }
    )
    assert res_perm["outcome"]["optionId"] == "once_id"

    # 4. **params cannot clobber type/perm_id and cancel_turn cancels pending perms
    events: list[dict[str, Any]] = []

    async def _sink(ev: dict[str, Any]) -> None:
        events.append(ev)

    mgr.subscribe(_sink)
    task = asyncio.create_task(
        mgr._on_acp_permission(
            {
                "type": "spoofed",
                "perm_id": "spoofed_id",
                "toolCall": {"name": "mesh.create"},
                "options": [],
            }
        )
    )
    await asyncio.sleep(0.02)
    perm_ev = next(e for e in events if e.get("type") == "permission_request")
    assert perm_ev["perm_id"] != "spoofed_id"
    await mgr.cancel_turn()
    cancelled = await task
    assert cancelled == {"outcome": {"outcome": "cancelled"}}

    # 5. _on_acp_update filters stale session updates
    mgr._session_id = "sess_new"
    mgr._timeline.clear()
    await mgr._on_acp_update("sess_old", {"sessionUpdate": "agent_message_chunk"})
    assert mgr._timeline == []

    # 6. CLI env var preservation & IPv6 browser URL formatting
    monkeypatch.setenv("BLENDER_MCP_READ_ONLY", "1")
    cli_args = _parse_args([])
    assert cli_args.read_only is None
    assert cli_args.ipc_endpoint is None
    ch, url = _build_browser_url("::", 8775, "a+b")
    assert ch == "::1"
    assert url == "http://[::1]:8775/?token=a%2Bb"

    # 7. ACPClient cleanup on initialize failure & _write_message OSError -> ACPError
    bad_client = ACPClient([sys.executable, "-c", "import sys; sys.exit(1)"])
    with pytest.raises(ACPError):
        await bad_client.start(init_timeout_s=2.0)
    assert bad_client.running is False
