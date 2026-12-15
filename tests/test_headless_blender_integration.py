from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from mcp_server.config import ServerConfig
from mcp_server.ipc_client import BlenderIPCClient
from mcp_server.schemas.common import ToolResponse


def _resolve_working_blender_bin() -> Path | None:
    raw = os.environ.get("BLENDER_MCP_TEST_BLENDER_BIN")
    if not raw:
        return None
    candidate = Path(raw) if Path(raw).exists() else (Path(p) if (p := shutil.which(raw)) else None)
    if candidate is None or not candidate.exists():
        return None
    try:
        proc = subprocess.run(
            [str(candidate), "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and "Blender" in proc.stdout:
            return candidate
    except Exception:
        return None
    return None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_headless_blender_batch_verify_rollback_and_export(tmp_path: Path):
    blender_bin = _resolve_working_blender_bin()
    if blender_bin is None:
        pytest.skip("Set BLENDER_MCP_TEST_BLENDER_BIN to a runnable Blender 4.2+ executable to run integration tests.")

    cfg = ServerConfig(
        ipc_endpoint="auto",
        headless_blender_bin=blender_bin,
        workspace_roots=[tmp_path],
        connect_timeout_s=15.0,
        op_timeout_s=20.0,
        batch_timeout_s=45.0,
    )
    client = BlenderIPCClient(cfg)

    try:
        await client.ensure_connected()
        assert client.connected is True
        assert client.blender_version is not None and client.blender_version[0] >= 4

        # 1. Atomic hard-surface bevel batch + spatial verification
        batch_resp = await client.call(
            "scene.batch",
            {
                "rollback_on_error": True,
                "steps": [
                    {
                        "op": "mesh.create",
                        "args": {
                            "name": "Housing",
                            "spec": {"primitive": "box", "dims": [0.2, 0.15, 0.1]},
                            "loc": [0.0, 0.0, 0.05],
                        },
                    },
                    {
                        "op": "modifier.configure",
                        "args": {
                            "target": "$0.name",
                            "action": "upsert",
                            "name": "Bevel",
                            "config": {
                                "type": "BEVEL",
                                "width": 0.003,
                                "segments": 3,
                                "limit_method": "ANGLE",
                                "angle_limit_deg": 30.0,
                                "clamp_overlap": True,
                            },
                        },
                    },
                    {
                        "op": "spatial.verify",
                        "args": {
                            "targets": ["$0.name"],
                            "checks": ["topology", "bounds", "grounding"],
                            "evaluated": True,
                            "ground_z": 0.0,
                            "assertions": {
                                "max_non_manifold_edges": 0,
                                "max_loose_verts": 0,
                                "require_applied_scale": True,
                                "require_positive_volume": True,
                                "require_grounded": True,
                            },
                        },
                    },
                ],
            },
            undo_label="Create beveled Housing",
        )
        parsed = ToolResponse[Any].model_validate({k: v for k, v in batch_resp.items() if k != "id"})
        assert parsed.ok is True
        assert parsed.undo == "Agent: Create beveled Housing"

        # 2. Failing assertion inside scene.batch triggers atomic rollback
        fail_resp = await client.call(
            "scene.batch",
            {
                "rollback_on_error": True,
                "steps": [
                    {
                        "op": "mesh.create",
                        "args": {
                            "name": "FloatingPart",
                            "spec": {"primitive": "box", "dims": [0.1, 0.1, 0.1]},
                            "loc": [1.0, 0.0, 2.0],  # 1.95m above ground_z=0
                        },
                    },
                    {
                        "op": "spatial.verify",
                        "args": {
                            "targets": ["$0.name"],
                            "checks": ["grounding"],
                            "ground_z": 0.0,
                            "assertions": {"require_grounded": True},
                        },
                    },
                ],
            },
            undo_label="Should rollback FloatingPart",
        )
        parsed_fail = ToolResponse[Any].model_validate({k: v for k, v in fail_resp.items() if k != "id"})
        assert parsed_fail.ok is False
        assert parsed_fail.error is not None
        assert parsed_fail.error.code == "ERR_ASSERTION_FAILED"
        assert parsed_fail.error.rolled_back is True

        # Confirm FloatingPart was rolled back while Housing remains
        inspect_resp = await client.call("scene.inspect", {"scope": "scene_tree"})
        obj_names = {o["name"] for o in inspect_resp["data"]["objects"]}
        assert "Housing" in obj_names
        assert "FloatingPart" not in obj_names

        # 3. Export Housing to GLB inside workspace root
        export_resp = await client.call(
            "io.transfer",
            {
                "direction": "export",
                "format": "glb",
                "path": "housing.glb",
                "targets": ["Housing"],
                "_workspace_roots": [str(tmp_path)],
            },
            undo_label="Export Housing GLB",
        )
        assert export_resp["ok"] is True
        glb_file = tmp_path / "housing.glb"
        assert glb_file.exists() and glb_file.stat().st_size > 0
    finally:
        await client.close()
