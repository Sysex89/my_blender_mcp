from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_server.config import ServerConfig
from mcp_server.ipc_client import BlenderIPCClient
from mcp_server.server import list_skill_resources, read_skill_resource
from mcp_server.skills import SkillRegistry


def test_skill_registry_bundled_and_filtering(tmp_path: Path):
    extra_skill = tmp_path / "inspect_audit.md"
    extra_skill.write_text(
        """---
id: scene_audit_playbook
summary: Non-mutating checklist for auditing blend files and verifying topology.
aliases:
  - audit
  - health check
requires_toolsets:
  - core
  - verify
object_types:
  - CAMERA
min_blender: "5.0"
mutating: false
---

# Scene Audit Playbook

Run `scene.inspect(scope="blend_audit")` first.
""",
        encoding="utf-8",
    )

    reg = SkillRegistry(extra_dirs=[tmp_path])
    cfg = ServerConfig()

    # Both bundled hard_surface_bevel and custom scene_audit_playbook load
    assert reg.get("hard_surface_bevel", cfg) is not None
    assert reg.get("chamfer", cfg) is not None  # alias lookup
    assert reg.get("scene_audit_playbook", cfg) is not None

    # min_blender filtering: 4.5 excludes 5.0-only skill, keeps 4.2 skill
    eligible_45 = [doc.meta.id for doc, _ in reg.list_eligible(cfg, blender_version=[4, 5, 0])]
    assert "hard_surface_bevel" in eligible_45
    assert "scene_audit_playbook" not in eligible_45

    # 5.0 includes both; active MESH boosts hard_surface_bevel to top
    eligible_50_mesh = reg.list_eligible(
        cfg,
        blender_version=[5, 0, 0],
        active_ctx={"active": {"type": "MESH"}},
    )
    assert eligible_50_mesh[0][0].meta.id == "hard_surface_bevel"
    assert eligible_50_mesh[0][1] is True

    # Active CAMERA boosts scene_audit_playbook to top
    eligible_50_cam = reg.list_eligible(
        cfg,
        blender_version=[5, 0, 0],
        active_ctx={"active": {"type": "CAMERA"}},
    )
    assert eligible_50_cam[0][0].meta.id == "scene_audit_playbook"
    assert eligible_50_cam[0][1] is True

    # read_only=True excludes mutating skills
    cfg_ro = ServerConfig(read_only=True)
    ro_ids = [doc.meta.id for doc, _ in reg.list_eligible(cfg_ro, blender_version=[5, 0, 0])]
    assert "scene_audit_playbook" in ro_ids
    assert "hard_surface_bevel" not in ro_ids

    # Toolset filtering
    cfg_no_mesh = ServerConfig(enabled_toolsets=["core", "verify"])
    assert reg.get("hard_surface_bevel", cfg_no_mesh) is None

    # Search finds bevel via alias
    hits = reg.search("fillet weighted normal", cfg, blender_version=[4, 5, 0])
    assert hits and hits[0].meta.id == "hard_surface_bevel"


def test_skill_resources_helpers():
    cfg = ServerConfig()
    reg = SkillRegistry()
    client = BlenderIPCClient(cfg)
    client.blender_version = [4, 5, 0]
    client.latest_ctx = {"active": {"type": "MESH"}}

    resources = list_skill_resources(reg, cfg, client)
    uris = [str(r.uri) for r in resources]
    assert "blender://skills/index" in uris
    assert "blender://skills/hard_surface_bevel" in uris

    idx_text, idx_mime = read_skill_resource("blender://skills/index", reg, cfg, client)
    assert idx_mime == "application/json"
    idx_data = json.loads(idx_text)
    assert any(s["id"] == "hard_surface_bevel" for s in idx_data["skills"])

    body, body_mime = read_skill_resource("blender://skills/hard_surface_bevel", reg, cfg, client)
    assert body_mime == "text/markdown"
    assert "Hard-Surface Bevel" in body

    with pytest.raises(KeyError):
        read_skill_resource("blender://skills/does_not_exist", reg, cfg, client)
