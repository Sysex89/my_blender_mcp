# Blender MCP Snippet Audit & Organization Map

Audit of all **54** exported `gemini-code-*` files originally in `/home/pavlos/repos/my_blender_mcp`.

- **32** core modules → moved to target package paths (`mcp_server/`, `blender_extension/`, `tests/`)
- **6** docs & payload examples → moved to `docs/` and `docs/examples/`
- **9** additive patch snippets + **1** partial draft → moved to `_patches/` (ready to merge)
- **5** superseded early drafts + **1** exact byte-for-byte duplicate → moved to `_superseded/` (safe to delete once reviewed)

All 54 files parse cleanly (0 Python syntax errors). No files were deleted during reorganization.

---

## 1. Complete 54-File Mapping

### Core Modules — `mcp_server/` (14 files)

| Original File | New Path | Role & Status |
|---|---|---|
| `gemini-code-1797351694018.py` | `mcp_server/config.py` | `ServerConfig`, `ToolsetName` — needs `_patches/additions_verify_batch_and_config.py` merged |
| `gemini-code-1797351661083.py` | `mcp_server/compact.py` | `CompactOptions`, `quantize_float`, `CompactSerializer` — complete |
| `gemini-code-1797351664639.py` | `mcp_server/schema_flatten.py` | `SchemaFlattenOptions`, `flatten_pydantic_schema` — complete |
| `gemini-code-1797351658017.py` | `mcp_server/registry.py` | `ToolSpec`, `build_mcp_tools`, `dispatch_tool_call` — needs `_patches/server_build_tool_result.py` + `TOOL_SPECS` list |
| `gemini-code-1797352378610.py` | `mcp_server/ipc_client.py` | `BlenderIPCClient`, framing, discovery, headless auto-spawn — complete |
| `gemini-code-1797352703805.py` | `mcp_server/skills.py` | `SkillMetadata`, `SkillDocument`, `SkillRegistry` — complete |
| `gemini-code-1797351711794.py` | `mcp_server/schemas/common.py` | `StrictModel`, `MutatingArgs`, `ActiveContext`, `ToolResponse`, `ErrorCode` — needs `ColorRGB`, `QuatWXYZ` from `_patches/additions_common_and_scene_schemas.py` |
| `gemini-code-1797351706986.py` | `mcp_server/schemas/scene.py` | `SceneInspectArgs`, `ObjectManageArgs`, `HistoryUndoArgs`, `IoTransferArgs` — needs camera/light/empty actions from `_patches/additions_common_and_scene_schemas.py` + 4 inspect scopes |
| `gemini-code-1797351700090.py` | `mcp_server/schemas/modeling.py` | `MeshCreateArgs`, `MeshEditBmeshArgs`, `ModifierConfigureArgs`, `NodeGraphBuildArgs`, `UvOperateArgs` — complete |
| `gemini-code-1797351696110.py` | `mcp_server/schemas/verify_batch.py` | `SpatialVerifyArgs`, `ViewportCaptureArgs`, `SceneBatchArgs` — needs curve/armature/anim steps from `_patches/additions_verify_batch_and_config.py` |
| `gemini-code-1797351682026.py` | `mcp_server/schemas/curve.py` | `CurveManageArgs` + Bezier/NURBS/Poly spline specs — complete |
| `gemini-code-1797351678504.py` | `mcp_server/schemas/rigging.py` | `ArmatureEditArgs` + edit/pose/bind ops — complete |
| `gemini-code-1797351673758.py` | `mcp_server/schemas/animation.py` | `AnimKeyframeArgs` + keyframe tracks/actions — complete |
| `gemini-code-1797352711500.md` | `mcp_server/skills/hard_surface_bevel.md` | Full `hard_surface_bevel` workflow skill playbook — complete |

### Core Modules — `blender_extension/` (17 files)

| Original File | New Path | Role & Status |
|---|---|---|
| `gemini-code-1797351766843.py` | `blender_extension/__init__.py` | Extension `register`/`unregister`, `MCP_OT_toggle_server`, `MCP_PT_status_panel` — complete |
| `gemini-code-1797351651668.py` | `blender_extension/errors.py` | `HandlerError`, `SpatialAssertionError` — complete |
| `gemini-code-1797352024893.py` | `blender_extension/compat.py` | Blender 4.2–5.x compat base — needs `_patches/additions_compat_io.py` & `_patches/additions_compat_nodes.py` merged |
| `gemini-code-1797352386278.py` | `blender_extension/headless_runner.py` | Headless Blender CLI bootstrap & main-thread pump loop — complete |
| `gemini-code-1797352047533.py` | `blender_extension/handlers/dispatch.py` | `resolve_batch_refs`, `handle_scene_batch`, `dispatch_op` — needs full `DISPATCH` from `_patches/additions_dispatch_full_table.py` |
| `gemini-code-1797352540975.py` | `blender_extension/handlers/inspect.py` | `handle_scene_inspect` (11 scopes) — complete |
| `gemini-code-1797352030717.py` | `blender_extension/handlers/object_ops.py` | `handle_object_manage` (14 actions) — complete |
| `gemini-code-1797352022771.py` | `blender_extension/handlers/mesh.py` | `handle_mesh_create`, `handle_mesh_edit_bmesh` — complete |
| `gemini-code-1797352035341.py` | `blender_extension/handlers/curve.py` | `handle_curve_manage` — complete |
| `gemini-code-1797352485290.py` | `blender_extension/handlers/modifiers.py` | `handle_modifier_configure` — complete |
| `gemini-code-1797352494511.py` | `blender_extension/handlers/nodes.py` | `handle_nodegraph_build` — complete |
| `gemini-code-1797352501240.py` | `blender_extension/handlers/uv.py` | `handle_uv_operate` — complete |
| `gemini-code-1797352038595.py` | `blender_extension/handlers/rigging.py` | `handle_armature_edit` — complete |
| `gemini-code-1797352043119.py` | `blender_extension/handlers/animation.py` | `handle_anim_keyframe` — complete |
| `gemini-code-1797351642380.py` | `blender_extension/handlers/spatial.py` | `handle_spatial_verify` (BVHTree, topology, grounding, clearance, UV health) — complete |
| `gemini-code-1797352179767.py` | `blender_extension/handlers/viewport.py` | `handle_viewport_capture` (auto-framing camera, base64 output) — complete |
| `gemini-code-1797352208282.py` | `blender_extension/handlers/io_transfer.py` | `handle_io_transfer` (sandboxed import/export/append) — complete |

### Tests (1 file)

| Original File | New Path | Role & Status |
|---|---|---|
| `gemini-code-1797351655308.py` | `tests/test_flatten_and_compact.py` | Unit tests for `schema_flatten` and `CompactSerializer` |

### Docs & Examples (6 files)

| Original File | New Path | Description |
|---|---|---|
| `gemini-code-1797351721294.txt` | `docs/architecture_tree.txt` | Planned repository layout |
| `gemini-code-1797351757443.txt` | `docs/ipc_diagram.txt` | IPC socket + main-thread timer pump diagram |
| `gemini-code-1797351669190.json` | `docs/examples/batch_hero_camera_keyframe.json` | Sample `scene.batch`: create camera + keyframe push-in |
| `gemini-code-1797351717133.json` | `docs/examples/batch_bracket_request.json` | Sample `scene.batch` request (earlier schema style) |
| `gemini-code-1797351715012.json` | `docs/examples/batch_bracket_response.json` | Sample compact `ToolResponse` |
| `gemini-code-1797351738778.json` | `docs/examples/active_context_sample.json` | Sample `ActiveContext` snapshot |

### Remaining Patches & Partial Drafts — `_patches/` (4 files, pending Step 2)

> 6 additive patches were merged into their target modules and removed, along with all 6 files in `_superseded/`.

| New Path | Target Module (Step 2) |
|---|---|
| `_patches/server_create_bridge.py` | `mcp_server/server.py` (`create_bridge` IPC + context push wiring) |
| `_patches/server_skill_resources.py` | `mcp_server/server.py` (`list_skill_resources`, `read_skill_resource`) |
| `_patches/ipc_server_headless_additions.py` | `blender_extension/ipc_server.py` (`active_client_count`, `pump_once`, atomic `_write_private_json`) |
| `_patches/transaction_draft.py` | `blender_extension/transaction.py` (early `AgentUndoTransaction` draft; needs `rollback_on_error`, `window_override`, `handle_history_undo`) |

---

## 2. Cross-Check Audit Findings

### Clean Alignments (Verified)
- **Zero missing `compat.*` helpers** once `_patches/additions_compat_io.py` and `_patches/additions_compat_nodes.py` are merged into `blender_extension/compat.py`.
- **Zero missing `ServerConfig` attributes** referenced across `mcp_server/` modules (all 30 fields match).
- **100% `ErrorCode` parity**: all 12 error codes in `schemas/common.py` match every `ERR_*` raised by handlers and `ipc_client.py` (no missing or dead codes).
- **Schema ↔ Handler arg alignment**: `object.manage` (14 actions), `mesh.create`/`mesh.edit_bmesh`, `curve.manage`, `modifier.configure`, `nodegraph.build`, `uv.operate`, `armature.edit`, `anim.keyframe`, `spatial.verify`, `viewport.capture`, and `io.transfer` match cleanly once patches are merged.

### Drift & Fixes Status
1. **[FIXED]** `SceneInspectArgs.scope` in `mcp_server/schemas/scene.py` updated with `node_catalog`, `armature_detail`, `animation_detail`, and `blend_audit`.
2. **[FIXED]** `dispatch_tool_call` in `mcp_server/registry.py` wired to `build_tool_result` so `viewport.capture` emits an `ImageContent` block.
3. **[PENDING Step 2]** `AgentUndoTransaction` (`_patches/transaction_draft.py`) needs `rollback_on_error: bool = True`, plus `window_override` and `handle_history_undo` when creating `blender_extension/transaction.py`.

---

## 3. Missing Files Required for a Runnable Repo

| Missing File | Purpose & Required Interface |
|---|---|
| `pyproject.toml` | Package metadata, Python ≥3.11, deps (`mcp`, `pydantic>=2`, `pydantic-settings`, `pyyaml`, `pytest`), CLI entrypoint |
| `blender_extension/blender_manifest.toml` | Blender 4.2+ / 5.x Extension manifest (zero pip deps) |
| `mcp_server/server.py` | Full MCP stdio/HTTP entrypoint assembling `TOOL_SPECS`, `create_bridge`, `build_mcp_tools`, `dispatch_tool_call`, `blender://context/active` resource, and skill resources |
| `blender_extension/ipc_server.py` | Background socket server (Unix/TCP framed JSON, discovery JSON, auth token) + `bpy.app.timers` main-thread pump, `broadcast_ctx_changed`, `active_client_count`, `pump_once`, `endpoint_info` |
| `blender_extension/context_watcher.py` | `ContextWatcher(on_change, max_selected)` tracking `rev`, `active_context` snapshot, msgbus/depsgraph/undo hooks |
| `blender_extension/transaction.py` | Full `AgentUndoTransaction(label, rollback_on_error=True)`, `window_override(...)` context manager, `handle_history_undo(args)` |
| `README.md` / `.gitignore` | Setup, installation, and repo hygiene |
