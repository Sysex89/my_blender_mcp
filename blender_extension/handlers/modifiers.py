from __future__ import annotations

import math
import os
from typing import Any

import bpy

from .. import compat
from ..errors import HandlerError
from ..transaction import window_override


def _max_mesh_verts() -> int:
    return int(os.environ.get("BLENDER_MCP_MAX_MESH_VERTS", "250000"))


def _guard_vertex_budget(obj: bpy.types.Object, mod_type: str, cfg: dict[str, Any]) -> None:
    if obj.type != "MESH" or obj.data is None:
        return
    budget = _max_mesh_verts()
    base_faces = max(len(obj.data.polygons), 1)

    if mod_type == "SUBSURF":
        levels = max(int(cfg.get("levels", 2)), int(cfg.get("render_levels", 2)))
        est_verts = base_faces * (4 ** levels)
        if est_verts > budget:
            raise HandlerError(
                "ERR_LIMIT_EXCEEDED",
                f"Subsurf levels={levels} on '{obj.name}' estimated at ~{est_verts} verts (budget {budget}).",
                hint="Lower levels/render_levels or simplify base topology first.",
            )

    elif mod_type == "REMESH" and cfg.get("mode", "VOXEL") == "VOXEL":
        voxel = float(cfg.get("voxel_size", 0.02))
        dims = obj.dimensions
        surface_area = 2.0 * (dims.x * dims.y + dims.y * dims.z + dims.z * dims.x)
        est_verts = int(surface_area / max(voxel * voxel, 1e-12))
        if est_verts > budget:
            raise HandlerError(
                "ERR_LIMIT_EXCEEDED",
                f"Voxel remesh ({voxel}m) on '{obj.name}' estimated at ~{est_verts} verts (budget {budget}).",
                hint="Increase voxel_size before remeshing.",
            )


def _configure_modifier(obj: bpy.types.Object, mod: bpy.types.Modifier, cfg: dict[str, Any]) -> list[str]:
    mtype = cfg["type"]
    applied_inputs: list[str] = []

    if mtype == "BEVEL":
        mod.width = float(cfg.get("width", 0.002))
        mod.segments = int(cfg.get("segments", 3))
        mod.limit_method = cfg.get("limit_method", "ANGLE")
        mod.angle_limit = math.radians(float(cfg.get("angle_limit_deg", 30.0)))
        mod.use_clamp_overlap = bool(cfg.get("clamp_overlap", True))
        mod.harden_normals = bool(cfg.get("harden_normals", False))

    elif mtype == "BOOLEAN":
        operand = compat.require_object(cfg["operand_object"], expected_type="MESH")
        mod.operation = cfg["operation"]
        mod.operand_type = "OBJECT"
        mod.object = operand
        solver = cfg.get("solver", "EXACT")
        # Blender 5.x replaced FAST with FLOAT; map gracefully across 4.2–5.x
        valid_solvers = {it.identifier for it in mod.bl_rna.properties["solver"].enum_items}
        if solver not in valid_solvers:
            solver = "FLOAT" if (solver == "FAST" and "FLOAT" in valid_solvers) else "EXACT"
        mod.solver = solver
        if cfg.get("hide_operand", True):
            operand.display_type = "WIRE"
            operand.hide_render = True

    elif mtype == "SOLIDIFY":
        mod.thickness = float(cfg.get("thickness", 0.005))
        mod.offset = float(cfg.get("offset", -1.0))
        mod.use_even_offset = bool(cfg.get("use_even_offset", True))

    elif mtype == "SUBSURF":
        mod.levels = int(cfg.get("levels", 2))
        mod.render_levels = int(cfg.get("render_levels", 2))
        mod.subdivision_type = cfg.get("subdivision_type", "CATMULL_CLARK")

    elif mtype == "ARRAY":
        mod.count = int(cfg.get("count", 2))
        rel = cfg.get("relative_offset")
        const = cfg.get("constant_offset")
        mod.use_relative_offset = rel is not None
        if rel is not None:
            mod.relative_offset_displace = tuple(rel)
        mod.use_constant_offset = const is not None
        if const is not None:
            mod.constant_offset_displace = tuple(const)
        mod.use_merge_vertices = bool(cfg.get("use_merge_vertices", False))

    elif mtype == "MIRROR":
        axes = cfg.get("use_axis", (True, False, False))
        mod.use_axis = (bool(axes[0]), bool(axes[1]), bool(axes[2]))
        mod.use_clip = bool(cfg.get("use_clip", True))
        mirror_obj = cfg.get("mirror_object")
        mod.mirror_object = compat.require_object(mirror_obj) if mirror_obj else None

    elif mtype == "WEIGHTED_NORMAL":
        mod.keep_sharp = bool(cfg.get("keep_sharp", True))
        mod.weight = int(cfg.get("weight", 50))

    elif mtype == "REMESH":
        mod.mode = cfg.get("mode", "VOXEL")
        mod.voxel_size = float(cfg.get("voxel_size", 0.02))

    elif mtype == "NODES":
        ng = bpy.data.node_groups.get(cfg["node_group"])
        if ng is None or ng.bl_idname != "GeometryNodeTree":
            raise HandlerError(
                "ERR_NOT_FOUND",
                f"GeometryNodeTree '{cfg['node_group']}' not found.",
            )
        mod.node_group = ng
        for k, v in cfg.get("inputs", {}).items():
            ident = compat.set_geonodes_modifier_input(mod, k, v)
            applied_inputs.append(ident)

    else:
        raise HandlerError("ERR_VALIDATION", f"Unsupported modifier type '{mtype}'.")

    return applied_inputs


def handle_modifier_configure(args: dict[str, Any]) -> dict[str, Any]:
    obj = compat.require_object(args["target"])
    action: str = args.get("action", "upsert")
    mod_name: str | None = args.get("name")

    if action == "upsert":
        cfg: dict[str, Any] = args["config"]
        mtype: str = cfg["type"]
        _guard_vertex_budget(obj, mtype, cfg)

        mod = obj.modifiers.get(mod_name) if mod_name else None
        if mod is not None and mod.type != mtype:
            raise HandlerError(
                "ERR_VALIDATION",
                f"Existing modifier '{mod.name}' has type '{mod.type}', cannot upsert as '{mtype}'.",
            )
        created = False
        if mod is None:
            mod = obj.modifiers.new(name=mod_name or mtype.title(), type=mtype)
            if mod is None:
                raise HandlerError(
                    "ERR_VALIDATION",
                    f"Object '{obj.name}' ({obj.type}) does not support modifier type '{mtype}'.",
                )
            created = True

        applied_inputs = _configure_modifier(obj, mod, cfg)
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        out: dict[str, Any] = {
            "action": action,
            "target": obj.name,
            "modifier": mod.name,
            "type": mod.type,
            "created": created,
            "stack_index": list(obj.modifiers).index(mod),
        }
        if applied_inputs:
            out["updated_inputs"] = applied_inputs
        return out

    mod = obj.modifiers.get(mod_name or "")
    if mod is None:
        raise HandlerError("ERR_NOT_FOUND", f"Modifier '{mod_name}' not found on '{obj.name}'.")

    if action == "remove":
        obj.modifiers.remove(mod)
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {"action": action, "target": obj.name, "removed": mod_name}

    if action == "apply":
        if obj.data is not None and obj.data.users > 1:
            obj.data = obj.data.copy()
        try:
            with window_override():
                with bpy.context.temp_override(active_object=obj, object=obj, selected_objects=[obj]):
                    res = bpy.ops.object.modifier_apply("EXEC_DEFAULT", False, modifier=mod.name)
        except RuntimeError as exc:
            raise HandlerError("ERR_VALIDATION", f"Cannot apply modifier '{mod_name}' on '{obj.name}': {exc}") from exc
        if "FINISHED" not in res:
            raise HandlerError("ERR_INTERNAL", f"Failed to apply modifier '{mod_name}' on '{obj.name}'.")
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {
            "action": action,
            "target": obj.name,
            "applied": mod_name,
            "verts": len(obj.data.vertices) if obj.type == "MESH" else None,
        }

    if action == "reorder":
        raw_idx = args.get("index")
        target_idx = 0 if raw_idx is None else int(raw_idx)
        clamped = max(0, min(target_idx, len(obj.modifiers) - 1))
        try:
            with window_override():
                with bpy.context.temp_override(active_object=obj, object=obj, selected_objects=[obj]):
                    res = bpy.ops.object.modifier_move_to_index(
                        "EXEC_DEFAULT",
                        False,
                        modifier=mod.name,
                        index=clamped,
                    )
        except RuntimeError as exc:
            raise HandlerError("ERR_VALIDATION", f"Cannot reorder modifier '{mod_name}' on '{obj.name}': {exc}") from exc
        if "FINISHED" not in res:
            raise HandlerError("ERR_INTERNAL", f"Failed to reorder modifier '{mod_name}'.")
        return {"action": action, "target": obj.name, "modifier": mod.name, "stack_index": clamped}

    raise HandlerError("ERR_VALIDATION", f"Unknown modifier.configure action '{action}'.")