from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy

from .. import compat
from ..errors import HandlerError
from ..transaction import window_override


def _ensure_active_uv_layer(mesh: bpy.types.Mesh, layer_name: str) -> bpy.types.MeshUVLoopLayer:
    layer = mesh.uv_layers.get(layer_name)
    if layer is None:
        layer = mesh.uv_layers.new(name=layer_name)
    mesh.uv_layers.active = layer
    layer.active_render = True
    return layer


def _bmesh_seam_op(obj: bpy.types.Object, op: str, angle_limit_deg: float) -> dict[str, Any]:
    mesh: bpy.types.Mesh = obj.data
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.normal_update()
        if op == "clear_seams":
            cleared = 0
            for e in bm.edges:
                if e.seam:
                    e.seam = False
                    cleared += 1
            bm.to_mesh(mesh)
            mesh.update()
            return {"name": obj.name, "cleared_seams": cleared}

        threshold = math.radians(angle_limit_deg)
        marked = 0
        for e in bm.edges:
            is_sharp = len(e.link_faces) == 2 and e.calc_face_angle(0.0) >= threshold
            if is_sharp:
                e.seam = True
                marked += 1
        bm.to_mesh(mesh)
        mesh.update()
        return {"name": obj.name, "marked_seams": marked}
    finally:
        bm.free()


def _edit_mode_uv_op(
    obj: bpy.types.Object,
    op: str,
    *,
    uv_layer: str,
    angle_limit_deg: float,
    island_margin: float,
    rotate_islands: bool,
) -> dict[str, Any]:
    mesh: bpy.types.Mesh = obj.data
    layer = _ensure_active_uv_layer(mesh, uv_layer)

    vl = bpy.context.view_layer
    prev_active = vl.objects.active if vl else None
    prev_selected = [o for o in vl.objects if o.select_get()] if vl else []

    if vl:
        for o in prev_selected:
            o.select_set(False)
        obj.select_set(True)
        vl.objects.active = obj

    try:
        with window_override():
            bpy.ops.object.mode_set("EXEC_DEFAULT", False, mode="EDIT")
            bpy.ops.mesh.select_all("EXEC_DEFAULT", False, action="SELECT")

            if op == "smart_project":
                res = compat.call_operator_filtered(
                    bpy.ops.uv.smart_project,
                    angle_limit=math.radians(angle_limit_deg),
                    island_margin=island_margin,
                    correct_aspect=True,
                    scale_to_bounds=False,
                )
            elif op == "unwrap_angle_based":
                res = compat.call_operator_filtered(
                    bpy.ops.uv.unwrap,
                    method="ANGLE_BASED",
                    margin=island_margin,
                    fill_holes=True,
                    correct_aspect=True,
                )
            elif op == "unwrap_conformal":
                res = compat.call_operator_filtered(
                    bpy.ops.uv.unwrap,
                    method="CONFORMAL",
                    margin=island_margin,
                    fill_holes=True,
                    correct_aspect=True,
                )
            elif op == "pack_islands":
                bpy.ops.uv.select_all("EXEC_DEFAULT", False, action="SELECT")
                res = compat.call_operator_filtered(
                    bpy.ops.uv.pack_islands,
                    rotate=rotate_islands,
                    margin=island_margin,
                )
            else:
                raise HandlerError("ERR_VALIDATION", f"Unknown uv.operate op '{op}'.")

        if "FINISHED" not in res:
            raise HandlerError("ERR_INTERNAL", f"UV operator '{op}' did not finish on '{obj.name}'.")

        return {"name": obj.name, "uv_layer": layer.name, "op": op}
    finally:
        if obj.mode != "OBJECT":
            with window_override():
                bpy.ops.object.mode_set("EXEC_DEFAULT", False, mode="OBJECT")
        if vl:
            obj.select_set(False)
            for o in prev_selected:
                if o.name in bpy.data.objects:
                    o.select_set(True)
            if prev_active is not None and prev_active.name in bpy.data.objects:
                vl.objects.active = prev_active


def handle_uv_operate(args: dict[str, Any]) -> dict[str, Any]:
    op: str = args["op"]
    uv_layer: str = args.get("uv_layer", "UVMap")
    angle_limit_deg: float = float(args.get("angle_limit_deg", 66.0))
    island_margin: float = float(args.get("island_margin", 0.01))
    rotate_islands: bool = bool(args.get("rotate_islands", True))
    req_scale: bool = bool(args.get("require_applied_scale", True))

    objs = [compat.require_object(name, expected_type="MESH") for name in args["targets"]]
    if req_scale and op not in ("clear_seams", "auto_seams_by_angle"):
        for obj in objs:
            compat.check_applied_scale(obj)

    results = []
    for obj in objs:
        if op in ("auto_seams_by_angle", "clear_seams"):
            results.append(_bmesh_seam_op(obj, op, angle_limit_deg))
        else:
            results.append(
                _edit_mode_uv_op(
                    obj,
                    op,
                    uv_layer=uv_layer,
                    angle_limit_deg=angle_limit_deg,
                    island_margin=island_margin,
                    rotate_islands=rotate_islands,
                )
            )

    return {"op": op, "results": results}