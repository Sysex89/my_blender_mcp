from __future__ import annotations

import math
from typing import Any

import bpy
from mathutils import Vector

from .. import compat
from ..errors import HandlerError


def _append_splines(curve_data: bpy.types.Curve, splines_spec: list[dict[str, Any]]) -> int:
    added_points = 0
    for s_spec in splines_spec:
        stype = s_spec["spline_type"]
        pts = s_spec["points"]
        spline = curve_data.splines.new(type=stype)

        if stype == "BEZIER":
            if len(pts) > 1:
                spline.bezier_points.add(len(pts) - 1)
            for bp, p_spec in zip(spline.bezier_points, pts):
                bp.co = Vector(p_spec["co"])
                bp.radius = float(p_spec.get("radius", 1.0))
                bp.tilt = math.radians(float(p_spec.get("tilt_deg", 0.0)))

                hl_type = p_spec.get("handle_left_type", "AUTO")
                hr_type = p_spec.get("handle_right_type", "AUTO")
                hl = p_spec.get("handle_left")
                hr = p_spec.get("handle_right")

                # Set explicit FREE/ALIGNED coordinates after type assignment so Blender preserves them
                if hl is not None:
                    bp.handle_left_type = hl_type if hl_type in ("FREE", "ALIGNED") else "FREE"
                    bp.handle_left = Vector(hl)
                else:
                    bp.handle_left_type = hl_type

                if hr is not None:
                    bp.handle_right_type = hr_type if hr_type in ("FREE", "ALIGNED") else "FREE"
                    bp.handle_right = Vector(hr)
                else:
                    bp.handle_right_type = hr_type

            spline.resolution_u = int(s_spec.get("resolution_u", 12))
            spline.use_cyclic_u = bool(s_spec.get("cyclic", False))

        elif stype in ("NURBS", "POLY"):
            if len(pts) > 1:
                spline.points.add(len(pts) - 1)
            for sp, p_spec in zip(spline.points, pts):
                x, y, z = p_spec["co"]
                w = float(p_spec.get("weight", 1.0))
                sp.co = (x, y, z, w)
                sp.radius = float(p_spec.get("radius", 1.0))
                sp.tilt = math.radians(float(p_spec.get("tilt_deg", 0.0)))

            spline.use_cyclic_u = bool(s_spec.get("cyclic", False))
            if stype == "NURBS":
                spline.order_u = min(int(s_spec.get("order_u", 4)), len(pts))
                spline.use_endpoint_u = bool(s_spec.get("use_endpoint_u", True))
                spline.resolution_u = int(s_spec.get("resolution_u", 12))
        else:
            raise HandlerError("ERR_VALIDATION", f"Unsupported spline_type '{stype}'.")

        added_points += len(pts)
    return added_points


def _apply_geometry(curve_data: bpy.types.Curve, geom: dict[str, Any]) -> None:
    dims = geom.get("dimensions", "3D")
    curve_data.dimensions = dims
    curve_data.resolution_u = int(geom.get("resolution_u", 12))
    curve_data.extrude = float(geom.get("extrude", 0.0))
    curve_data.bevel_depth = float(geom.get("bevel_depth", 0.0))
    curve_data.bevel_resolution = int(geom.get("bevel_resolution", 4))
    curve_data.use_fill_caps = bool(geom.get("use_fill_caps", False))
    fill_mode = geom.get("fill_mode")
    if fill_mode is None:
        fill_mode = "NONE" if dims == "2D" else "FULL"
    valid_fill = ("NONE", "BACK", "FRONT", "BOTH") if dims == "2D" else ("FULL", "BACK", "FRONT", "HALF")
    if fill_mode not in valid_fill:
        raise HandlerError(
            "ERR_VALIDATION",
            f"fill_mode='{fill_mode}' is invalid for {dims} curve; expected one of {valid_fill}.",
        )
    curve_data.fill_mode = fill_mode
    curve_data.twist_mode = geom.get("twist_mode", "MINIMUM")

    bevel_obj_name = geom.get("bevel_object")
    if bevel_obj_name is not None:
        curve_data.bevel_mode = "OBJECT"
        curve_data.bevel_object = compat.require_object(bevel_obj_name, expected_type="CURVE")
    else:
        curve_data.bevel_mode = "ROUND"
        curve_data.bevel_object = None

    taper_obj_name = geom.get("taper_object")
    curve_data.taper_object = (
        compat.require_object(taper_obj_name, expected_type="CURVE") if taper_obj_name is not None else None
    )


def handle_curve_manage(args: dict[str, Any]) -> dict[str, Any]:
    action: str = args["action"]
    target: str = args["target"]

    if action == "create":
        curve_data = bpy.data.curves.new(name=target, type="CURVE")
        if args.get("geometry"):
            _apply_geometry(curve_data, args["geometry"])
        else:
            curve_data.dimensions = "3D"
        pts = _append_splines(curve_data, args["splines"])

        obj = bpy.data.objects.new(name=target, object_data=curve_data)
        obj.location = Vector(args.get("loc", (0.0, 0.0, 0.0)))
        obj.rotation_euler = compat.euler_deg_to_rad(args.get("rot_euler_deg", (0.0, 0.0, 0.0)))
        col = compat.link_object(obj, args.get("collection"))
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {
            "action": action,
            "name": obj.name,
            "collection": col.name,
            "splines": len(curve_data.splines),
            "points": pts,
        }

    obj = compat.require_object(target, expected_type="CURVE")
    curve_data: bpy.types.Curve = obj.data

    if action == "replace_splines":
        curve_data.splines.clear()
        pts = _append_splines(curve_data, args["splines"])
        if args.get("geometry"):
            _apply_geometry(curve_data, args["geometry"])
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {"action": action, "name": obj.name, "splines": len(curve_data.splines), "points": pts}

    if action == "append_splines":
        pts = _append_splines(curve_data, args["splines"])
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {"action": action, "name": obj.name, "splines": len(curve_data.splines), "added_points": pts}

    if action == "configure_geometry":
        _apply_geometry(curve_data, args["geometry"])
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {"action": action, "name": obj.name}

    if action == "convert_to_mesh":
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(depsgraph)
        mesh_name = args.get("mesh_name") or f"{obj.name}_Mesh"
        new_mesh = bpy.data.meshes.new_from_object(
            eval_obj,
            preserve_all_data_layers=True,
            depsgraph=depsgraph,
        )
        new_mesh.name = mesh_name
        mesh_obj = bpy.data.objects.new(name=mesh_name, object_data=new_mesh)
        mesh_obj.matrix_world = obj.matrix_world.copy()
        for col in obj.users_collection:
            col.objects.link(mesh_obj)
        if not mesh_obj.users_collection:
            compat.link_object(mesh_obj)

        if not args.get("keep_original", True):
            old_data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if old_data.users == 0:
                bpy.data.curves.remove(old_data)

        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {
            "action": action,
            "name": mesh_obj.name,
            "verts": len(new_mesh.vertices),
            "faces": len(new_mesh.polygons),
        }

    raise HandlerError("ERR_VALIDATION", f"Unknown curve.manage action '{action}'.")