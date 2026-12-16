from __future__ import annotations

import math
from typing import Any

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

from .. import compat
from ..errors import HandlerError


def _obj_rot_matrix(obj: bpy.types.Object) -> Matrix:
    mode = getattr(obj, "rotation_mode", "XYZ")
    if mode == "QUATERNION":
        return obj.rotation_quaternion.to_matrix().to_4x4()
    if mode == "AXIS_ANGLE":
        aa = obj.rotation_axis_angle
        axis = Vector((aa[1], aa[2], aa[3]))
        if axis.length_squared <= 1e-12:
            return Matrix.Identity(4)
        return Matrix.Rotation(aa[0], 4, axis.normalized())
    return obj.rotation_euler.to_matrix().to_4x4()


def _set_obj_rotation_from_euler(obj: bpy.types.Object, eul: Euler) -> None:
    mode = getattr(obj, "rotation_mode", "XYZ")
    if mode == "QUATERNION":
        obj.rotation_quaternion = eul.to_quaternion()
    elif mode == "AXIS_ANGLE":
        q = eul.to_quaternion()
        axis, angle = q.to_axis_angle()
        if axis.length_squared <= 1e-12:
            obj.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
        else:
            obj.rotation_axis_angle = (angle, axis.x, axis.y, axis.z)
    else:
        obj.rotation_euler = eul


def _apply_data_transform(obj: bpy.types.Object, *, apply_loc: bool, apply_rot: bool, apply_scale: bool) -> None:
    if not (apply_loc or apply_rot or apply_scale):
        return
    if obj.data is None or not hasattr(obj.data, "transform"):
        raise HandlerError("ERR_VALIDATION", f"Object '{obj.name}' ({obj.type}) does not support transform apply.")
    if obj.data.users > 1:
        obj.data = obj.data.copy()

    loc = obj.location.copy()
    rot_mat = _obj_rot_matrix(obj)
    scale_mat = Matrix.Diagonal((obj.scale.x, obj.scale.y, obj.scale.z, 1.0))

    m_orig = Matrix.Translation(loc) @ rot_mat @ scale_mat
    m_rem = (
        (Matrix.Identity(4) if apply_loc else Matrix.Translation(loc))
        @ (Matrix.Identity(4) if apply_rot else rot_mat)
        @ (Matrix.Identity(4) if apply_scale else scale_mat)
    )
    bake = m_rem.inverted_safe() @ m_orig
    obj.data.transform(bake)
    if bake.determinant() < 0.0 and obj.type == "MESH" and hasattr(obj.data, "flip_normals"):
        obj.data.flip_normals()
    if hasattr(obj.data, "update"):
        obj.data.update()

    if apply_loc:
        obj.location = Vector((0.0, 0.0, 0.0))
    if apply_rot:
        mode = getattr(obj, "rotation_mode", "XYZ")
        if mode == "QUATERNION":
            obj.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        elif mode == "AXIS_ANGLE":
            obj.rotation_axis_angle = (0.0, 0.0, 1.0, 0.0)
        else:
            obj.rotation_euler = (0.0, 0.0, 0.0)
    if apply_scale:
        obj.scale = Vector((1.0, 1.0, 1.0))


def _set_origin_pure_data(obj: bpy.types.Object, mode: str) -> list[float]:
    if obj.data is None or not hasattr(obj.data, "transform"):
        raise HandlerError("ERR_VALIDATION", f"Object '{obj.name}' ({obj.type}) cannot shift data origin.")
    if bpy.context.view_layer:
        bpy.context.view_layer.update()
    if obj.data.users > 1:
        obj.data = obj.data.copy()

    if mode in ("world", "cursor"):
        world_target = Vector((0.0, 0.0, 0.0)) if mode == "world" else bpy.context.scene.cursor.location.copy()
        local_delta = obj.matrix_world.inverted_safe() @ world_target
    elif mode == "geometry" and obj.type == "MESH" and len(obj.data.vertices) > 0:
        local_delta = sum((v.co for v in obj.data.vertices), Vector((0.0, 0.0, 0.0))) / len(obj.data.vertices)
    else:
        corners = [Vector(c) for c in obj.bound_box]
        min_pt = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
        max_pt = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
        center = (min_pt + max_pt) * 0.5
        local_delta = Vector((center.x, center.y, min_pt.z)) if mode == "bounds_bottom_center" else center

    obj.data.transform(Matrix.Translation(-local_delta))
    if hasattr(obj.data, "update"):
        obj.data.update()

    parent_shift = obj.matrix_basis.to_3x3() @ local_delta
    obj.location = obj.location + parent_shift
    return [obj.location.x, obj.location.y, obj.location.z]


def handle_object_manage(args: dict[str, Any]) -> dict[str, Any]:
    cmd: dict[str, Any] = args["command"]
    action: str = cmd["action"]

    if action == "transform":
        updated = []
        rel = bool(cmd.get("relative", False))
        for name in cmd["targets"]:
            obj = compat.require_object(name)
            if cmd.get("loc") is not None:
                v = Vector(cmd["loc"])
                obj.location = (obj.location + v) if rel else v
            if cmd.get("rot_euler_deg") is not None:
                e = compat.euler_deg_to_rad(cmd["rot_euler_deg"])
                mode = getattr(obj, "rotation_mode", "XYZ")
                if mode == "QUATERNION":
                    if rel:
                        cur = obj.rotation_quaternion.to_euler("XYZ")
                        _set_obj_rotation_from_euler(obj, Euler((cur.x + e.x, cur.y + e.y, cur.z + e.z), "XYZ"))
                    else:
                        _set_obj_rotation_from_euler(obj, e)
                elif mode == "AXIS_ANGLE":
                    if rel:
                        aa = obj.rotation_axis_angle
                        axis = Vector((aa[1], aa[2], aa[3]))
                        cur = (
                            Quaternion(axis.normalized(), aa[0]).to_euler("XYZ")
                            if axis.length_squared > 1e-12
                            else Euler((0.0, 0.0, 0.0), "XYZ")
                        )
                        _set_obj_rotation_from_euler(obj, Euler((cur.x + e.x, cur.y + e.y, cur.z + e.z), "XYZ"))
                    else:
                        _set_obj_rotation_from_euler(obj, e)
                elif rel:
                    obj.rotation_euler = (
                        obj.rotation_euler.x + e.x,
                        obj.rotation_euler.y + e.y,
                        obj.rotation_euler.z + e.z,
                    )
                else:
                    obj.rotation_euler = e
            if cmd.get("scale") is not None:
                s = Vector(cmd["scale"])
                if rel:
                    obj.scale = Vector((obj.scale.x * s.x, obj.scale.y * s.y, obj.scale.z * s.z))
                else:
                    obj.scale = s
            _apply_data_transform(
                obj,
                apply_loc=bool(cmd.get("apply_loc", False)),
                apply_rot=bool(cmd.get("apply_rot", False)),
                apply_scale=bool(cmd.get("apply_scale", False)),
            )
            updated.append(obj.name)
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {"action": action, "targets": updated}

    if action == "parent":
        parent_name = cmd.get("parent")
        parent_obj = compat.require_object(parent_name) if parent_name else None
        keep_xform = bool(cmd.get("keep_transform", True))
        children = []
        for name in cmd["children"]:
            child = compat.require_object(name)
            if parent_obj is not None:
                anc = parent_obj
                while anc is not None:
                    if anc == child:
                        raise HandlerError(
                            "ERR_VALIDATION",
                            f"Cannot parent '{child.name}' to '{parent_obj.name}': would create a parent cycle.",
                        )
                    anc = anc.parent
            saved_world = child.matrix_world.copy()
            child.parent = parent_obj
            if parent_obj is not None:
                child.parent_type = "OBJECT"
                if keep_xform:
                    child.matrix_parent_inverse = parent_obj.matrix_world.inverted_safe()
                    child.matrix_world = saved_world
            elif keep_xform:
                child.matrix_world = saved_world
            children.append(child.name)
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {"action": action, "parent": parent_name, "children": children}

    if action == "collection_link":
        col = compat.ensure_collection(cmd["collection"], create_if_missing=bool(cmd.get("create_if_missing", True)))
        move = bool(cmd.get("move", True))
        moved = []
        for name in cmd["targets"]:
            obj = compat.require_object(name)
            compat.link_object(obj, col.name, move=move)
            moved.append(obj.name)
        return {"action": action, "collection": col.name, "targets": moved}

    if action == "duplicate":
        src = compat.require_object(cmd["target"])
        dup = src.copy()
        if not cmd.get("linked_data", False) and src.data is not None:
            dup.data = src.data.copy()
        if cmd.get("new_name"):
            dup.name = cmd["new_name"]
        dup.location = src.location + Vector(cmd.get("offset", (0.0, 0.0, 0.0)))
        for col in src.users_collection:
            col.objects.link(dup)
        if not dup.users_collection:
            compat.link_object(dup)
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {"action": action, "name": dup.name, "source": src.name}

    if action == "delete":
        purge = bool(cmd.get("purge_orphan_data", True))
        deleted = []
        orphan_data = []
        for name in cmd["targets"]:
            obj = compat.require_object(name)
            data_block = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            deleted.append(name)
            if purge and data_block is not None and data_block.users == 0:
                orphan_data.append(data_block)
        for db in orphan_data:
            if db.users == 0:
                bpy.data.batch_remove(ids=(db,))
        return {"action": action, "deleted": deleted}

    if action == "set_shading":
        updated = []
        for name in cmd["targets"]:
            obj = compat.require_object(name, expected_type="MESH")
            compat.set_shading(obj, mode=cmd["mode"], angle_deg=float(cmd.get("angle_deg", 30.0)))
            updated.append(obj.name)
        return {"action": action, "mode": cmd["mode"], "targets": updated}

    if action == "set_origin":
        origins = {}
        for name in cmd["targets"]:
            obj = compat.require_object(name)
            origins[obj.name] = _set_origin_pure_data(obj, cmd["mode"])
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {"action": action, "mode": cmd["mode"], "origins": origins}

    if action == "assign_material":
        mat = bpy.data.materials.get(cmd["material"])
        if mat is None:
            raise HandlerError("ERR_NOT_FOUND", f"Material '{cmd['material']}' does not exist.")
        slot_idx = cmd.get("slot_index")
        assigned = []
        for name in cmd["targets"]:
            obj = compat.require_object(name)
            if not hasattr(obj.data, "materials"):
                raise HandlerError("ERR_VALIDATION", f"Object '{name}' ({obj.type}) does not support materials.")
            mats = obj.data.materials
            if slot_idx is None:
                if len(mats) == 0:
                    mats.append(mat)
                else:
                    mats[0] = mat
            else:
                while len(mats) <= slot_idx:
                    mats.append(None)
                mats[slot_idx] = mat
            assigned.append(obj.name)
        return {"action": action, "material": mat.name, "targets": assigned}

    if action == "set_visibility":
        updated = []
        for name in cmd["targets"]:
            obj = compat.require_object(name)
            if cmd.get("viewport") is not None:
                obj.hide_viewport = not bool(cmd["viewport"])
            if cmd.get("render") is not None:
                obj.hide_render = not bool(cmd["render"])
            if cmd.get("display_type") is not None:
                obj.display_type = cmd["display_type"]
            updated.append(obj.name)
        return {"action": action, "targets": updated}

    if action == "rename":
        obj = compat.require_object(cmd["target"])
        old = obj.name
        obj.name = cmd["new_name"]
        return {"action": action, "old_name": old, "name": obj.name}

    if action == "create_camera":
        cam_data = bpy.data.cameras.new(name=cmd["name"])
        cam_obj = bpy.data.objects.new(name=cmd["name"], object_data=cam_data)
        loc = Vector(cmd.get("loc", (0.0, -5.0, 2.0)))
        cam_obj.location = loc
        if cmd.get("look_at") is not None:
            cam_obj.rotation_euler = compat.look_at_rotation(loc, Vector(cmd["look_at"]))
        elif cmd.get("rot_euler_deg") is not None:
            cam_obj.rotation_euler = compat.euler_deg_to_rad(cmd["rot_euler_deg"])

        cam_data.type = cmd.get("camera_type", "PERSP")
        cam_data.lens = float(cmd.get("lens_mm", 50.0))
        cam_data.ortho_scale = float(cmd.get("ortho_scale", 6.0))
        cam_data.sensor_width = float(cmd.get("sensor_width_mm", 36.0))
        cam_data.clip_start = float(cmd.get("clip_start", 0.1))
        cam_data.clip_end = float(cmd.get("clip_end", 1000.0))

        dof_target = cmd.get("dof_target")
        dof_dist = cmd.get("dof_distance")
        if dof_target is not None or dof_dist is not None:
            cam_data.dof.use_dof = True
            cam_data.dof.aperture_fstop = float(cmd.get("dof_fstop", 2.8))
            if dof_target is not None:
                cam_data.dof.focus_object = compat.require_object(dof_target)
            else:
                cam_data.dof.focus_object = None
            if dof_dist is not None:
                cam_data.dof.focus_distance = float(dof_dist)

        col = compat.link_object(cam_obj, cmd.get("collection"))
        if cmd.get("set_active", True):
            bpy.context.scene.camera = cam_obj
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {"action": action, "name": cam_obj.name, "collection": col.name}

    if action == "configure_camera":
        cam_obj = compat.require_object(cmd["target"], expected_type="CAMERA")
        cam_data: bpy.types.Camera = cam_obj.data
        if cmd.get("camera_type") is not None:
            cam_data.type = cmd["camera_type"]
        if cmd.get("lens_mm") is not None:
            cam_data.lens = float(cmd["lens_mm"])
        if cmd.get("ortho_scale") is not None:
            cam_data.ortho_scale = float(cmd["ortho_scale"])
        if cmd.get("sensor_width_mm") is not None:
            cam_data.sensor_width = float(cmd["sensor_width_mm"])
        if cmd.get("shift") is not None:
            cam_data.shift_x, cam_data.shift_y = float(cmd["shift"][0]), float(cmd["shift"][1])
        if cmd.get("clip_start") is not None:
            cam_data.clip_start = float(cmd["clip_start"])
        if cmd.get("clip_end") is not None:
            cam_data.clip_end = float(cmd["clip_end"])

        explicit_dof = cmd.get("dof_enabled")
        if cmd.get("dof_target") is not None:
            if explicit_dof is None:
                cam_data.dof.use_dof = True
            cam_data.dof.focus_object = compat.require_object(cmd["dof_target"])
        if cmd.get("dof_distance") is not None:
            if explicit_dof is None:
                cam_data.dof.use_dof = True
            if cmd.get("dof_target") is None:
                cam_data.dof.focus_object = None
            cam_data.dof.focus_distance = float(cmd["dof_distance"])
        if explicit_dof is not None:
            cam_data.dof.use_dof = bool(explicit_dof)
        if cmd.get("dof_fstop") is not None:
            cam_data.dof.aperture_fstop = float(cmd["dof_fstop"])
        if cmd.get("look_at") is not None:
            if bpy.context.view_layer:
                bpy.context.view_layer.update()
            world_rot = compat.look_at_rotation(cam_obj.matrix_world.translation, Vector(cmd["look_at"]))
            if cam_obj.parent is not None:
                parent_mat = (cam_obj.parent.matrix_world @ cam_obj.matrix_parent_inverse).to_3x3()
                local_mat = parent_mat.inverted_safe() @ world_rot.to_matrix()
                local_eul = local_mat.to_euler("XYZ")
            else:
                local_eul = world_rot
            _set_obj_rotation_from_euler(cam_obj, local_eul)
        if cmd.get("set_active") is True:
            bpy.context.scene.camera = cam_obj
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {"action": action, "name": cam_obj.name}

    if action == "create_light":
        ltype = cmd.get("light_type", "AREA")
        light_data = bpy.data.lights.new(name=cmd["name"], type=ltype)
        light_data.energy = float(cmd.get("energy", 100.0))
        light_data.color = tuple(cmd.get("color", (1.0, 1.0, 1.0)))
        size = float(cmd.get("size", 1.0))
        if ltype == "AREA":
            light_data.size = size
        elif ltype in ("POINT", "SPOT"):
            light_data.shadow_soft_size = size
            if ltype == "SPOT":
                light_data.spot_size = math.radians(float(cmd.get("spot_size_deg", 45.0)))
        elif ltype == "SUN":
            light_data.angle = math.radians(min(max(size, 0.1), 180.0))

        light_obj = bpy.data.objects.new(name=cmd["name"], object_data=light_data)
        loc = Vector(cmd.get("loc", (2.0, -2.0, 4.0)))
        light_obj.location = loc
        if cmd.get("look_at") is not None:
            light_obj.rotation_euler = compat.look_at_rotation(loc, Vector(cmd["look_at"]))
        elif cmd.get("rot_euler_deg") is not None:
            light_obj.rotation_euler = compat.euler_deg_to_rad(cmd["rot_euler_deg"])
        col = compat.link_object(light_obj, cmd.get("collection"))
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {"action": action, "name": light_obj.name, "light_type": ltype, "collection": col.name}

    if action == "create_empty":
        empty_obj = bpy.data.objects.new(name=cmd["name"], object_data=None)
        empty_obj.empty_display_type = cmd.get("display_type", "PLAIN_AXES")
        empty_obj.empty_display_size = float(cmd.get("display_size", 0.5))
        empty_obj.location = Vector(cmd.get("loc", (0.0, 0.0, 0.0)))
        empty_obj.rotation_euler = compat.euler_deg_to_rad(cmd.get("rot_euler_deg", (0.0, 0.0, 0.0)))
        col = compat.link_object(empty_obj, cmd.get("collection"))
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {"action": action, "name": empty_obj.name, "collection": col.name}

    raise HandlerError("ERR_VALIDATION", f"Unknown object.manage action '{action}'.")