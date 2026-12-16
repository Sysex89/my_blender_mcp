from __future__ import annotations

import math
from typing import Any

import bpy
from mathutils import Quaternion, Vector

from .. import compat
from ..errors import HandlerError
from ..transaction import window_override

_ALIGN_ROLL_MAP = {
    "GLOBAL_POS_X": Vector((1.0, 0.0, 0.0)),
    "GLOBAL_POS_Y": Vector((0.0, 1.0, 0.0)),
    "GLOBAL_POS_Z": Vector((0.0, 0.0, 1.0)),
    "GLOBAL_NEG_X": Vector((-1.0, 0.0, 0.0)),
    "GLOBAL_NEG_Y": Vector((0.0, -1.0, 0.0)),
    "GLOBAL_NEG_Z": Vector((0.0, 0.0, -1.0)),
}


def _apply_edit_ops(arm_obj: bpy.types.Object, edit_ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    arm_data: bpy.types.Armature = arm_obj.data
    vl = bpy.context.view_layer
    prev_active = vl.objects.active if vl else None
    prev_selected = [o for o in vl.objects if o.select_get()] if vl else []
    summaries: list[dict[str, Any]] = []

    try:
        if vl:
            try:
                for o in prev_selected:
                    o.select_set(False)
                arm_obj.select_set(True)
                vl.objects.active = arm_obj
            except RuntimeError as exc:
                raise HandlerError("ERR_VALIDATION", f"Cannot select armature '{arm_obj.name}': {exc}") from exc

        with window_override():
            bpy.ops.object.mode_set("EXEC_DEFAULT", False, mode="EDIT")

        ebones = arm_data.edit_bones
        for step in edit_ops:
            op = step["op"]

            if op == "add_bone":
                name = step["name"]
                if name in ebones:
                    raise HandlerError("ERR_VALIDATION", f"Bone '{name}' already exists in '{arm_obj.name}'.")
                head = Vector(step["head"])
                tail = Vector(step["tail"])
                if (tail - head).length_squared <= 1e-12:
                    raise HandlerError("ERR_VALIDATION", f"Bone '{name}' head and tail cannot coincide.")
                eb = ebones.new(name)
                eb.head = head
                eb.tail = tail
                eb.roll = math.radians(float(step.get("roll_deg", 0.0)))
                eb.use_deform = bool(step.get("use_deform", True))

                parent_name = step.get("parent")
                if parent_name:
                    p_bone = ebones.get(parent_name)
                    if p_bone is None:
                        raise HandlerError("ERR_NOT_FOUND", f"Parent bone '{parent_name}' not found.")
                    eb.parent = p_bone
                    eb.use_connect = bool(step.get("use_connect", False))

                if step.get("bone_collection"):
                    compat.assign_bone_collection(arm_data, eb, step["bone_collection"])
                summaries.append({"op": op, "bone": eb.name})

            elif op == "update_bone":
                eb = ebones.get(step["name"])
                if eb is None:
                    raise HandlerError("ERR_NOT_FOUND", f"Bone '{step['name']}' not found.")
                if step.get("head") is not None:
                    eb.head = Vector(step["head"])
                if step.get("tail") is not None:
                    eb.tail = Vector(step["tail"])
                if (eb.tail - eb.head).length_squared <= 1e-12:
                    raise HandlerError("ERR_VALIDATION", f"Bone '{eb.name}' head and tail cannot coincide.")
                if step.get("align_roll") is not None:
                    eb.align_roll(_ALIGN_ROLL_MAP[step["align_roll"]])
                elif step.get("roll_deg") is not None:
                    eb.roll = math.radians(float(step["roll_deg"]))
                if step.get("use_deform") is not None:
                    eb.use_deform = bool(step["use_deform"])
                if step.get("bone_collection") is not None:
                    compat.assign_bone_collection(arm_data, eb, step["bone_collection"])
                summaries.append({"op": op, "bone": eb.name})

            elif op == "reparent_bone":
                eb = ebones.get(step["name"])
                if eb is None:
                    raise HandlerError("ERR_NOT_FOUND", f"Bone '{step['name']}' not found.")
                parent_name = step.get("parent")
                if parent_name is None:
                    eb.use_connect = False
                    eb.parent = None
                else:
                    p_bone = ebones.get(parent_name)
                    if p_bone is None:
                        raise HandlerError("ERR_NOT_FOUND", f"Parent bone '{parent_name}' not found.")
                    eb.parent = p_bone
                    eb.use_connect = bool(step.get("use_connect", False))
                summaries.append({"op": op, "bone": eb.name, "parent": parent_name})

            elif op == "delete_bone":
                removed = []
                for bname in step["names"]:
                    eb = ebones.get(bname)
                    if eb is None:
                        raise HandlerError("ERR_NOT_FOUND", f"Bone '{bname}' not found.")
                    ebones.remove(eb)
                    removed.append(bname)
                summaries.append({"op": op, "removed": removed})

            elif op == "symmetrize":
                for eb in ebones:
                    eb.select = True
                    eb.select_head = True
                    eb.select_tail = True
                before = len(ebones)
                with window_override():
                    bpy.ops.armature.symmetrize("EXEC_DEFAULT", False, direction=step.get("direction", "NEGATIVE_X"))
                summaries.append({"op": op, "added": len(ebones) - before})

            else:
                raise HandlerError("ERR_VALIDATION", f"Unknown armature edit_op '{op}'.")
    finally:
        if arm_obj.mode != "OBJECT":
            with window_override():
                bpy.ops.object.mode_set("EXEC_DEFAULT", False, mode="OBJECT")
        if vl:
            try:
                arm_obj.select_set(False)
            except RuntimeError:
                pass
            for o in prev_selected:
                if o.name in bpy.data.objects:
                    try:
                        o.select_set(True)
                    except RuntimeError:
                        pass
            if prev_active and prev_active.name in bpy.data.objects:
                vl.objects.active = prev_active

    return summaries


def _apply_pose_ops(arm_obj: bpy.types.Object, pose_ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pbones = arm_obj.pose.bones
    summaries: list[dict[str, Any]] = []

    for step in pose_ops:
        op = step["op"]

        if op == "set_pose":
            pb = pbones.get(step["bone"])
            if pb is None:
                raise HandlerError("ERR_NOT_FOUND", f"Pose bone '{step['bone']}' not found.")
            if step.get("rotation_mode") is not None:
                pb.rotation_mode = step["rotation_mode"]
            if step.get("loc") is not None:
                pb.location = Vector(step["loc"])
            if step.get("rot_euler_deg") is not None:
                if pb.rotation_mode in ("QUATERNION", "AXIS_ANGLE"):
                    pb.rotation_mode = "XYZ"
                pb.rotation_euler = compat.euler_deg_to_rad(step["rot_euler_deg"])
            if step.get("rot_quat") is not None:
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = Quaternion(step["rot_quat"])
            if step.get("scale") is not None:
                pb.scale = Vector(step["scale"])
            summaries.append({"op": op, "bone": pb.name})

        elif op == "clear_pose":
            names = step.get("bones") or [pb.name for pb in pbones]
            for bname in names:
                pb = pbones.get(bname)
                if pb is None:
                    raise HandlerError("ERR_NOT_FOUND", f"Pose bone '{bname}' not found.")
                pb.location = Vector((0.0, 0.0, 0.0))
                pb.rotation_euler = (0.0, 0.0, 0.0)
                pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
                pb.scale = Vector((1.0, 1.0, 1.0))
            summaries.append({"op": op, "cleared": len(names)})

        elif op == "add_constraint":
            pb = pbones.get(step["bone"])
            if pb is None:
                raise HandlerError("ERR_NOT_FOUND", f"Pose bone '{step['bone']}' not found.")
            ctype = step["constraint_type"]
            con = pb.constraints.new(type=ctype)
            if step.get("name"):
                con.name = step["name"]
            con.influence = float(step.get("influence", 1.0))

            if step.get("target_object") is not None and hasattr(con, "target"):
                con.target = compat.require_object(step["target_object"])
            if step.get("subtarget_bone") is not None and hasattr(con, "subtarget"):
                con.subtarget = step["subtarget_bone"]
            if hasattr(con, "owner_space"):
                con.owner_space = step.get("owner_space", "LOCAL")

            if ctype == "IK":
                con.chain_count = int(step.get("chain_count", 2))
                if step.get("pole_target") is not None:
                    con.pole_target = compat.require_object(step["pole_target"])
                if step.get("pole_subtarget") is not None:
                    con.pole_subtarget = step["pole_subtarget"]
                con.pole_angle = math.radians(float(step.get("pole_angle_deg", 0.0)))

            elif ctype == "LIMIT_ROTATION":
                lo = step.get("limit_min")
                hi = step.get("limit_max")
                if lo is not None or hi is not None:
                    con.use_limit_x = con.use_limit_y = con.use_limit_z = True
                if lo is not None:
                    con.min_x, con.min_y, con.min_z = math.radians(lo[0]), math.radians(lo[1]), math.radians(lo[2])
                if hi is not None:
                    con.max_x, con.max_y, con.max_z = math.radians(hi[0]), math.radians(hi[1]), math.radians(hi[2])

            elif ctype == "LIMIT_LOCATION":
                lo = step.get("limit_min")
                hi = step.get("limit_max")
                if lo is not None:
                    con.use_min_x = con.use_min_y = con.use_min_z = True
                    con.min_x, con.min_y, con.min_z = float(lo[0]), float(lo[1]), float(lo[2])
                if hi is not None:
                    con.use_max_x = con.use_max_y = con.use_max_z = True
                    con.max_x, con.max_y, con.max_z = float(hi[0]), float(hi[1]), float(hi[2])

            summaries.append({"op": op, "bone": pb.name, "constraint": con.name})

        elif op == "remove_constraint":
            pb = pbones.get(step["bone"])
            if pb is None:
                raise HandlerError("ERR_NOT_FOUND", f"Pose bone '{step['bone']}' not found.")
            con = pb.constraints.get(step["name"])
            if con is None:
                raise HandlerError("ERR_NOT_FOUND", f"Constraint '{step['name']}' not found on bone '{pb.name}'.")
            pb.constraints.remove(con)
            summaries.append({"op": op, "bone": pb.name, "removed": step["name"]})

        else:
            raise HandlerError("ERR_VALIDATION", f"Unknown armature pose_op '{op}'.")

    return summaries


def _apply_bind_ops(arm_obj: bpy.types.Object, bind_ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for step in bind_ops:
        mesh_obj = compat.require_object(step["mesh_object"], expected_type="MESH")
        mode = step.get("mode", "ARMATURE_AUTO")

        if mode == "BONE":
            bone_name = step["parent_bone"]
            if bone_name not in arm_obj.data.bones:
                raise HandlerError("ERR_NOT_FOUND", f"Bone '{bone_name}' not found on '{arm_obj.name}'.")
            saved_world = mesh_obj.matrix_world.copy()
            mesh_obj.parent = arm_obj
            mesh_obj.parent_type = "BONE"
            mesh_obj.parent_bone = bone_name
            mesh_obj.matrix_world = saved_world
            summaries.append({"mesh": mesh_obj.name, "mode": mode, "bone": bone_name})
            continue

        # Heat/envelope/empty-group skinning requires parent_set with explicit context override
        with window_override(
            active_object=arm_obj,
            object=arm_obj,
            selected_objects=[mesh_obj, arm_obj],
            selected_editable_objects=[mesh_obj, arm_obj],
        ):
            res = bpy.ops.object.parent_set("EXEC_DEFAULT", False, type=mode)
            if "FINISHED" not in res:
                raise HandlerError("ERR_INTERNAL", f"parent_set({mode}) failed for '{mesh_obj.name}'.")
        summaries.append({"mesh": mesh_obj.name, "mode": mode})

    return summaries


def handle_armature_edit(args: dict[str, Any]) -> dict[str, Any]:
    target = args["target"]
    arm_obj = bpy.data.objects.get(target)
    created = False

    if arm_obj is None:
        if not args.get("create_if_missing", False):
            raise HandlerError("ERR_NOT_FOUND", f"Armature '{target}' does not exist.")
        arm_data = bpy.data.armatures.new(name=target)
        arm_obj = bpy.data.objects.new(name=target, object_data=arm_data)
        arm_obj.location = Vector(args.get("loc", (0.0, 0.0, 0.0)))
        arm_obj.rotation_euler = compat.euler_deg_to_rad(args.get("rot_euler_deg", (0.0, 0.0, 0.0)))
        compat.link_object(arm_obj, args.get("collection"))
        created = True
    elif arm_obj.type != "ARMATURE":
        raise HandlerError("ERR_VALIDATION", f"Object '{target}' has type '{arm_obj.type}', expected 'ARMATURE'.")

    if args.get("show_in_front") is not None:
        arm_obj.show_in_front = bool(args["show_in_front"])
    if args.get("display_type") is not None:
        arm_obj.data.display_type = args["display_type"]

    edit_res = _apply_edit_ops(arm_obj, args.get("edit_ops", [])) if args.get("edit_ops") else []
    pose_res = _apply_pose_ops(arm_obj, args.get("pose_ops", [])) if args.get("pose_ops") else []
    bind_res = _apply_bind_ops(arm_obj, args.get("bind_ops", [])) if args.get("bind_ops") else []

    if bpy.context.view_layer:
        bpy.context.view_layer.update()
    return {
        "name": arm_obj.name,
        "created": created,
        "bone_count": len(arm_obj.data.bones),
        "edit_ops": edit_res,
        "pose_ops": pose_res,
        "bind_ops": bind_res,
    }