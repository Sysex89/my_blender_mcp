from __future__ import annotations

import math
from typing import Any

import bpy

from .. import compat
from ..errors import HandlerError


def _escape_rna_key(name: str) -> str:
    return name.replace("\\", "\\\\").replace('"', '\\"')


def _resolve_anim_binding(
    target: str,
    prop: str,
    subtarget: str | None,
    *,
    mutate: bool = True,
) -> tuple[bpy.types.ID, list[tuple[str, int]], bool]:
    """
    Returns (id_block, [(data_path, array_index), ...], convert_deg_to_rad).
    """
    if prop == "shader_input":
        mat = bpy.data.materials.get(target)
        if mat is None:
            raise HandlerError("ERR_NOT_FOUND", f"Material '{target}' does not exist.")
        if not mat.node_tree:
            raise HandlerError("ERR_VALIDATION", f"Material '{target}' has no node tree.")
        if not subtarget or ":" not in subtarget:
            raise HandlerError("ERR_VALIDATION", "shader_input subtarget must be '<node_name>:<socket_name>'.")
        node_name, sock_name = subtarget.split(":", 1)
        node = mat.node_tree.nodes.get(node_name)
        if node is None:
            raise HandlerError("ERR_NOT_FOUND", f"Shader node '{node_name}' not found on '{target}'.")
        sock = compat.find_node_socket(node.inputs, sock_name)
        if not hasattr(sock, "default_value"):
            raise HandlerError(
                "ERR_VALIDATION",
                f"Input socket '{sock.name}' on node '{node_name}' has no animatable default_value.",
            )
        sock_idx = list(node.inputs).index(sock)
        path = f'nodes["{_escape_rna_key(node.name)}"].inputs[{sock_idx}].default_value'
        return mat.node_tree, [(path, 0)], False

    obj = compat.require_object(target)

    if prop == "loc":
        return obj, [("location", 0), ("location", 1), ("location", 2)], False
    if prop == "rot_euler_deg":
        if mutate and getattr(obj, "rotation_mode", "XYZ") in ("QUATERNION", "AXIS_ANGLE"):
            obj.rotation_mode = "XYZ"
        return obj, [("rotation_euler", 0), ("rotation_euler", 1), ("rotation_euler", 2)], True
    if prop == "rot_quat":
        if mutate:
            obj.rotation_mode = "QUATERNION"
        return obj, [("rotation_quaternion", i) for i in range(4)], False
    if prop == "scale":
        return obj, [("scale", 0), ("scale", 1), ("scale", 2)], False
    if prop == "hide_viewport":
        return obj, [("hide_viewport", 0)], False
    if prop == "hide_render":
        return obj, [("hide_render", 0)], False

    # Camera datablock (obj.data)
    if prop in ("camera_lens_mm", "camera_ortho_scale", "camera_dof_dist", "camera_dof_fstop", "camera_shift"):
        if obj.type != "CAMERA":
            raise HandlerError("ERR_VALIDATION", f"'{target}' is not a CAMERA for prop '{prop}'.")
        cam: bpy.types.Camera = obj.data
        if prop == "camera_lens_mm":
            return cam, [("lens", 0)], False
        if prop == "camera_ortho_scale":
            return cam, [("ortho_scale", 0)], False
        if prop == "camera_dof_dist":
            if mutate:
                cam.dof.use_dof = True
            return cam, [("dof.focus_distance", 0)], False
        if prop == "camera_dof_fstop":
            if mutate:
                cam.dof.use_dof = True
            return cam, [("dof.aperture_fstop", 0)], False
        return cam, [("shift_x", 0), ("shift_y", 0)], False

    # Light datablock (obj.data)
    if prop in ("light_energy", "light_color"):
        if obj.type != "LIGHT":
            raise HandlerError("ERR_VALIDATION", f"'{target}' is not a LIGHT for prop '{prop}'.")
        if prop == "light_energy":
            return obj.data, [("energy", 0)], False
        return obj.data, [("color", 0), ("color", 1), ("color", 2)], False

    # Pose bones on armature object datablock
    if prop in ("pose_loc", "pose_rot_euler_deg", "pose_rot_quat", "pose_scale"):
        if obj.type != "ARMATURE":
            raise HandlerError("ERR_VALIDATION", f"'{target}' is not an ARMATURE for prop '{prop}'.")
        pb = obj.pose.bones.get(subtarget or "")
        if pb is None:
            raise HandlerError("ERR_NOT_FOUND", f"Pose bone '{subtarget}' not found on '{target}'.")
        base = f'pose.bones["{_escape_rna_key(pb.name)}"]'
        if prop == "pose_loc":
            return obj, [(f"{base}.location", i) for i in range(3)], False
        if prop == "pose_rot_euler_deg":
            if mutate and pb.rotation_mode in ("QUATERNION", "AXIS_ANGLE"):
                pb.rotation_mode = "XYZ"
            return obj, [(f"{base}.rotation_euler", i) for i in range(3)], True
        if prop == "pose_rot_quat":
            if mutate:
                pb.rotation_mode = "QUATERNION"
            return obj, [(f"{base}.rotation_quaternion", i) for i in range(4)], False
        return obj, [(f"{base}.scale", i) for i in range(3)], False

    if prop == "shape_key":
        sk = getattr(obj.data, "shape_keys", None)
        if sk is None or subtarget not in sk.key_blocks:
            raise HandlerError("ERR_NOT_FOUND", f"Shape key '{subtarget}' not found on '{target}'.")
        return sk, [(f'key_blocks["{_escape_rna_key(subtarget)}"].value', 0)], False

    if prop == "modifier_prop":
        if not subtarget or ":" not in subtarget:
            raise HandlerError("ERR_VALIDATION", "modifier_prop subtarget must be '<modifier_name>:<prop_or_socket>'.")
        mod_name, prop_key = subtarget.split(":", 1)
        mod = obj.modifiers.get(mod_name)
        if mod is None:
            raise HandlerError("ERR_NOT_FOUND", f"Modifier '{mod_name}' not found on '{target}'.")
        m_esc = _escape_rna_key(mod.name)
        if hasattr(mod, prop_key):
            return obj, [(f'modifiers["{m_esc}"].{prop_key}', 0)], False
        return obj, [(f'modifiers["{m_esc}"]["{_escape_rna_key(prop_key)}"]', 0)], False

    raise HandlerError("ERR_VALIDATION", f"Unsupported canonical animation prop '{prop}'.")


def _insert_track_keyframes(track: dict[str, Any]) -> dict[str, Any]:
    id_block, bindings, deg_to_rad = _resolve_anim_binding(
        track["target"],
        track["prop"],
        track.get("subtarget"),
    )
    action_name = track.get("action_name")
    slot_name = track.get("slot_name")

    fcurves = [
        compat.get_or_create_fcurve(
            id_block,
            data_path=path,
            index=idx,
            action_name=action_name,
            slot_name=slot_name,
        )
        for path, idx in bindings
    ]

    inserted = 0
    for pt in track["points"]:
        frame = float(pt["frame"])
        raw_val = pt["value"]
        vals = list(raw_val) if isinstance(raw_val, (list, tuple)) else [raw_val]
        interp = pt.get("interpolation", "BEZIER")
        easing = pt.get("easing", "AUTO")
        handle_type = pt.get("handle_type", "AUTO_CLAMPED")

        for fc, v in zip(fcurves, vals):
            numeric = float(v)
            if deg_to_rad:
                numeric = math.radians(numeric)
            kp = fc.keyframe_points.insert(frame=frame, value=numeric, options={"FAST"})
            kp.interpolation = interp
            kp.easing = easing
            kp.handle_left_type = handle_type
            kp.handle_right_type = handle_type
            inserted += 1

    for fc in fcurves:
        fc.update()

    return {
        "target": track["target"],
        "prop": track["prop"],
        "channels": len(fcurves),
        "keyframes_written": inserted,
    }


def _resolve_datablock_for_action(target: str, datablock: str) -> bpy.types.ID:
    if datablock == "material":
        mat = bpy.data.materials.get(target)
        if mat is None:
            raise HandlerError("ERR_NOT_FOUND", f"Material '{target}' does not exist.")
        return mat.node_tree if getattr(mat, "node_tree", None) is not None else mat
    obj = compat.require_object(target)
    if datablock == "data":
        if obj.data is None:
            raise HandlerError("ERR_VALIDATION", f"Object '{target}' has no datablock.")
        return obj.data
    return obj


def handle_anim_keyframe(args: dict[str, Any]) -> dict[str, Any]:
    cmd: dict[str, Any] = args["command"]
    action: str = cmd["action"]

    if action == "set_keyframes":
        results = [_insert_track_keyframes(tr) for tr in cmd["tracks"]]
        if bpy.context.view_layer:
            bpy.context.view_layer.update()
        return {"action": action, "tracks": results}

    if action == "delete_keyframes":
        prop = cmd.get("prop")
        frames = cmd.get("frames")
        frame_set = {round(float(f), 4) for f in frames} if frames is not None else None

        if prop is not None:
            id_block, bindings, _ = _resolve_anim_binding(
                cmd["target"],
                prop,
                cmd.get("subtarget"),
                mutate=False,
            )
            targets_to_scan = [id_block]
            paths: set[str] | None = {path for path, _ in bindings}
        else:
            target_name = cmd["target"]
            obj = bpy.data.objects.get(target_name)
            if obj is not None:
                targets_to_scan = [obj]
                if obj.data is not None:
                    targets_to_scan.append(obj.data)
                    sk = getattr(obj.data, "shape_keys", None)
                    if sk is not None:
                        targets_to_scan.append(sk)
            else:
                mat = bpy.data.materials.get(target_name)
                if mat is None:
                    raise HandlerError("ERR_NOT_FOUND", f"Object or material '{target_name}' does not exist.")
                targets_to_scan = [mat]
                if getattr(mat, "node_tree", None) is not None:
                    targets_to_scan.append(mat.node_tree)
            paths = None

        removed_curves = 0
        removed_points = 0
        for id_block in targets_to_scan:
            fcurves_col, all_fcs = compat.find_fcurves(id_block)
            if fcurves_col is None:
                continue

            matched = [fc for fc in all_fcs if paths is None or fc.data_path in paths]
            for fc in matched:
                if frame_set is None:
                    fcurves_col.remove(fc)
                    removed_curves += 1
                else:
                    kps = fc.keyframe_points
                    for i in range(len(kps) - 1, -1, -1):
                        if round(float(kps[i].co.x), 4) in frame_set:
                            kps.remove(kps[i], fast=True)
                            removed_points += 1
                    fc.update()
                    if len(kps) == 0:
                        fcurves_col.remove(fc)
                        removed_curves += 1

        return {"action": action, "removed_points": removed_points, "removed_curves": removed_curves}

    if action == "assign_action":
        id_block = _resolve_datablock_for_action(cmd["target"], cmd.get("datablock", "object"))
        act_name = cmd.get("action_name")
        if act_name is None:
            if id_block.animation_data:
                id_block.animation_data.action = None
            return {"action": action, "target": cmd["target"], "assigned": None}

        if not cmd.get("create_if_missing", True) and bpy.data.actions.get(act_name) is None:
            raise HandlerError("ERR_NOT_FOUND", f"Action '{act_name}' does not exist.")
        act, slot = compat.ensure_action_and_slot(
            id_block,
            action_name=act_name,
            slot_name=cmd.get("slot_name"),
        )
        return {
            "action": action,
            "target": cmd["target"],
            "assigned": act.name,
            "slot": getattr(slot, "name_display", None) if slot is not None else None,
        }

    if action == "configure_timeline":
        scene = bpy.context.scene
        if cmd.get("frame_start") is not None:
            scene.frame_start = int(cmd["frame_start"])
        if cmd.get("frame_end") is not None:
            scene.frame_end = int(cmd["frame_end"])
        if cmd.get("frame_current") is not None:
            scene.frame_set(int(cmd["frame_current"]))
        if cmd.get("fps") is not None:
            fps_val = float(cmd["fps"])
            if fps_val < 1e-4:
                raise HandlerError("ERR_VALIDATION", "fps must be >= 0.0001.")
            rounded = round(fps_val)
            if abs(fps_val - rounded) < 1e-4:
                scene.render.fps = int(rounded)
                scene.render.fps_base = 1.0
            else:
                scene.render.fps = int(math.ceil(fps_val))
                scene.render.fps_base = scene.render.fps / fps_val
        return {
            "action": action,
            "frame_start": scene.frame_start,
            "frame_end": scene.frame_end,
            "frame_current": scene.frame_current,
            "fps": round(scene.render.fps / scene.render.fps_base, 4),
        }

    raise HandlerError("ERR_VALIDATION", f"Unknown anim.keyframe action '{action}'.")