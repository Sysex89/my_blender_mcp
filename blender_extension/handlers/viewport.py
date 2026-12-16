from __future__ import annotations

import base64
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import bpy
from mathutils import Euler, Vector

from .. import compat
from ..errors import HandlerError
from ..transaction import window_override

_GEOMETRY_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT", "VOLUME", "ARMATURE"}

# Unit vectors pointing FROM target TO camera in Blender's right-handed Z-up space
_VIEW_OFFSET_DIRS: dict[str, Vector] = {
    "iso": Vector((1.0, -1.0, 0.8)).normalized(),
    "front": Vector((0.0, -1.0, 0.0)),
    "back": Vector((0.0, 1.0, 0.0)),
    "right": Vector((1.0, 0.0, 0.0)),
    "left": Vector((-1.0, 0.0, 0.0)),
    "top": Vector((0.0, 0.0, 1.0)),
    "bottom": Vector((0.0, 0.0, -1.0)),
}

_FORMAT_SPEC: dict[str, tuple[str, str, str, int]] = {
    # format -> (blender file_format, extension, mime_type, quality)
    "webp": ("WEBP", ".webp", "image/webp", 82),
    "jpeg": ("JPEG", ".jpg", "image/jpeg", 85),
    "png": ("PNG", ".png", "image/png", 15),  # PNG uses compression (0..100)
}


def _find_primary_view3d() -> tuple[Any, Any, Any] | None:
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return None

    best: tuple[Any, Any, Any] | None = None
    best_px = -1
    for win in wm.windows:
        if not win.screen:
            continue
        for area in win.screen.areas:
            if area.type != "VIEW_3D":
                continue
            px = area.width * area.height
            if px <= best_px:
                continue
            win_region = next((r for r in area.regions if r.type == "WINDOW"), None)
            if win_region is not None and area.spaces.active is not None:
                best_px = px
                best = (win, area, win_region)
    return best


def _collect_focus_objects(focus_names: list[str] | None) -> list[bpy.types.Object]:
    if focus_names:
        return [compat.require_object(name) for name in focus_names]

    vl = bpy.context.view_layer
    if vl is None:
        return []
    res: list[bpy.types.Object] = []
    for obj in vl.objects:
        if obj.type not in _GEOMETRY_TYPES:
            continue
        try:
            vis = obj.visible_get()
        except RuntimeError:
            vis = not obj.hide_viewport
        if vis:
            res.append(obj)
    return res


def _combined_world_aabb(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    if not objs:
        return Vector((-0.5, -0.5, -0.5)), Vector((0.5, 0.5, 0.5))

    depsgraph = bpy.context.evaluated_depsgraph_get()
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []

    for obj in objs:
        eval_obj = obj.evaluated_get(depsgraph)
        mat = eval_obj.matrix_world
        bb = getattr(eval_obj, "bound_box", None)
        if bb:
            for corner in bb:
                w = mat @ Vector(corner)
                xs.append(w.x)
                ys.append(w.y)
                zs.append(w.z)
        else:
            w = mat.translation
            xs.extend((w.x - 0.1, w.x + 0.1))
            ys.extend((w.y - 0.1, w.y + 0.1))
            zs.extend((w.z - 0.1, w.z + 0.1))

    lo = Vector((min(xs), min(ys), min(zs)))
    hi = Vector((max(xs), max(ys), max(zs)))

    # Guard degenerate zero-volume bounds (single empty or flat point cloud)
    if (hi - lo).length_squared < 1e-8:
        pad = Vector((0.1, 0.1, 0.1))
        return lo - pad, hi + pad
    return lo, hi


def _aabb_corners(lo: Vector, hi: Vector) -> list[Vector]:
    return [
        Vector((x, y, z))
        for x in (lo.x, hi.x)
        for y in (lo.y, hi.y)
        for z in (lo.z, hi.z)
    ]


def _compute_camera_pose(
    view: str,
    lo: Vector,
    hi: Vector,
    *,
    lens_mm: float,
    sensor_width_mm: float,
    width: int,
    height: int,
    padding: float,
    custom_loc: list[float] | None,
    custom_target: list[float] | None,
) -> tuple[Vector, Euler, Vector, float, float]:
    """Returns (cam_loc, cam_euler, target_pt, clip_start, clip_end)."""
    center = (lo + hi) * 0.5

    if view == "custom":
        if custom_loc is None or custom_target is None:
            raise HandlerError("ERR_VALIDATION", "camera_loc and camera_target are required when view='custom'.")
        cam_loc = Vector(custom_loc)
        target = Vector(custom_target)
        rot = compat.look_at_rotation(cam_loc, target)
        dist = max((cam_loc - target).length, 0.05)
        span = max((hi - lo).length, 1.0)
        return cam_loc, rot, target, max(0.001, dist * 0.01), max(1000.0, (dist + span) * 4.0)

    if view == "top":
        rot = Euler((0.0, 0.0, 0.0), "XYZ")
    elif view == "bottom":
        rot = Euler((math.pi, 0.0, 0.0), "XYZ")
    else:
        offset_dir = _VIEW_OFFSET_DIRS[view]
        rot = (-offset_dir).to_track_quat("-Z", "Y").to_euler("XYZ")

    rot_mat = rot.to_matrix()
    right = rot_mat @ Vector((1.0, 0.0, 0.0))
    up = rot_mat @ Vector((0.0, 1.0, 0.0))
    back = rot_mat @ Vector((0.0, 0.0, 1.0))  # Camera looks down -Z, so +Z points back toward camera

    # With sensor_fit='HORIZONTAL', horizontal half-FOV is fixed by sensor_width / (2 * lens)
    tan_hx = (sensor_width_mm * 0.5) / lens_mm
    tan_hy = tan_hx * (float(height) / float(width))

    corners = _aabb_corners(lo, hi)
    req_dist = 0.05
    max_z = -math.inf
    min_z = math.inf

    for c in corners:
        rel = c - center
        x = abs(rel.dot(right))
        y = abs(rel.dot(up))
        z = rel.dot(back)
        max_z = max(max_z, z)
        min_z = min(min_z, z)
        d_x = z + (x * padding) / tan_hx
        d_y = z + (y * padding) / tan_hy
        req_dist = max(req_dist, d_x, d_y)

    # Guarantee camera sits strictly outside the nearest AABB corner
    req_dist = max(req_dist, max_z + 0.05)
    cam_loc = center + back * req_dist

    near_obj = max(req_dist - max_z, 0.01)
    far_obj = max(req_dist - min_z, near_obj + 1.0)
    clip_start = max(0.001, min(0.1, near_obj * 0.1))
    clip_end = max(1000.0, far_obj * 4.0)
    return cam_loc, rot, center, clip_start, clip_end


def handle_viewport_capture(args: dict[str, Any]) -> dict[str, Any]:
    view: str = args.get("view", "iso")
    shading: str = args.get("shading", "SOLID")
    show_overlays: bool = bool(args.get("show_overlays", False))
    lens_mm: float = float(args.get("lens_mm", 50.0))
    padding: float = float(args.get("frame_padding", 1.2))
    fmt: str = args.get("format", "webp")

    max_px = int(os.environ.get("BLENDER_MCP_MAX_CAPTURE_PX", "1024"))
    width = min(int(args.get("width", 640)), max_px)
    height = min(int(args.get("height", 480)), max_px)

    if fmt not in _FORMAT_SPEC:
        raise HandlerError("ERR_VALIDATION", f"Unsupported capture format '{fmt}'.")
    bl_fmt, ext, mime_type, quality = _FORMAT_SPEC[fmt]

    view3d = _find_primary_view3d()
    if view == "user" and view3d is None:
        raise HandlerError(
            "ERR_MODE_CONFLICT",
            "view='user' requires an active 3D Viewport (unavailable in --background mode).",
            hint="Use view='iso', 'front', 'top', or 'custom' in headless sessions.",
        )

    scene = bpy.context.scene
    render = scene.render
    img_cfg = render.image_settings

    # Snapshot all scene/render state restored unconditionally in finally
    saved_render: dict[str, Any] = {
        "camera": scene.camera,
        "engine": render.engine,
        "res_x": render.resolution_x,
        "res_y": render.resolution_y,
        "res_pct": render.resolution_percentage,
        "filepath": render.filepath,
        "use_ext": render.use_file_extension,
        "fmt": img_cfg.file_format,
        "color_mode": img_cfg.color_mode,
        "quality": img_cfg.quality,
        "compression": img_cfg.compression,
    }
    if hasattr(img_cfg, "media_type"):
        saved_render["media_type"] = img_cfg.media_type
    if hasattr(render, "use_border"):
        saved_render["use_border"] = render.use_border
    if hasattr(render, "use_sequencer"):
        saved_render["use_sequencer"] = render.use_sequencer

    saved_display_shading: dict[str, Any] | None = None
    disp_shading = getattr(getattr(scene, "display", None), "shading", None)
    if disp_shading is not None:
        saved_display_shading = {
            "light": getattr(disp_shading, "light", None),
            "color_type": getattr(disp_shading, "color_type", None),
            "type": getattr(disp_shading, "type", None),
        }

    saved_space: dict[str, Any] | None = None
    tmp_cam_obj: bpy.types.Object | None = None
    tmp_cam_data: bpy.types.Camera | None = None

    if bpy.context.view_layer:
        bpy.context.view_layer.update()
    focus_objs = _collect_focus_objects(args.get("focus_objects"))
    cam_loc_out: list[float] | None = None
    cam_target_out: list[float] | None = None

    try:
        # 1. Configure temporary framed camera (unless capturing user's live orbit directly)
        if view != "user":
            lo, hi = _combined_world_aabb(focus_objs)
            cam_loc, cam_rot, target_pt, clip_start, clip_end = _compute_camera_pose(
                view=view,
                lo=lo,
                hi=hi,
                lens_mm=lens_mm,
                sensor_width_mm=36.0,
                width=width,
                height=height,
                padding=padding,
                custom_loc=args.get("camera_loc"),
                custom_target=args.get("camera_target"),
            )
            tmp_cam_data = bpy.data.cameras.new(name="__mcp_capture_cam")
            tmp_cam_data.lens = lens_mm
            tmp_cam_data.sensor_width = 36.0
            tmp_cam_data.sensor_fit = "HORIZONTAL"
            tmp_cam_data.clip_start = clip_start
            tmp_cam_data.clip_end = clip_end

            tmp_cam_obj = bpy.data.objects.new(name="__mcp_capture_cam", object_data=tmp_cam_data)
            tmp_cam_obj.location = cam_loc
            tmp_cam_obj.rotation_euler = cam_rot
            scene.collection.objects.link(tmp_cam_obj)
            scene.camera = tmp_cam_obj

            cam_loc_out = [round(cam_loc.x, 4), round(cam_loc.y, 4), round(cam_loc.z, 4)]
            cam_target_out = [round(target_pt.x, 4), round(target_pt.y, 4), round(target_pt.z, 4)]
        else:
            assert view3d is not None
            space = view3d[1].spaces.active
            r3d = space.region_3d
            view_inv = r3d.view_matrix.inverted_safe()
            inv = view_inv.translation
            tgt = r3d.view_location
            cam_loc_out = [round(inv.x, 4), round(inv.y, 4), round(inv.z, 4)]
            cam_target_out = [round(tgt.x, 4), round(tgt.y, 4), round(tgt.z, 4)]
            if shading == "RENDERED":
                tmp_cam_data = bpy.data.cameras.new(name="__mcp_capture_cam")
                if getattr(r3d, "view_perspective", "PERSP") == "ORTHO":
                    tmp_cam_data.type = "ORTHO"
                    tmp_cam_data.ortho_scale = max(0.01, float(getattr(r3d, "view_distance", 6.0)) * 0.75)
                else:
                    tmp_cam_data.type = "PERSP"
                    tmp_cam_data.lens = float(getattr(space, "lens", lens_mm))
                tmp_cam_data.clip_start = float(getattr(space, "clip_start", 0.01))
                tmp_cam_data.clip_end = float(getattr(space, "clip_end", 1000.0))
                tmp_cam_obj = bpy.data.objects.new(name="__mcp_capture_cam", object_data=tmp_cam_data)
                tmp_cam_obj.matrix_world = view_inv
                scene.collection.objects.link(tmp_cam_obj)
                scene.camera = tmp_cam_obj

        # 2. Configure output resolution and codec
        render.resolution_x = width
        render.resolution_y = height
        render.resolution_percentage = 100
        render.use_file_extension = False
        if hasattr(render, "use_border"):
            render.use_border = False
        if hasattr(render, "use_sequencer"):
            render.use_sequencer = False
        if hasattr(img_cfg, "media_type"):
            img_cfg.media_type = "IMAGE"
        img_cfg.file_format = bl_fmt
        img_cfg.color_mode = "RGB"
        if fmt in ("webp", "jpeg"):
            img_cfg.quality = quality
        else:
            img_cfg.compression = quality

        with tempfile.TemporaryDirectory(prefix="blender_mcp_cap_") as tmpdir:
            out_path = Path(tmpdir) / f"capture{ext}"
            render.filepath = str(out_path)

            if shading == "RENDERED":
                backend = f"render:{render.engine}"
                with window_override():
                    bpy.ops.render.render("EXEC_DEFAULT", False, write_still=True)

            elif view3d is not None and not bpy.app.background:
                win, area, region = view3d
                space = area.spaces.active
                r3d = space.region_3d
                saved_space = {
                    "space": space,
                    "r3d": r3d,
                    "shading_type": space.shading.type,
                    "overlays": space.overlay.show_overlays,
                    "persp": r3d.view_perspective,
                    "local_cam": space.use_local_camera,
                }
                space.shading.type = shading
                space.overlay.show_overlays = show_overlays
                if view != "user":
                    space.use_local_camera = False
                    r3d.view_perspective = "CAMERA"

                backend = f"opengl:{shading.lower()}"
                with bpy.context.temp_override(window=win, area=area, region=region):
                    bpy.ops.render.opengl("EXEC_DEFAULT", False, write_still=True, view_context=True)

            else:
                # Headless fallback when no VIEW_3D area exists
                backend = "workbench_headless"
                render.engine = "BLENDER_WORKBENCH"
                if disp_shading is not None:
                    if shading == "WIREFRAME" and hasattr(disp_shading, "type"):
                        disp_shading.type = "WIREFRAME"
                    elif hasattr(disp_shading, "type"):
                        disp_shading.type = "SOLID"
                    disp_shading.light = "STUDIO"
                    disp_shading.color_type = "MATERIAL" if shading == "MATERIAL" else "SINGLE"
                with window_override():
                    bpy.ops.render.render("EXEC_DEFAULT", False, write_still=True)

            if not out_path.exists():
                raise HandlerError(
                    "ERR_INTERNAL",
                    "Capture operator completed without writing output image.",
                    hint="In headless Linux sessions, verify EGL/Mesa or switch shading='RENDERED' with CPU Cycles.",
                )
            raw_bytes = out_path.read_bytes()

        return {
            "mime_type": mime_type,
            "width": width,
            "height": height,
            "bytes": len(raw_bytes),
            "backend": backend,
            "view": view,
            "camera_loc": cam_loc_out,
            "camera_target": cam_target_out,
            "focused_objects": [o.name for o in focus_objs[:16]],
            "data_b64": base64.b64encode(raw_bytes).decode("ascii"),
        }
    finally:
        if saved_space is not None:
            sp = saved_space["space"]
            sp.shading.type = saved_space["shading_type"]
            sp.overlay.show_overlays = saved_space["overlays"]
            sp.use_local_camera = saved_space["local_cam"]
            saved_space["r3d"].view_perspective = saved_space["persp"]

        if saved_display_shading is not None and disp_shading is not None:
            if saved_display_shading["light"] is not None:
                disp_shading.light = saved_display_shading["light"]
            if saved_display_shading["color_type"] is not None:
                disp_shading.color_type = saved_display_shading["color_type"]
            if saved_display_shading["type"] is not None and hasattr(disp_shading, "type"):
                disp_shading.type = saved_display_shading["type"]

        scene.camera = saved_render["camera"]
        render.engine = saved_render["engine"]
        render.resolution_x = saved_render["res_x"]
        render.resolution_y = saved_render["res_y"]
        render.resolution_percentage = saved_render["res_pct"]
        render.filepath = saved_render["filepath"]
        render.use_file_extension = saved_render["use_ext"]
        if "use_border" in saved_render:
            render.use_border = saved_render["use_border"]
        if "use_sequencer" in saved_render:
            render.use_sequencer = saved_render["use_sequencer"]
        if "media_type" in saved_render:
            img_cfg.media_type = saved_render["media_type"]
        img_cfg.file_format = saved_render["fmt"]
        img_cfg.color_mode = saved_render["color_mode"]
        img_cfg.quality = saved_render["quality"]
        img_cfg.compression = saved_render["compression"]

        if tmp_cam_obj is not None and tmp_cam_obj.name in bpy.data.objects:
            bpy.data.objects.remove(tmp_cam_obj, do_unlink=True)
        if tmp_cam_data is not None and tmp_cam_data.name in bpy.data.cameras:
            bpy.data.cameras.remove(tmp_cam_data)