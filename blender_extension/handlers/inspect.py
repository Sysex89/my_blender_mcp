from __future__ import annotations

from typing import Any

import bpy
from mathutils import Quaternion, Vector

from .. import compat
from ..errors import HandlerError
from ..transaction import handle_history_undo
from .io_transfer import _load_workspace_roots, _resolve_sandboxed_path

_DOMAIN_NODE_PREFIXES: dict[str, tuple[str, ...]] = {
    "shader": ("ShaderNode", "NodeGroup", "NodeReroute"),
    "world": ("ShaderNode", "NodeGroup", "NodeReroute"),
    "geometry": ("GeometryNode", "FunctionNode", "ShaderNodeTex", "ShaderNodeVal", "ShaderNodeVector", "ShaderNodeMath", "ShaderNodeMix", "ShaderNodeMapRange", "ShaderNodeClamp", "NodeGroup", "NodeReroute"),
    "compositor": ("CompositorNode", "ShaderNodeVal", "ShaderNodeMath", "ShaderNodeMix", "ShaderNodeMapRange", "NodeGroup", "NodeReroute"),
}

_DOMAIN_SCRATCH_TREE_TYPE: dict[str, str] = {
    "shader": "ShaderNodeTree",
    "world": "ShaderNodeTree",
    "geometry": "GeometryNodeTree",
    "compositor": "CompositorNodeTree",
}

_SKIP_NODE_PROPS = frozenset(
    {
        "rna_type", "name", "label", "location", "location_absolute", "width", "height",
        "dimensions", "select", "show_options", "show_preview", "hide", "mute",
        "show_texture", "color", "use_custom_color", "parent", "warning_propagation",
        "bl_idname", "bl_label", "bl_description", "bl_icon", "bl_static_type",
        "bl_width_default", "bl_width_min", "bl_width_max", "bl_height_default",
        "bl_height_min", "bl_height_max", "type", "inputs", "outputs", "internal_links",
    }
)


def _q3(v: Any) -> list[float]:
    return [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]


def _inspect_scene_tree(args: dict[str, Any]) -> dict[str, Any]:
    type_filter = set(args["object_types"]) if args.get("object_types") else None
    col_filter = args.get("collection")
    include_eval = bool(args.get("include_evaluated_stats", False))
    limit = int(args.get("limit", 50))
    offset = int(args.get("offset", 0))

    if col_filter:
        col = bpy.data.collections.get(col_filter)
        if col is None:
            raise HandlerError("ERR_NOT_FOUND", f"Collection '{col_filter}' does not exist.")
        pool = list(col.all_objects)
    else:
        pool = list(bpy.context.scene.objects)

    if type_filter is not None:
        pool = [o for o in pool if o.type in type_filter]

    depsgraph = bpy.context.evaluated_depsgraph_get() if include_eval else None
    total = len(pool)
    page = pool[offset : offset + limit]

    items = []
    for obj in page:
        try:
            visible = obj.visible_get()
        except RuntimeError:
            visible = not obj.hide_viewport
        entry: dict[str, Any] = {
            "name": obj.name,
            "type": obj.type,
            "loc": _q3(obj.matrix_world.translation),
            "dims": _q3(obj.dimensions),
            "parent": obj.parent.name if obj.parent else None,
            "collections": [c.name for c in obj.users_collection],
            "modifiers": [m.type for m in obj.modifiers],
            "visible": visible,
        }
        if include_eval and obj.type == "MESH" and depsgraph is not None:
            ev = obj.evaluated_get(depsgraph)
            tmp = ev.to_mesh()
            try:
                if tmp is not None:
                    entry["eval_verts"] = len(tmp.vertices)
                    entry["eval_faces"] = len(tmp.polygons)
            finally:
                ev.to_mesh_clear()
        items.append(entry)

    return {"scope": "scene_tree", "total": total, "offset": offset, "objects": items}


def _inspect_object_detail(args: dict[str, Any]) -> dict[str, Any]:
    target = args.get("target")
    if not target:
        raise HandlerError("ERR_VALIDATION", "target is required for scope='object_detail'.")
    obj = compat.require_object(target)

    mods = []
    for m in obj.modifiers:
        m_info: dict[str, Any] = {"name": m.name, "type": m.type, "show_viewport": m.show_viewport}
        if m.type == "NODES" and m.node_group:
            m_info["node_group"] = m.node_group.name
            m_info["inputs"] = compat.read_geonodes_modifier_inputs(m)
        mods.append(m_info)

    rot_mode = getattr(obj, "rotation_mode", "XYZ")
    if rot_mode == "QUATERNION":
        eul = obj.rotation_quaternion.to_euler("XYZ")
    elif rot_mode == "AXIS_ANGLE":
        aa = obj.rotation_axis_angle
        axis = Vector((aa[1], aa[2], aa[3]))
        if axis.length_squared > 1e-12:
            eul = Quaternion(axis.normalized(), aa[0]).to_euler("XYZ")
        else:
            eul = (0.0, 0.0, 0.0)
    else:
        eul = obj.rotation_euler

    detail: dict[str, Any] = {
        "scope": "object_detail",
        "name": obj.name,
        "type": obj.type,
        "loc": _q3(obj.location),
        "rot_euler_deg": [round(float(a) * 57.2957795, 3) for a in eul],
        "scale": _q3(obj.scale),
        "dims": _q3(obj.dimensions),
        "parent": obj.parent.name if obj.parent else None,
        "children": [c.name for c in obj.children],
        "collections": [c.name for c in obj.users_collection],
        "modifiers": mods,
        "materials": [m.name if m else None for m in getattr(obj.data, "materials", [])],
    }

    if obj.type == "MESH" and obj.data is not None:
        mesh: bpy.types.Mesh = obj.data
        detail["mesh"] = {
            "verts": len(mesh.vertices),
            "edges": len(mesh.edges),
            "faces": len(mesh.polygons),
            "uv_layers": [u.name for u in mesh.uv_layers],
            "shape_keys": [k.name for k in mesh.shape_keys.key_blocks] if mesh.shape_keys else [],
        }
    elif obj.type == "CAMERA" and obj.data is not None:
        cam: bpy.types.Camera = obj.data
        detail["camera"] = {
            "type": cam.type,
            "lens_mm": round(cam.lens, 3),
            "ortho_scale": round(cam.ortho_scale, 3),
            "clip": [cam.clip_start, cam.clip_end],
            "dof_enabled": cam.dof.use_dof,
            "dof_distance": round(cam.dof.focus_distance, 4),
            "is_active_camera": bpy.context.scene.camera == obj,
        }
    elif obj.type == "LIGHT" and obj.data is not None:
        lt: bpy.types.Light = obj.data
        detail["light"] = {
            "light_type": lt.type,
            "energy": round(lt.energy, 3),
            "color": _q3(lt.color),
        }

    return detail


def _inspect_node_graph(args: dict[str, Any]) -> dict[str, Any]:
    target = args.get("target")
    domain = args.get("node_domain")
    if not target or not domain:
        raise HandlerError("ERR_VALIDATION", "target and node_domain are required for scope='node_graph'.")

    owner, tree = compat.get_or_create_node_tree(domain, target, create_if_missing=False)
    nodes_out = []
    for n in tree.nodes:
        inputs: dict[str, Any] = {}
        for s in n.inputs:
            if not getattr(s, "enabled", True) or s.is_linked:
                continue
            if hasattr(s, "default_value"):
                key = s.name if s.name not in inputs else f"{s.name} ({s.identifier})"
                inputs[key] = compat._serialize_rna_value(s.default_value)
        nodes_out.append(
            {
                "id": n.name,
                "node_type": n.bl_idname,
                "label": n.label or None,
                "location": [round(n.location.x, 1), round(n.location.y, 1)],
                "inputs": inputs,
            }
        )

    links_out = [
        {
            "from_node": lk.from_node.name,
            "from_socket": lk.from_socket.name,
            "to_node": lk.to_node.name,
            "to_socket": lk.to_socket.name,
        }
        for lk in tree.links
    ]

    interface_out = []
    if hasattr(tree, "interface"):
        for it in tree.interface.items_tree:
            if getattr(it, "item_type", None) == "SOCKET":
                interface_out.append(
                    {
                        "name": it.name,
                        "identifier": it.identifier,
                        "in_out": it.in_out,
                        "socket_type": it.socket_type,
                    }
                )

    return {
        "scope": "node_graph",
        "domain": domain,
        "owner": owner.name,
        "tree": tree.name,
        "interface": interface_out,
        "nodes": nodes_out,
        "links": links_out,
    }


def _inspect_node_catalog(args: dict[str, Any]) -> dict[str, Any]:
    """Introspects live node bl_idnames, enum props, and sockets from the running Blender build."""
    domain = args.get("node_domain") or "geometry"
    query = (args.get("target") or "").strip().lower()
    limit = int(args.get("limit", 30))
    offset = int(args.get("offset", 0))

    prefixes = _DOMAIN_NODE_PREFIXES.get(domain)
    tree_type = _DOMAIN_SCRATCH_TREE_TYPE.get(domain)
    if prefixes is None or tree_type is None:
        raise HandlerError("ERR_VALIDATION", f"Unsupported node_domain '{domain}' for node_catalog.")

    # Collect matching registered bpy.types.Node classes
    candidates: list[tuple[str, str]] = []
    for attr_name in dir(bpy.types):
        if not attr_name.startswith(prefixes):
            continue
        cls = getattr(bpy.types, attr_name, None)
        if not isinstance(cls, type) or not issubclass(cls, bpy.types.Node):
            continue
        bl_id = getattr(cls, "bl_idname", attr_name)
        label = getattr(cls, "bl_label", "") or bl_id
        if query and (query not in bl_id.lower() and query not in label.lower()):
            continue
        candidates.append((bl_id, label))

    candidates.sort(key=lambda item: item[0])
    total = len(candidates)
    page = candidates[offset : offset + limit]

    # Instantiate matched nodes briefly in a scratch tree to extract live sockets & enum properties
    scratch = bpy.data.node_groups.new(name="__mcp_catalog_scratch", type=tree_type)
    entries: list[dict[str, Any]] = []
    try:
        for bl_id, label in page:
            try:
                node = scratch.nodes.new(type=bl_id)
            except RuntimeError:
                continue

            enum_props: dict[str, list[str]] = {}
            for prop in node.bl_rna.properties:
                if prop.identifier in _SKIP_NODE_PROPS or prop.is_readonly:
                    continue
                if prop.type == "ENUM":
                    enum_props[prop.identifier] = [it.identifier for it in prop.enum_items][:16]

            inputs = [
                {"name": s.name, "id": s.identifier, "type": s.bl_idname}
                for s in node.inputs
                if getattr(s, "enabled", True)
            ]
            outputs = [
                {"name": s.name, "id": s.identifier, "type": s.bl_idname}
                for s in node.outputs
                if getattr(s, "enabled", True)
            ]
            entries.append(
                {
                    "bl_idname": bl_id,
                    "label": node.bl_label or label,
                    "enum_props": enum_props,
                    "inputs": inputs,
                    "outputs": outputs,
                }
            )
            scratch.nodes.remove(node)
    finally:
        bpy.data.node_groups.remove(scratch)

    return {
        "scope": "node_catalog",
        "domain": domain,
        "query": query or None,
        "blender_version": list(bpy.app.version),
        "total": total,
        "offset": offset,
        "nodes": entries,
    }


def _inspect_armature_detail(args: dict[str, Any]) -> dict[str, Any]:
    target = args.get("target")
    if not target:
        raise HandlerError("ERR_VALIDATION", "target is required for scope='armature_detail'.")
    obj = compat.require_object(target, expected_type="ARMATURE")
    arm: bpy.types.Armature = obj.data

    bones = []
    for b in arm.bones:
        pb = obj.pose.bones.get(b.name)
        bones.append(
            {
                "name": b.name,
                "parent": b.parent.name if b.parent else None,
                "connected": b.use_connect,
                "deform": b.use_deform,
                "head": _q3(b.head_local),
                "tail": _q3(b.tail_local),
                "collections": [c.name for c in b.collections],
                "constraints": [
                    {"name": c.name, "type": c.type, "influence": round(c.influence, 3)}
                    for c in (pb.constraints if pb else [])
                ],
            }
        )

    return {
        "scope": "armature_detail",
        "name": obj.name,
        "bone_count": len(bones),
        "collections": [c.name for c in arm.collections],
        "bones": bones,
    }


def _inspect_animation_detail(args: dict[str, Any]) -> dict[str, Any]:
    scene = bpy.context.scene
    target = args.get("target")
    out: dict[str, Any] = {
        "scope": "animation_detail",
        "frame_start": scene.frame_start,
        "frame_end": scene.frame_end,
        "frame_current": scene.frame_current,
        "fps": round(scene.render.fps / scene.render.fps_base, 4),
    }

    if not target:
        out["actions"] = [
            {
                "name": a.name,
                "frame_range": [round(a.frame_range[0], 2), round(a.frame_range[1], 2)],
                "slots": [s.name_display for s in a.slots] if hasattr(a, "slots") else [],
            }
            for a in bpy.data.actions
        ]
        return out

    obj = compat.require_object(target)
    tracks = []
    scan_blocks: list[tuple[str, Any]] = [("object", obj), ("data", obj.data)]
    if obj.data is not None:
        sk = getattr(obj.data, "shape_keys", None)
        if sk is not None:
            scan_blocks.append(("shape_keys", sk))
        for mat in getattr(obj.data, "materials", []):
            if mat is not None:
                scan_blocks.append((f"material:{mat.name}", mat))
                nt = getattr(mat, "node_tree", None)
                if nt is not None:
                    scan_blocks.append((f"material_nodes:{mat.name}", nt))

    for label, id_block in scan_blocks:
        if id_block is None:
            continue
        _, fcs = compat.find_fcurves(id_block)
        for fc in fcs:
            frames = [round(kp.co.x, 2) for kp in fc.keyframe_points]
            tracks.append(
                {
                    "datablock": label,
                    "data_path": fc.data_path,
                    "index": fc.array_index,
                    "keyframe_count": len(frames),
                    "frame_min": min(frames) if frames else None,
                    "frame_max": max(frames) if frames else None,
                }
            )
    out["target"] = obj.name
    out["tracks"] = tracks
    return out


def _inspect_blend_audit(args: dict[str, Any]) -> dict[str, Any]:
    target = args.get("target")
    if not target:
        raise HandlerError("ERR_VALIDATION", "target (sandboxed .blend path) is required for scope='blend_audit'.")
    roots = _load_workspace_roots(args)
    resolved = _resolve_sandboxed_path(target, "blend", "import", roots)

    try:
        with bpy.data.libraries.load(str(resolved), link=False) as (data_from, _):
            summary = {
                "scenes": list(data_from.scenes),
                "collections": list(data_from.collections),
                "objects": list(data_from.objects),
                "meshes": list(data_from.meshes),
                "materials": list(data_from.materials),
                "node_groups": list(data_from.node_groups),
                "armatures": list(data_from.armatures),
                "actions": list(data_from.actions),
                "images": list(data_from.images),
            }
    except (OSError, RuntimeError) as exc:
        raise HandlerError("ERR_VALIDATION", f"Failed to audit .blend file '{resolved.name}': {exc}") from exc

    return {
        "scope": "blend_audit",
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "counts": {k: len(v) for k, v in summary.items()},
        "datablocks": summary,
    }


def handle_scene_inspect(args: dict[str, Any]) -> dict[str, Any]:
    scope: str = args.get("scope", "scene_tree")

    if scope == "scene_tree":
        return _inspect_scene_tree(args)
    if scope == "object_detail":
        return _inspect_object_detail(args)
    if scope == "materials":
        limit = int(args.get("limit", 50))
        offset = int(args.get("offset", 0))
        mats = list(bpy.data.materials)
        return {
            "scope": "materials",
            "total": len(mats),
            "materials": [
                {
                    "name": m.name,
                    "users": m.users,
                    "has_nodes": m.node_tree is not None,
                    "node_count": len(m.node_tree.nodes) if m.node_tree else 0,
                }
                for m in mats[offset : offset + limit]
            ],
        }
    if scope == "node_graph":
        return _inspect_node_graph(args)
    if scope == "node_catalog":
        return _inspect_node_catalog(args)
    if scope == "collections":
        return {
            "scope": "collections",
            "collections": [
                {
                    "name": c.name,
                    "objects": len(c.objects),
                    "children": [ch.name for ch in c.children],
                }
                for c in bpy.data.collections
            ],
        }
    if scope == "render_settings":
        sc = bpy.context.scene
        r = sc.render
        if r.engine == "CYCLES":
            samples = getattr(getattr(sc, "cycles", None), "samples", None)
        elif r.engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
            samples = getattr(getattr(sc, "eevee", None), "taa_render_samples", None)
        else:
            samples = None
        return {
            "scope": "render_settings",
            "engine": r.engine,
            "resolution": [r.resolution_x, r.resolution_y],
            "percentage": r.resolution_percentage,
            "active_camera": sc.camera.name if sc.camera else None,
            "samples": samples,
        }
    if scope == "undo_stack":
        return {"scope": "undo_stack", **handle_history_undo({"action": "inspect_stack"})}
    if scope == "armature_detail":
        return _inspect_armature_detail(args)
    if scope == "animation_detail":
        return _inspect_animation_detail(args)
    if scope == "blend_audit":
        return _inspect_blend_audit(args)

    raise HandlerError("ERR_VALIDATION", f"Unknown scene.inspect scope '{scope}'.")