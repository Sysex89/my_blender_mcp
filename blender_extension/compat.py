from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from .errors import HandlerError

try:
    from bpy_extras import anim_utils as _anim_utils
except ImportError:
    _anim_utils = None


# ---------------------------------------------------------------------------
# Collections & Scene Linking
# ---------------------------------------------------------------------------

def ensure_collection(name: str | None, *, create_if_missing: bool = True) -> bpy.types.Collection:
    scene = bpy.context.scene
    if not name:
        vl = bpy.context.view_layer
        if vl and vl.active_layer_collection:
            return vl.active_layer_collection.collection
        return scene.collection

    if scene is not None and getattr(scene, "collection", None) is not None and name == scene.collection.name:
        return scene.collection

    col = bpy.data.collections.get(name)
    if col is None:
        if not create_if_missing:
            raise HandlerError("ERR_NOT_FOUND", f"Collection '{name}' does not exist.")
        col = bpy.data.collections.new(name)
        scene.collection.children.link(col)
    return col


def link_object(obj: bpy.types.Object, collection_name: str | None = None, *, move: bool = False) -> bpy.types.Collection:
    target_col = ensure_collection(collection_name, create_if_missing=True)
    if move:
        for col in list(obj.users_collection):
            if col != target_col:
                col.objects.unlink(obj)
    if obj.name not in target_col.objects:
        target_col.objects.link(obj)
    return target_col


def euler_deg_to_rad(rot_deg: tuple[float, float, float] | list[float]) -> Euler:
    return Euler((math.radians(rot_deg[0]), math.radians(rot_deg[1]), math.radians(rot_deg[2])), "XYZ")


def look_at_rotation(loc: Vector, target: Vector) -> Euler:
    """Computes Blender camera/light -Z forward, +Y up Euler rotation."""
    direction = target - loc
    if direction.length_squared <= 1e-12:
        raise HandlerError("ERR_VALIDATION", "look_at target coincides with object location.")
    return direction.to_track_quat("-Z", "Y").to_euler("XYZ")


def require_object(name: str, expected_type: str | None = None) -> bpy.types.Object:
    obj = bpy.data.objects.get(name)
    if obj is None:
        raise HandlerError("ERR_NOT_FOUND", f"Object '{name}' does not exist.")
    if expected_type is not None and obj.type != expected_type:
        raise HandlerError(
            "ERR_VALIDATION",
            f"Object '{name}' has type '{obj.type}', expected '{expected_type}'.",
        )
    return obj


def is_scale_applied(obj: bpy.types.Object) -> bool:
    sx, sy, sz = obj.scale
    return all(abs(s - 1.0) <= 1e-4 for s in (sx, sy, sz))


def check_applied_scale(obj: bpy.types.Object) -> None:
    if not is_scale_applied(obj):
        sx, sy, sz = obj.scale
        raise HandlerError(
            "ERR_UNAPPLIED_SCALE",
            f"Object '{obj.name}' has unapplied scale {[round(sx, 4), round(sy, 4), round(sz, 4)]}.",
            hint="Run object.manage(action='transform', apply_scale=True) first or pass require_applied_scale=False.",
        )


# ---------------------------------------------------------------------------
# Mesh Shading & Edge Attribute Layers (4.1+ / 5.x)
# ---------------------------------------------------------------------------

def set_shading(obj: bpy.types.Object, mode: str, angle_deg: float = 30.0) -> None:
    """Pure-data shading across 4.2–5.x without deprecated use_auto_smooth or bpy.ops."""
    if obj.type != "MESH" or obj.data is None:
        raise HandlerError("ERR_VALIDATION", f"Object '{obj.name}' is not a mesh.")
    mesh: bpy.types.Mesh = obj.data
    n_polys = len(mesh.polygons)
    if n_polys == 0:
        return

    if mode == "flat":
        mesh.polygons.foreach_set("use_smooth", [False] * n_polys)
        mesh.update()
        return

    if mode == "smooth":
        mesh.polygons.foreach_set("use_smooth", [True] * n_polys)
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            for e in bm.edges:
                e.smooth = True
            bm.to_mesh(mesh)
        finally:
            bm.free()
        mesh.update()
        return

    if mode == "smooth_angle":
        threshold = math.radians(angle_deg)
        mesh.polygons.foreach_set("use_smooth", [True] * n_polys)
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bm.normal_update()
            for e in bm.edges:
                if len(e.link_faces) == 2:
                    e.smooth = e.calc_face_angle(0.0) <= threshold
                else:
                    e.smooth = False
            bm.to_mesh(mesh)
        finally:
            bm.free()
        mesh.update()
        return

    raise HandlerError("ERR_VALIDATION", f"Unsupported shading mode '{mode}'.")


def get_or_create_edge_float_layer(bm: bmesh.types.BMesh, name: str):
    """Handles 4.0+/5.x generic float edge attributes ('bevel_weight_edge', 'crease_edge')."""
    layer = bm.edges.layers.float.get(name)
    if layer is None:
        layer = bm.edges.layers.float.new(name)
    return layer


# ---------------------------------------------------------------------------
# Bone Collections (4.0+ / 5.x)
# ---------------------------------------------------------------------------

def assign_bone_collection(arm_data: bpy.types.Armature, bone: Any, collection_name: str) -> None:
    col = arm_data.collections.get(collection_name)
    if col is None:
        col = arm_data.collections.new(collection_name)
    col.assign(bone)


# ---------------------------------------------------------------------------
# Slotted Actions & F-Curves (4.2 LTS vs 4.4+/5.x)
# ---------------------------------------------------------------------------

def ensure_action_and_slot(
    id_block: bpy.types.ID,
    *,
    action_name: str | None = None,
    slot_name: str | None = None,
) -> tuple[bpy.types.Action, Any]:
    """Attaches or creates an Action and (on 4.4+/5.x) binds an ActionSlot to id_block."""
    anim_data = id_block.animation_data or id_block.animation_data_create()

    if action_name:
        action = bpy.data.actions.get(action_name) or bpy.data.actions.new(name=action_name)
        anim_data.action = action
    elif anim_data.action is not None:
        action = anim_data.action
    else:
        action = bpy.data.actions.new(name=f"{id_block.name}Action")
        anim_data.action = action

    if not hasattr(action, "slots"):
        return action, None

    # Blender 4.4+/5.x slotted action path
    id_type = getattr(id_block, "id_type", "OBJECT")
    slot = None

    if slot_name:
        for candidate in action.slots:
            if getattr(candidate, "target_id_type", id_type) != id_type:
                continue
            if candidate.name_display == slot_name or candidate.identifier == slot_name:
                slot = candidate
                break
        if slot is None:
            slot = action.slots.new(id_type=id_type, name=slot_name)
        anim_data.action_slot = slot
        return action, slot

    slot = getattr(anim_data, "action_slot", None)
    if slot is not None and getattr(slot, "target_id_type", id_type) != id_type:
        slot = None
    if slot is None:
        id_prefix = id_type[:2]
        for candidate in action.slots:
            if getattr(candidate, "target_id_type", id_type) != id_type:
                continue
            if candidate.name_display == id_block.name or candidate.identifier == f"{id_prefix}{id_block.name}":
                slot = candidate
                break
        if slot is None:
            slot = action.slots.new(id_type=id_type, name=id_block.name)
        anim_data.action_slot = slot
    return action, slot


def get_fcurves_collection(action: bpy.types.Action, slot: Any, *, ensure: bool = True):
    """Returns an FCurves collection for both legacy (4.2–4.3) and slotted (4.4+/5.x) actions."""
    if not hasattr(action, "slots"):
        return action.fcurves

    if slot is None:
        return None

    if _anim_utils is not None:
        if ensure and hasattr(_anim_utils, "action_ensure_channelbag_for_slot"):
            cbag = _anim_utils.action_ensure_channelbag_for_slot(action, slot)
            return cbag.fcurves if cbag is not None else None
        if hasattr(_anim_utils, "action_get_channelbag_for_slot"):
            cbag = _anim_utils.action_get_channelbag_for_slot(action, slot)
            if cbag is not None:
                return cbag.fcurves
            if not ensure:
                return None

    # Manual layer/strip channelbag fallback
    layers = action.layers
    if not layers:
        if not ensure:
            return None
        layer = layers.new(name="Layer")
    else:
        layer = layers[0]

    strips = layer.strips
    if not strips:
        if not ensure:
            return None
        strip = strips.new(type="KEYFRAME")
    else:
        strip = strips[0]

    cbag = strip.channelbag(slot, ensure=ensure)
    return cbag.fcurves if cbag is not None else None


def get_or_create_fcurve(
    id_block: bpy.types.ID,
    data_path: str,
    index: int = 0,
    *,
    action_name: str | None = None,
    slot_name: str | None = None,
) -> bpy.types.FCurve:
    action, slot = ensure_action_and_slot(id_block, action_name=action_name, slot_name=slot_name)
    fcurves = get_fcurves_collection(action, slot, ensure=True)
    if fcurves is None:
        raise HandlerError("ERR_INTERNAL", f"Failed to obtain F-curves channelbag for '{id_block.name}'.")

    fc = fcurves.find(data_path, index=index)
    if fc is None:
        fc = fcurves.new(data_path=data_path, index=index)
    return fc


def find_fcurves(id_block: bpy.types.ID, data_path: str | None = None) -> tuple[Any, list[bpy.types.FCurve]]:
    anim_data = getattr(id_block, "animation_data", None)
    if anim_data is None or anim_data.action is None:
        return None, []
    action = anim_data.action
    slot = getattr(anim_data, "action_slot", None) if hasattr(action, "slots") else None
    fcurves = get_fcurves_collection(action, slot, ensure=False)
    if fcurves is None:
        return None, []
    matched = [fc for fc in fcurves if data_path is None or fc.data_path == data_path]
    return fcurves, matched


# ---------------------------------------------------------------------------
# Operator filtering & I/O operator resolution (Blender 4.2–5.x)
# ---------------------------------------------------------------------------

def call_operator_filtered(op_callable: Any, **kwargs: Any) -> set[str]:
    """Invokes a bpy.ops callable with EXEC_DEFAULT, undo=False, and RNA-validated kwargs."""
    rna_props = set(op_callable.get_rna_type().properties.keys())
    safe_kwargs = {k: v for k, v in kwargs.items() if k in rna_props}
    return op_callable("EXEC_DEFAULT", False, **safe_kwargs)


def resolve_io_operator(direction: str, fmt: str) -> Any:
    """Resolves Blender 4.2–5.x import/export operators for each supported format."""
    if direction == "export":
        if fmt in ("glb", "gltf"):
            return bpy.ops.export_scene.gltf
        if fmt == "fbx":
            return bpy.ops.export_scene.fbx
        if fmt == "obj":
            return bpy.ops.wm.obj_export
        if fmt == "stl":
            return bpy.ops.wm.stl_export
        if fmt == "usd":
            return bpy.ops.wm.usd_export
    elif direction == "import":
        if fmt in ("glb", "gltf"):
            return bpy.ops.import_scene.gltf
        if fmt == "fbx":
            # C++ wm.fbx_import ships in Blender 4.5+/5.x; fall back to import_scene.fbx on 4.2–4.4
            if hasattr(bpy.types, "WM_OT_fbx_import"):
                return bpy.ops.wm.fbx_import
            return bpy.ops.import_scene.fbx
        if fmt == "obj":
            return bpy.ops.wm.obj_import
        if fmt == "stl":
            return bpy.ops.wm.stl_import
        if fmt == "usd":
            return bpy.ops.wm.usd_import

    raise HandlerError("ERR_VALIDATION", f"Unsupported I/O combination: {direction} '{fmt}'.")


# ---------------------------------------------------------------------------
# Node tree, socket, and Geometry Nodes compatibility (Blender 4.2–5.x)
# ---------------------------------------------------------------------------

_NODE_TYPE_ALIASES: dict[str, str] = {
    # Shader
    "principled_bsdf": "ShaderNodeBsdfPrincipled",
    "material_output": "ShaderNodeOutputMaterial",
    "world_output": "ShaderNodeOutputWorld",
    "background": "ShaderNodeBackground",
    "mix": "ShaderNodeMix",
    "image_texture": "ShaderNodeTexImage",
    "noise_texture": "ShaderNodeTexNoise",
    "color_ramp": "ShaderNodeValToRGB",
    "bump": "ShaderNodeBump",
    "normal_map": "ShaderNodeNormalMap",
    "mapping": "ShaderNodeMapping",
    "tex_coord": "ShaderNodeTexCoord",
    # Geometry Nodes
    "group_input": "NodeGroupInput",
    "group_output": "NodeGroupOutput",
    "join_geometry": "GeometryNodeJoinGeometry",
    "set_position": "GeometryNodeSetPosition",
    "transform_geometry": "GeometryNodeTransform",
    "realize_instances": "GeometryNodeRealizeInstances",
    "instance_on_points": "GeometryNodeInstanceOnPoints",
    "distribute_points_on_faces": "GeometryNodeDistributePointsOnFaces",
    "mesh_boolean": "GeometryNodeMeshBoolean",
    "set_shade_smooth": "GeometryNodeSetShadeSmooth",
    "set_material": "GeometryNodeSetMaterial",
    # Compositor
    "render_layers": "CompositorNodeRLayers",
    "composite_output": "__COMPAT_COMPOSITOR_OUTPUT__",
}

# Logical socket aliases -> ordered candidate socket names/identifiers
_SOCKET_ALIASES: dict[str, tuple[str, ...]] = {
    "base_color": ("Base Color",),
    "metallic": ("Metallic",),
    "roughness": ("Roughness",),
    "ior": ("IOR",),
    "alpha": ("Alpha",),
    "normal": ("Normal",),
    "specular": ("Specular IOR Level", "Specular"),
    "coat": ("Coat Weight", "Clearcoat"),
    "coat_roughness": ("Coat Roughness", "Clearcoat Roughness"),
    "emission_color": ("Emission Color", "Emission"),
    "emission_strength": ("Emission Strength",),
    "subsurface": ("Subsurface Weight", "Subsurface"),
    "transmission": ("Transmission Weight", "Transmission"),
    "fac": ("Factor", "Fac"),
    "factor": ("Factor", "Fac"),
}


def resolve_node_type(node_type: str, domain: str) -> str:
    resolved = _NODE_TYPE_ALIASES.get(node_type.lower(), node_type)
    if resolved == "__COMPAT_COMPOSITOR_OUTPUT__":
        return "NodeGroupOutput" if bpy.app.version >= (5, 0, 0) else "CompositorNodeComposite"
    # Auto-translate legacy CompositorNodeComposite on Blender 5.x
    if domain == "compositor" and resolved == "CompositorNodeComposite" and bpy.app.version >= (5, 0, 0):
        return "NodeGroupOutput"
    return resolved


def get_or_create_node_tree(
    domain: str,
    target_name: str,
    *,
    create_if_missing: bool = True,
) -> tuple[bpy.types.ID, bpy.types.NodeTree]:
    """Returns (owner_id, node_tree) across Blender 4.2–5.x for all four domains."""
    if domain == "shader":
        mat = bpy.data.materials.get(target_name)
        if mat is None:
            if not create_if_missing:
                raise HandlerError("ERR_NOT_FOUND", f"Material '{target_name}' does not exist.")
            mat = bpy.data.materials.new(name=target_name)
        if bpy.app.version < (5, 0, 0) and (mat.node_tree is None or not getattr(mat, "use_nodes", True)):
            mat.use_nodes = True
        if mat.node_tree is None:
            raise HandlerError("ERR_INTERNAL", f"Material '{target_name}' has no shader node_tree.")
        return mat, mat.node_tree

    if domain == "world":
        world = bpy.data.worlds.get(target_name)
        if world is None:
            if not create_if_missing:
                raise HandlerError("ERR_NOT_FOUND", f"World '{target_name}' does not exist.")
            world = bpy.data.worlds.new(name=target_name)
        if bpy.app.version < (5, 0, 0) and (world.node_tree is None or not getattr(world, "use_nodes", True)):
            world.use_nodes = True
        if world.node_tree is None:
            raise HandlerError("ERR_INTERNAL", f"World '{target_name}' has no node_tree.")
        return world, world.node_tree

    if domain == "geometry":
        ng = bpy.data.node_groups.get(target_name)
        if ng is None:
            if not create_if_missing:
                raise HandlerError("ERR_NOT_FOUND", f"Geometry node group '{target_name}' does not exist.")
            ng = bpy.data.node_groups.new(name=target_name, type="GeometryNodeTree")
            if hasattr(ng, "is_modifier"):
                ng.is_modifier = True
        elif ng.bl_idname != "GeometryNodeTree":
            raise HandlerError(
                "ERR_VALIDATION",
                f"Node group '{target_name}' is '{ng.bl_idname}', expected 'GeometryNodeTree'.",
            )
        return ng, ng

    if domain == "compositor":
        if target_name:
            scene = bpy.data.scenes.get(target_name)
            if scene is None:
                raise HandlerError("ERR_NOT_FOUND", f"Scene '{target_name}' does not exist.")
        else:
            scene = bpy.context.scene
            if scene is None:
                raise HandlerError("ERR_NOT_FOUND", "No active scene.")
        if hasattr(scene, "compositing_node_group"):
            # Blender 5.0+ CompositorNodeTree datablock
            ng = scene.compositing_node_group
            if ng is None:
                if not create_if_missing:
                    raise HandlerError("ERR_NOT_FOUND", f"Scene '{scene.name}' has no compositing_node_group.")
                ng = bpy.data.node_groups.new(name=f"{scene.name}_Compositor", type="CompositorNodeTree")
                scene.compositing_node_group = ng
            return scene, ng

        # Blender 4.2–4.5 embedded scene.node_tree
        if not scene.use_nodes:
            if not create_if_missing:
                raise HandlerError("ERR_NOT_FOUND", f"Scene '{scene.name}' compositor nodes are disabled.")
            scene.use_nodes = True
        return scene, scene.node_tree

    raise HandlerError("ERR_VALIDATION", f"Unsupported node domain '{domain}'.")


def ensure_compositor_output_socket(tree: bpy.types.NodeTree) -> None:
    """Blender 5.0+ compositor trees require an explicit Color OUTPUT socket on tree.interface."""
    if bpy.app.version < (5, 0, 0) or not hasattr(tree, "interface"):
        return
    for item in tree.interface.items_tree:
        if getattr(item, "item_type", None) == "SOCKET" and item.in_out == "OUTPUT":
            return
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")


def find_node_socket(sockets: Any, key: str | int) -> bpy.types.NodeSocket:
    """Resolves a socket by index, canonical alias, name, or identifier—preferring enabled sockets."""
    if isinstance(key, int):
        if key < 0 or key >= len(sockets):
            raise HandlerError("ERR_NOT_FOUND", f"Socket index {key} out of range (0..{len(sockets) - 1}).")
        return sockets[key]

    candidates = _SOCKET_ALIASES.get(key.lower(), (key,))
    lower_set = {c.lower() for c in candidates}

    # Pass 1: enabled sockets matching exact name or identifier
    for sock in sockets:
        if not getattr(sock, "enabled", True):
            continue
        if sock.name in candidates or sock.identifier in candidates:
            return sock

    # Pass 2: enabled sockets case-insensitive
    for sock in sockets:
        if not getattr(sock, "enabled", True):
            continue
        if sock.name.lower() in lower_set or sock.identifier.lower() in lower_set:
            return sock

    # Pass 3: disabled fallback (rare explicit access)
    for sock in sockets:
        if sock.name.lower() in lower_set or sock.identifier.lower() in lower_set:
            return sock

    available = [f"{s.name} ({s.identifier})" for s in sockets if getattr(s, "enabled", True)]
    raise HandlerError(
        "ERR_NOT_FOUND",
        f"Socket '{key}' not found. Enabled sockets: {available}",
    )


def resolve_geonodes_socket_identifier(
    node_group: bpy.types.NodeTree,
    logical_key: str,
) -> tuple[str, str]:
    """Maps user-facing socket name or identifier to (identifier, socket_type)."""
    if not hasattr(node_group, "interface"):
        raise HandlerError("ERR_INTERNAL", "Node group does not expose tree.interface.")
    for item in node_group.interface.items_tree:
        if getattr(item, "item_type", None) != "SOCKET" or item.in_out != "INPUT":
            continue
        if item.name == logical_key or item.identifier == logical_key or item.name.lower() == logical_key.lower():
            return item.identifier, item.socket_type
    raise HandlerError(
        "ERR_NOT_FOUND",
        f"Geometry Nodes input '{logical_key}' not found on group '{node_group.name}'.",
    )


def coerce_socket_value(socket_type: str, value: Any) -> Any:
    if socket_type == "NodeSocketObject" and isinstance(value, str):
        return require_object(value)
    if socket_type == "NodeSocketMaterial" and isinstance(value, str):
        mat = bpy.data.materials.get(value)
        if mat is None:
            raise HandlerError("ERR_NOT_FOUND", f"Material '{value}' does not exist.")
        return mat
    if socket_type == "NodeSocketCollection" and isinstance(value, str):
        col = bpy.data.collections.get(value)
        if col is None:
            raise HandlerError("ERR_NOT_FOUND", f"Collection '{value}' does not exist.")
        return col
    if socket_type == "NodeSocketFloat":
        if isinstance(value, bool):
            raise HandlerError("ERR_VALIDATION", f"Expected float for '{socket_type}', got bool.")
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise HandlerError("ERR_VALIDATION", f"Invalid float value '{value}' for '{socket_type}': {exc}") from exc
    if socket_type == "NodeSocketInt":
        if isinstance(value, bool):
            raise HandlerError("ERR_VALIDATION", f"Expected int for '{socket_type}', got bool.")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise HandlerError("ERR_VALIDATION", f"Invalid int value '{value}' for '{socket_type}': {exc}") from exc
    if socket_type == "NodeSocketBool":
        return bool(value)
    if socket_type == "NodeSocketColor":
        if isinstance(value, (list, tuple)):
            if len(value) == 3:
                return (float(value[0]), float(value[1]), float(value[2]), 1.0)
            if len(value) == 4:
                return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))
            raise HandlerError("ERR_VALIDATION", f"Color value must have 3 or 4 components, got {len(value)}.")
    if isinstance(value, list):
        return tuple(value)
    return value


def set_geonodes_modifier_input(
    mod: bpy.types.NodesModifier,
    logical_key: str,
    value: Any,
) -> str:
    """Sets a Geometry Nodes modifier input on Blender 4.2–5.1 (IDProp) and 5.2+ (RNA properties)."""
    if mod.node_group is None:
        raise HandlerError("ERR_VALIDATION", f"Modifier '{mod.name}' has no node_group assigned.")

    ident, socket_type = resolve_geonodes_socket_identifier(mod.node_group, logical_key)
    coerced = coerce_socket_value(socket_type, value)

    # Blender 5.2+ RNA properties path
    props_container = getattr(mod, "properties", None)
    inputs_container = getattr(props_container, "inputs", None) if props_container is not None else None
    if inputs_container is not None:
        prop_slot = getattr(inputs_container, ident, None)
        if prop_slot is None:
            raise HandlerError(
                "ERR_NOT_FOUND",
                f"RNA modifier input '{ident}' not exposed on modifier '{mod.name}'.",
            )
        prop_slot.value = coerced
        return ident

    # Blender 4.2–5.1 IDProperty dict path
    mod[ident] = coerced
    owner = getattr(mod, "id_data", None)
    if owner is not None and hasattr(owner, "update_tag"):
        owner.update_tag()
    return ident


def read_geonodes_modifier_inputs(mod: bpy.types.NodesModifier) -> dict[str, Any]:
    if mod.node_group is None or not hasattr(mod.node_group, "interface"):
        return {}
    out: dict[str, Any] = {}
    props_container = getattr(mod, "properties", None)
    inputs_container = getattr(props_container, "inputs", None) if props_container is not None else None

    for item in mod.node_group.interface.items_tree:
        if getattr(item, "item_type", None) != "SOCKET" or item.in_out != "INPUT":
            continue
        if item.socket_type == "NodeSocketGeometry":
            continue
        ident = item.identifier
        val = None
        if inputs_container is not None and hasattr(inputs_container, ident):
            val = getattr(inputs_container, ident).value
        elif ident in mod.keys():
            val = mod[ident]
        out[item.name] = _serialize_rna_value(val)
    return out


def _serialize_rna_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, bpy.types.ID):
        return val.name
    if hasattr(val, "__len__") and not isinstance(val, (bytes, bytearray)):
        try:
            return [_serialize_rna_value(x) for x in val]
        except TypeError:
            return str(val)
    return str(val)