from __future__ import annotations

from typing import Any

import bpy

from .. import compat
from ..errors import HandlerError


def _sync_interface_sockets(
    tree: bpy.types.NodeTree,
    sockets_spec: list[dict[str, Any]],
    *,
    replace: bool,
) -> int:
    if not hasattr(tree, "interface"):
        return 0

    if replace and sockets_spec:
        tree.interface.clear()

    existing: dict[tuple[str, str], Any] = {}
    for item in tree.interface.items_tree:
        if getattr(item, "item_type", None) == "SOCKET":
            existing[(item.in_out, item.name)] = item

    written = 0
    for spec in sockets_spec:
        key = (spec["in_out"], spec["name"])
        sock = existing.get(key)
        if sock is None:
            sock = tree.interface.new_socket(
                name=spec["name"],
                in_out=spec["in_out"],
                socket_type=spec["socket_type"],
            )
            existing[key] = sock

        if spec.get("default_value") is not None and hasattr(sock, "default_value"):
            coerced = compat.coerce_socket_value(spec["socket_type"], spec["default_value"])
            sock.default_value = coerced
        if spec.get("min_value") is not None and hasattr(sock, "min_value"):
            sock.min_value = spec["min_value"]
        if spec.get("max_value") is not None and hasattr(sock, "max_value"):
            sock.max_value = spec["max_value"]
        written += 1

    return written


def _promote_rgba(raw: Any) -> tuple[float, float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) not in (3, 4):
        raise HandlerError("ERR_VALIDATION", f"ColorRamp stop color must have 3 or 4 components, got {raw!r}.")
    if len(raw) == 3:
        return (float(raw[0]), float(raw[1]), float(raw[2]), 1.0)
    return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))


def _apply_node_prop(node: bpy.types.Node, prop_name: str, value: Any) -> None:
    # Handle nested ColorRamp stops declaratively: props={"color_ramp_elements": [[pos, [r,g,b,a]], ...]}
    if prop_name == "color_ramp_elements" and hasattr(node, "color_ramp"):
        cr = node.color_ramp
        elems = cr.elements
        if not isinstance(value, list) or len(value) < 2:
            raise HandlerError("ERR_VALIDATION", "color_ramp_elements requires at least 2 [pos, rgba] entries.")
        parsed: list[tuple[float, tuple[float, float, float, float]]] = []
        for entry in value:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise HandlerError("ERR_VALIDATION", f"Invalid color_ramp_elements stop {entry!r}; expected [pos, rgba].")
            parsed.append((float(entry[0]), _promote_rgba(entry[1])))
        parsed.sort(key=lambda item: item[0])

        while len(elems) > 2:
            elems.remove(elems[-1])
        # Park existing stops at ends before setting sorted endpoints so Blender's auto-sort cannot swap them mid-update
        elems[1].position = 1.0
        elems[0].position = 0.0
        elems[0].position = parsed[0][0]
        elems[0].color = parsed[0][1]
        elems[-1].position = parsed[-1][0]
        elems[-1].color = parsed[-1][1]
        for pos, rgba in parsed[1:-1]:
            el = elems.new(pos)
            el.color = rgba
        return

    if prop_name == "image" and isinstance(value, str) and hasattr(node, "image"):
        img = bpy.data.images.get(value)
        if img is None:
            raise HandlerError("ERR_NOT_FOUND", f"Image datablock '{value}' not found.")
        node.image = img
        return

    if hasattr(node, prop_name):
        try:
            setattr(node, prop_name, tuple(value) if isinstance(value, list) else value)
        except (TypeError, ValueError) as exc:
            raise HandlerError("ERR_VALIDATION", f"Invalid value for property '{prop_name}' on '{node.bl_idname}': {exc}") from exc
        return

    # Blender 5.x promoted many former node properties into menu input sockets (e.g., Mode, Type)
    for sock in node.inputs:
        if not getattr(sock, "enabled", True) or not hasattr(sock, "default_value"):
            continue
        if sock.name.lower() == prop_name.lower() or sock.identifier.lower() == prop_name.lower():
            coerced = compat.coerce_socket_value(getattr(sock, "bl_idname", ""), value)
            try:
                sock.default_value = coerced
            except (TypeError, ValueError) as exc:
                raise HandlerError(
                    "ERR_VALIDATION",
                    f"Invalid value for socket property '{prop_name}' on '{node.bl_idname}': {exc}",
                ) from exc
            return

    raise HandlerError(
        "ERR_VALIDATION",
        f"Property '{prop_name}' does not exist on node '{node.bl_idname}'.",
    )


def _set_socket_default(node: bpy.types.Node, sock_key: str | int, value: Any) -> None:
    sock = compat.find_node_socket(node.inputs, sock_key)
    if not hasattr(sock, "default_value"):
        raise HandlerError(
            "ERR_VALIDATION",
            f"Socket '{sock.name}' on '{node.bl_idname}' ({sock.bl_idname}) has no default_value.",
        )

    coerced = compat.coerce_socket_value(sock.bl_idname, value)
    # Auto-promote RGB (3-tuple) to RGBA (4-tuple) on Color sockets
    if sock.bl_idname == "NodeSocketColor" and isinstance(coerced, tuple) and len(coerced) == 3:
        coerced = (coerced[0], coerced[1], coerced[2], 1.0)

    sock.default_value = coerced


def handle_nodegraph_build(args: dict[str, Any]) -> dict[str, Any]:
    domain: str = args["domain"]
    target_name: str = args["target_name"]
    mode: str = args.get("mode", "replace")
    create_if_missing: bool = bool(args.get("create_if_missing", True))

    owner, tree = compat.get_or_create_node_tree(
        domain=domain,
        target_name=target_name,
        create_if_missing=create_if_missing,
    )

    replace = mode == "replace"
    if replace:
        tree.nodes.clear()

    interface_count = _sync_interface_sockets(
        tree,
        args.get("interface_sockets", []),
        replace=replace,
    )

    if domain == "compositor":
        compat.ensure_compositor_output_socket(tree)
    elif domain == "geometry" and not args.get("interface_sockets") and replace:
        # Ensure minimal Geometry IN/OUT when caller omits interface_sockets on a fresh modifier group
        if hasattr(tree, "interface") and len(tree.interface.items_tree) == 0:
            tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
            tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    alias_map: dict[str, bpy.types.Node] = {}
    if not replace:
        for existing_node in tree.nodes:
            alias_map[existing_node.name] = existing_node
            if existing_node.label:
                alias_map[existing_node.label] = existing_node

    # Pass 1: create/fetch nodes and apply props first so dynamic sockets materialize
    for idx, nspec in enumerate(args["nodes"]):
        alias = nspec["id"]
        bl_type = compat.resolve_node_type(nspec["node_type"], domain)

        node = None if replace else alias_map.get(alias)
        if node is not None and getattr(node, "bl_idname", None) != bl_type:
            raise HandlerError(
                "ERR_VALIDATION",
                f"Existing node '{alias}' has type '{node.bl_idname}', cannot patch as '{bl_type}'.",
            )
        if node is None:
            try:
                node = tree.nodes.new(type=bl_type)
            except RuntimeError as exc:
                raise HandlerError(
                    "ERR_VALIDATION",
                    f"Cannot create node '{bl_type}' in {domain} tree: {exc}",
                    hint="Query scene.inspect(scope='node_catalog', node_domain=...) for valid bl_idname values.",
                ) from exc
            node.name = alias

        if nspec.get("label") is not None:
            node.label = nspec["label"]
        if nspec.get("location") is not None:
            node.location = (float(nspec["location"][0]), float(nspec["location"][1]))
        elif replace:
            node.location = (idx * 260.0, 0.0)

        for prop_k, prop_v in nspec.get("props", {}).items():
            _apply_node_prop(node, prop_k, prop_v)

        alias_map[alias] = node

    # Pass 2: assign socket defaults after props have enabled the right sockets
    for nspec in args["nodes"]:
        node = alias_map[nspec["id"]]
        for sock_k, sock_v in nspec.get("inputs", {}).items():
            _set_socket_default(node, sock_k, sock_v)

    # Pass 3: wire links
    links_created = 0
    for lspec in args.get("links", []):
        src_node = alias_map.get(lspec["from_node"])
        dst_node = alias_map.get(lspec["to_node"])
        if src_node is None:
            raise HandlerError("ERR_NOT_FOUND", f"Link source node '{lspec['from_node']}' not found.")
        if dst_node is None:
            raise HandlerError("ERR_NOT_FOUND", f"Link target node '{lspec['to_node']}' not found.")

        src_sock = compat.find_node_socket(src_node.outputs, lspec["from_socket"])
        dst_sock = compat.find_node_socket(dst_node.inputs, lspec["to_socket"])
        tree.links.new(src_sock, dst_sock)
        links_created += 1

    # Pass 4: optional assignment to scene objects
    assigned: list[str] = []
    for obj_name in args.get("assign_to_objects", []):
        obj = compat.require_object(obj_name)
        if domain == "shader":
            if not hasattr(obj.data, "materials"):
                raise HandlerError("ERR_VALIDATION", f"Object '{obj.name}' does not support material slots.")
            if len(obj.data.materials) == 0:
                obj.data.materials.append(owner)
            else:
                obj.data.materials[0] = owner
            assigned.append(obj.name)
        elif domain == "geometry":
            mod = next((m for m in obj.modifiers if m.type == "NODES" and m.node_group == tree), None)
            if mod is None:
                mod = obj.modifiers.new(name=tree.name, type="NODES")
                if mod is None:
                    raise HandlerError(
                        "ERR_VALIDATION",
                        f"Object '{obj.name}' ({obj.type}) does not support Geometry Nodes modifiers.",
                    )
                mod.node_group = tree
            assigned.append(obj.name)

    if domain == "world":
        bpy.context.scene.world = owner

    if bpy.context.view_layer:
        bpy.context.view_layer.update()
    return {
        "domain": domain,
        "target": owner.name,
        "tree": tree.name,
        "mode": mode,
        "interface_sockets": interface_count,
        "node_count": len(tree.nodes),
        "links_created": links_created,
        "assigned_to": assigned,
    }