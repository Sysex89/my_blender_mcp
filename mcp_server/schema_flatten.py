from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Literal
from pydantic import BaseModel


NullableStyle = Literal["type_array", "omit_null", "keep"]


@dataclass(frozen=True)
class SchemaFlattenOptions:
    strip_titles: bool = True
    keep_root_title: bool = False
    const_to_enum: bool = True
    convert_prefix_items: bool = True
    nullable_style: NullableStyle = "type_array"
    strip_discriminator: bool = True
    strip_null_defaults: bool = True
    max_ref_depth: int = 16


def flatten_pydantic_schema(
    model: type[BaseModel],
    options: SchemaFlattenOptions | None = None,
) -> dict[str, Any]:
    """Export a Pydantic v2 model as a flat, Draft-07-safe JSON Schema."""
    opts = options or SchemaFlattenOptions()
    raw = model.model_json_schema(mode="validation")
    defs: dict[str, Any] = raw.pop("$defs", {})

    resolved = _transform_node(
        node=raw,
        defs=defs,
        opts=opts,
        ref_stack=frozenset(),
        depth=0,
        is_root=True,
    )
    if not isinstance(resolved, dict):
        raise TypeError("Root JSON Schema must resolve to an object")
    return resolved


def _resolve_pointer(ref: str, defs: dict[str, Any]) -> dict[str, Any] | None:
    if not ref.startswith("#/$defs/"):
        return None
    key = ref.removeprefix("#/$defs/")
    target = defs.get(key)
    return copy.deepcopy(target) if isinstance(target, dict) else None


def _transform_node(
    node: Any,
    defs: dict[str, Any],
    opts: SchemaFlattenOptions,
    ref_stack: frozenset[str],
    depth: int,
    is_root: bool = False,
) -> Any:
    if isinstance(node, list):
        return [
            _transform_node(item, defs, opts, ref_stack, depth)
            for item in node
        ]
    if not isinstance(node, dict):
        return node

    # 1. Inline $ref and merge sibling keywords (e.g., field-level description/default)
    if "$ref" in node:
        ref = node["$ref"]
        if ref in ref_stack or depth >= opts.max_ref_depth:
            # Break recursive cycles safely without infinite expansion
            return {"type": "object", "description": node.get("description", f"Recursive ref {ref}")}
        target = _resolve_pointer(ref, defs)
        if target is not None:
            merged = target
            for k, v in node.items():
                if k != "$ref":
                    merged[k] = v
            return _transform_node(
                merged,
                defs,
                opts,
                ref_stack | {ref},
                depth + 1,
                is_root=is_root,
            )

    out: dict[str, Any] = {}
    for key, val in node.items():
        if key == "$defs":
            continue
        if key == "discriminator" and opts.strip_discriminator:
            continue
        if key == "title" and opts.strip_titles and not (is_root and opts.keep_root_title):
            continue
        if key == "default" and val is None and opts.strip_null_defaults:
            continue

        if key == "properties" and isinstance(val, dict):
            # Do not recursively drop keys named "title"/"default" if they are actual model fields
            out["properties"] = {
                prop_name: _transform_node(prop_schema, defs, opts, ref_stack, depth)
                for prop_name, prop_schema in val.items()
            }
        else:
            out[key] = _transform_node(val, defs, opts, ref_stack, depth)

    # 2. Convert `const` -> single-element `enum` for broader grammar support
    if opts.const_to_enum and "const" in out:
        const_val = out.pop("const")
        out["enum"] = [const_val]
        if out.get("default") == const_val:
            out.pop("default", None)

    # 3. Convert JSON Schema 2020-12 `prefixItems` (Vec2/Vec3/ColorRGBA) -> Draft-07 `items`
    if opts.convert_prefix_items and "prefixItems" in out:
        out = _convert_prefix_items(out)

    # 4. Simplify `anyOf` containing `{"type": "null"}`
    if "anyOf" in out and isinstance(out["anyOf"], list):
        out = _simplify_nullable_anyof(out, opts.nullable_style)

    return out


def _convert_prefix_items(schema: dict[str, Any]) -> dict[str, Any]:
    prefix_items = schema.pop("prefixItems")
    if not isinstance(prefix_items, list) or not prefix_items:
        return schema

    first = prefix_items[0]
    if all(item == first for item in prefix_items[1:]):
        schema["items"] = first
    else:
        # Deduplicate heterogeneous tuple item schemas
        unique: list[dict[str, Any]] = []
        for item in prefix_items:
            if item not in unique:
                unique.append(item)
        schema["items"] = {"anyOf": unique}

    schema.setdefault("minItems", len(prefix_items))
    schema.setdefault("maxItems", len(prefix_items))
    return schema


def _simplify_nullable_anyof(
    schema: dict[str, Any],
    style: NullableStyle,
) -> dict[str, Any]:
    if style == "keep":
        return schema

    branches: list[Any] = schema["anyOf"]
    non_null = [b for b in branches if b != {"type": "null"}]
    has_null = len(non_null) < len(branches)

    if not has_null or len(non_null) != 1 or not isinstance(non_null[0], dict):
        return schema

    base = dict(non_null[0])
    siblings = {k: v for k, v in schema.items() if k != "anyOf"}

    if style == "omit_null":
        base.update(siblings)
        return base

    # style == "type_array"
    base_type = base.get("type")
    if isinstance(base_type, str):
        base["type"] = [base_type, "null"]
        if "enum" in base and isinstance(base["enum"], list) and None not in base["enum"]:
            base["enum"] = [*base["enum"], None]
        base.update(siblings)
        return base
    if isinstance(base_type, list) and "null" not in base_type:
        base["type"] = [*base_type, "null"]
        if "enum" in base and isinstance(base["enum"], list) and None not in base["enum"]:
            base["enum"] = [*base["enum"], None]
        base.update(siblings)
        return base

    # Complex inner union (e.g., discriminated union | None): keep anyOf intact
    return schema