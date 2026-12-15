import json
from mcp_server.compact import CompactOptions, CompactSerializer
from mcp_server.schema_flatten import flatten_pydantic_schema
from mcp_server.schemas.common import ActiveContext, ActiveObjectSummary, ErrorDetail, ToolResponse
from mcp_server.schemas.modeling import MeshCreateArgs
from mcp_server.schemas.scene import ObjectManageArgs


def test_flatten_removes_defs_discriminator_and_prefix_items():
    schema = flatten_pydantic_schema(MeshCreateArgs)
    raw = json.dumps(schema)

    assert "$defs" not in schema
    assert '"$ref"' not in raw
    assert '"discriminator"' not in raw
    assert '"prefixItems"' not in raw
    assert '"title"' not in raw

    # Vec3 `loc` becomes Draft-07 homogeneous array
    loc_schema = schema["properties"]["loc"]
    assert loc_schema["type"] == "array"
    assert loc_schema["items"] == {"type": "number"}
    assert loc_schema["minItems"] == 3
    assert loc_schema["maxItems"] == 3


def test_flatten_preserves_explicit_null_for_unparenting():
    schema = flatten_pydantic_schema(ObjectManageArgs)
    cmd_schema = schema["properties"]["command"]
    cmd_variants = cmd_schema.get("oneOf") or cmd_schema["anyOf"]
    parent_variant = next(
        v for v in cmd_variants if v["properties"]["action"]["enum"] == ["parent"]
    )
    # Null must remain valid so parent=None clears parent
    assert parent_variant["properties"]["parent"]["type"] == ["string", "null"]


def test_compact_float_quantization_empty_preservation_and_rev_collapse():
    ser = CompactSerializer(CompactOptions(enabled=True, float_precision=4, max_list_items=3))
    ctx = ActiveContext(
        rev=7,
        mode="OBJECT",
        active=ActiveObjectSummary(
            name="Chassis",
            type="MESH",
            dims=(0.42000001, 0.28, -0.00000004),
            loc=(-0.0, 1.0000001, 0.0),
            scale_applied=True,
        ),
        selected=["Chassis"],
        selected_total=1,
        cursor=(0.0, 0.0, 0.0),
        frame=1,
        unit_system="METRIC",
        unit_scale=1.0,
    )

    resp1 = ToolResponse(
        ok=True,
        rev=7,
        data={"intersections": [], "extra_empty": {}, "verts": ["v0", "v1", "v2", "v3", "v4"]},
        ctx=ctx,
    )
    d1 = ser.serialize_dict(resp1)
    assert d1["data"]["intersections"] == []          # Preserved
    assert "extra_empty" not in d1["data"]            # Stripped
    assert d1["data"]["verts"] == {"items": ["v0", "v1", "v2"], "total": 5, "truncated": True}
    assert d1["ctx"]["active"]["dims"] == [0.42, 0.28, 0.0]
    assert d1["ctx"]["active"]["loc"] == [0.0, 1.0, 0.0]
    assert "unit_system" not in d1["ctx"]             # Default METRIC 1.0 stripped

    # Second response with same rev collapses ctx
    resp2 = ToolResponse(ok=True, rev=7, data={"ok_check": True}, ctx=ctx)
    d2 = ser.serialize_dict(resp2)
    assert d2["ctx"] == {"rev": 7, "unchanged": True}

    # Stale context error forces full ctx even if rev matches last seen, and sets isError=True
    resp_err = ToolResponse(
        ok=False,
        rev=7,
        error=ErrorDetail(code="ERR_STALE_CONTEXT", message="Expected rev 6, got 7"),
        ctx=ctx,
    )
    text, is_error = ser.to_mcp_tool_result(resp_err)
    assert is_error is True
    parsed = json.loads(text)
    assert "active" in parsed["ctx"]
    assert "rolled_back" not in parsed["error"]