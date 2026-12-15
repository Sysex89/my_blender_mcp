from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from mcp.types import CallToolResult, ImageContent, TextContent, Tool
from pydantic import BaseModel, ValidationError

from .compact import CompactOptions, CompactSerializer
from .config import ServerConfig, ToolsetName
from .schema_flatten import SchemaFlattenOptions, flatten_pydantic_schema
from .schemas.common import ErrorDetail, ToolResponse


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    model: type[BaseModel]
    toolset: ToolsetName
    mutating: bool = True
    inline_schema: bool = True  # Set False on scene.batch to keep batch args lean


def build_mcp_tools(registry: list[ToolSpec], cfg: ServerConfig) -> list[Tool]:
    flatten_opts = SchemaFlattenOptions(
        strip_titles=True,
        const_to_enum=True,
        convert_prefix_items=True,
        nullable_style="type_array",
    )
    tools: list[Tool] = []
    for spec in registry:
        if spec.toolset not in cfg.enabled_toolsets:
            continue
        if cfg.read_only and spec.mutating:
            continue

        if cfg.flatten_json_schema and spec.inline_schema:
            schema = flatten_pydantic_schema(spec.model, flatten_opts)
        elif spec.name == "scene.batch" and cfg.flatten_json_schema:
            # Lean external schema for local LLMs; full SceneBatchArgs runs on validation
            schema = _lean_batch_schema()
        else:
            schema = spec.model.model_json_schema(mode="validation")

        tools.append(Tool(name=spec.name, description=spec.description, inputSchema=schema))
    return tools


def _lean_batch_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["steps"],
        "properties": {
            "expected_rev": {"type": ["integer", "null"], "minimum": 0},
            "undo_label": {"type": ["string", "null"], "minLength": 1, "maxLength": 80},
            "rollback_on_error": {"type": "boolean", "default": True},
            "steps": {
                "type": "array",
                "minItems": 1,
                "maxItems": 32,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["op", "args"],
                    "properties": {
                        "op": {"type": "string"},
                        "args": {"type": "object"},
                    },
                },
            },
        },
    }


def build_tool_result(
    name: str,
    resp: ToolResponse[Any],
    serializer: CompactSerializer,
) -> CallToolResult:
    image_block: ImageContent | None = None

    if name == "viewport.capture" and resp.ok and isinstance(resp.data, dict):
        data_copy = dict(resp.data)
        b64 = data_copy.pop("data_b64", None)
        mime = data_copy.get("mime_type", "image/webp")
        if isinstance(b64, str):
            image_block = ImageContent(type="image", data=b64, mimeType=mime)
            resp = resp.model_copy(update={"data": data_copy})

    text, is_error = serializer.to_mcp_tool_result(resp)
    blocks: list[TextContent | ImageContent] = [TextContent(type="text", text=text)]
    if image_block is not None:
        blocks.append(image_block)
    return CallToolResult(content=blocks, isError=is_error)


async def dispatch_tool_call(
    name: str,
    arguments: dict[str, Any],
    spec_by_name: dict[str, ToolSpec],
    ipc_client: Any,
    serializer: CompactSerializer,
    current_rev: int,
) -> CallToolResult:
    spec = spec_by_name.get(name)
    if spec is None:
        resp: ToolResponse[Any] = ToolResponse(
            ok=False,
            rev=current_rev,
            error=ErrorDetail(code="ERR_NOT_FOUND", message=f"Unknown tool '{name}'"),
        )
        return build_tool_result(name, resp, serializer)

    try:
        validated = spec.model.model_validate(arguments)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first["loc"])
        resp = ToolResponse(
            ok=False,
            rev=current_rev,
            error=ErrorDetail(
                code="ERR_VALIDATION",
                message=f"{loc}: {first['msg']}" if loc else first["msg"],
                hint="Check parameter types, bounds, and required discriminator fields.",
            ),
        )
        return build_tool_result(name, resp, serializer)

    raw_resp = await ipc_client.call(name, validated.model_dump(mode="json"))
    resp = ToolResponse[Any].model_validate(raw_resp)
    return build_tool_result(name, resp, serializer)