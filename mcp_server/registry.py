from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from mcp.types import CallToolResult, ImageContent, TextContent, Tool, ToolAnnotations
from pydantic import BaseModel, ValidationError

from .compact import CompactSerializer
from .config import ServerConfig, ToolsetName
from .ipc_client import IPCClientError
from .schema_flatten import SchemaFlattenOptions, flatten_pydantic_schema
from .schemas.animation import AnimKeyframeArgs
from .schemas.common import ErrorDetail, ToolResponse
from .schemas.curve import CurveManageArgs
from .schemas.modeling import (
    MeshCreateArgs,
    MeshEditBmeshArgs,
    ModifierConfigureArgs,
    NodeGraphBuildArgs,
    UvOperateArgs,
)
from .schemas.rigging import ArmatureEditArgs
from .schemas.scene import (
    HistoryUndoArgs,
    IoTransferArgs,
    ObjectManageArgs,
    SceneInspectArgs,
)
from .schemas.verify_batch import (
    SceneBatchArgs,
    SpatialVerifyArgs,
    ViewportCaptureArgs,
)


TOOL_RESPONSE_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ok", "rev"],
    "properties": {
        "ok": {"type": "boolean"},
        "rev": {"type": "integer", "minimum": 0},
        "undo": {"type": "string"},
        "data": {},
        "error": {
            "type": "object",
            "required": ["code", "message"],
            "properties": {
                "code": {"type": "string"},
                "message": {"type": "string"},
                "step": {"type": "integer"},
                "rolled_back": {"type": "boolean"},
                "hint": {"type": "string"},
                "details": {"type": "object"},
            },
        },
        "ctx": {"type": "object"},
    },
}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    title: str
    description: str
    model: type[BaseModel]
    toolset: ToolsetName
    mutating: bool = True
    inline_schema: bool = True  # Set False on scene.batch to keep batch args lean
    read_only_hint: bool = False
    destructive_hint: bool = True
    idempotent_hint: bool = False
    open_world_hint: bool = False


TOOL_SPECS: list[ToolSpec] = [
    ToolSpec(
        name="scene.inspect",
        title="Inspect Blender Scene",
        description="Read-only inspection of scene tree, object details, materials, node graphs, node catalog, collections, render settings, undo stack, armatures, animation, or .blend audit.",
        model=SceneInspectArgs,
        toolset="core",
        mutating=False,
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
    ToolSpec(
        name="scene.batch",
        title="Execute Atomic Scene Batch",
        description="Execute multiple operations atomically in one Blender main-thread tick and one Ctrl+Z entry, with $N.field bindings and automatic rollback on failure.",
        model=SceneBatchArgs,
        toolset="core",
        mutating=True,
        inline_schema=False,
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    ToolSpec(
        name="object.manage",
        title="Manage Scene Objects",
        description="Manage scene objects: transform, parent, collection link, duplicate, delete, shading, origin, material assignment, visibility, rename, and create/configure cameras, lights, and empties.",
        model=ObjectManageArgs,
        toolset="core",
        mutating=True,
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    ToolSpec(
        name="mesh.create",
        title="Create Mesh Object",
        description="Create parametric primitive meshes (box, cylinder, cone, uv_sphere, ico_sphere, grid) or raw indexed meshes.",
        model=MeshCreateArgs,
        toolset="mesh",
        mutating=True,
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    ToolSpec(
        name="mesh.edit_bmesh",
        title="Edit Mesh Geometry (BMesh)",
        description="Run pure bmesh modeling operations (extrude, inset, bevel, bisect, merge_by_distance, subdivide, transform_elements, set_edge_flags, cleanup) with geometric selectors.",
        model=MeshEditBmeshArgs,
        toolset="mesh",
        mutating=True,
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    ToolSpec(
        name="curve.manage",
        title="Manage Curves",
        description="Create or edit Bezier, NURBS, and Poly curves, configure bevel/extrude geometry, and convert curves to meshes.",
        model=CurveManageArgs,
        toolset="curve",
        mutating=True,
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    ToolSpec(
        name="modifier.configure",
        title="Configure Object Modifiers",
        description="Add, upsert, remove, apply, or reorder object modifiers (Bevel, Boolean, Solidify, Subsurf, Array, Mirror, WeightedNormal, Remesh, Geometry Nodes).",
        model=ModifierConfigureArgs,
        toolset="mesh",
        mutating=True,
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    ToolSpec(
        name="nodegraph.build",
        title="Build Node Graph",
        description="Build or patch Shader, World, Geometry Nodes, and Compositor node graphs with version-safe node/socket resolution.",
        model=NodeGraphBuildArgs,
        toolset="nodes",
        mutating=True,
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    ToolSpec(
        name="uv.operate",
        title="Operate on UVs",
        description="Perform UV unwrapping, smart project, seam marking/clearing, and island packing on mesh objects.",
        model=UvOperateArgs,
        toolset="uv",
        mutating=True,
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    ToolSpec(
        name="armature.edit",
        title="Edit Armature & Rigging",
        description="Create and edit armatures, bones, bone collections, pose transforms, constraints, and mesh skinning/binding.",
        model=ArmatureEditArgs,
        toolset="rigging",
        mutating=True,
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    ToolSpec(
        name="anim.keyframe",
        title="Keyframe Animation",
        description="Set or delete keyframes, assign actions/slots (Blender 4.2–5.x), and configure timeline range and FPS.",
        model=AnimKeyframeArgs,
        toolset="anim",
        mutating=True,
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    ToolSpec(
        name="spatial.verify",
        title="Verify Spatial Geometry",
        description="Evaluate geometry via depsgraph + world-space BVHTree to verify topology, bounds, grounding, intersections, clearance, and UV health, with optional rollback assertions.",
        model=SpatialVerifyArgs,
        toolset="verify",
        mutating=False,
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
    ToolSpec(
        name="viewport.capture",
        title="Capture Viewport Image",
        description="Capture a framed viewport image (base64 WebP/JPEG/PNG) targeting specified focus objects or camera angles.",
        model=ViewportCaptureArgs,
        toolset="vision",
        mutating=False,
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
    ToolSpec(
        name="io.transfer",
        title="Import / Export / Save Files",
        description="Sandboxed import, export, or save_blend for glb, gltf, fbx, obj, stl, usd, and blend files within configured workspace_roots.",
        model=IoTransferArgs,
        toolset="io",
        mutating=True,
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=True,
    ),
    ToolSpec(
        name="history.undo",
        title="Undo / Redo / Inspect History",
        description="Inspect the agent undo stack or safely undo/redo agent-committed transactions.",
        model=HistoryUndoArgs,
        toolset="core",
        mutating=False,  # read_only allows inspect_stack; undo/redo guarded in dispatch_tool_call
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    ),
]


def _build_tool_input_schema(spec: ToolSpec, cfg: ServerConfig) -> dict[str, Any]:
    flatten_opts = SchemaFlattenOptions(
        strip_titles=True,
        const_to_enum=True,
        convert_prefix_items=True,
        nullable_style="type_array",
    )
    if cfg.flatten_json_schema and spec.inline_schema:
        return flatten_pydantic_schema(spec.model, flatten_opts)
    if spec.name == "scene.batch" and cfg.flatten_json_schema:
        # Lean external schema for local LLMs; full SceneBatchArgs runs on validation
        return _lean_batch_schema(max_steps=cfg.max_batch_steps)
    return spec.model.model_json_schema(mode="validation")


def build_mcp_tools(registry: list[ToolSpec], cfg: ServerConfig) -> list[Tool]:
    tools: list[Tool] = []
    for spec in registry:
        if spec.toolset not in cfg.enabled_toolsets:
            continue
        if cfg.read_only and spec.mutating:
            continue

        is_ro = spec.read_only_hint or (cfg.read_only and spec.name == "history.undo")
        is_destructive = False if is_ro else spec.destructive_hint
        annotations = ToolAnnotations(
            title=spec.title,
            read_only_hint=is_ro,
            destructive_hint=is_destructive,
            idempotent_hint=spec.idempotent_hint or is_ro,
            open_world_hint=spec.open_world_hint,
        )

        tools.append(
            Tool(
                name=spec.name,
                title=spec.title,
                description=spec.description,
                input_schema=_build_tool_input_schema(spec, cfg),
                output_schema=TOOL_RESPONSE_OUTPUT_SCHEMA if cfg.emit_structured_content else None,
                annotations=annotations,
            )
        )
    return tools


def _lean_batch_schema(*, max_steps: int = 32) -> dict[str, Any]:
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
                "maxItems": max_steps,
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
    *,
    emit_structured_content: bool = True,
    force_full_ctx: bool = False,
) -> CallToolResult:
    image_block: ImageContent | None = None

    if name == "viewport.capture" and resp.ok and isinstance(resp.data, dict):
        data_copy = dict(resp.data)
        b64 = data_copy.pop("data_b64", None)
        mime = data_copy.get("mime_type", "image/webp")
        if isinstance(b64, str):
            image_block = ImageContent(type="image", data=b64, mime_type=mime)
            resp = resp.model_copy(update={"data": data_copy})

    structured_dict, text, is_error = serializer.to_mcp_payload(resp, force_full_ctx=force_full_ctx)
    blocks: list[TextContent | ImageContent] = [TextContent(type="text", text=text)]
    if image_block is not None:
        blocks.append(image_block)
    return CallToolResult(
        content=blocks,
        structured_content=structured_dict if emit_structured_content else None,
        is_error=is_error,
    )


def _append_audit_record(
    cfg: ServerConfig,
    *,
    op: str,
    resp: ToolResponse[Any],
    duration_ms: float,
) -> None:
    if cfg.audit_log is None:
        return
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "op": op,
        "rev": resp.rev,
        "duration_ms": round(duration_ms, 2),
        "ok": resp.ok,
        "rolled_back": bool(resp.error.rolled_back) if resp.error is not None else False,
        "error_code": resp.error.code if resp.error is not None else None,
    }
    try:
        cfg.audit_log.parent.mkdir(parents=True, exist_ok=True)
        with cfg.audit_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")
    except OSError:
        pass


async def dispatch_tool_call(
    name: str,
    arguments: dict[str, Any],
    spec_by_name: dict[str, ToolSpec],
    ipc_client: Any,
    serializer: CompactSerializer,
    current_rev: int,
    *,
    cfg: ServerConfig | None = None,
) -> CallToolResult:
    t0 = time.monotonic()
    emit_structured = cfg.emit_structured_content if cfg is not None else True
    force_full_ctx = cfg.stateless_http if cfg is not None else False

    def _finish(resp: ToolResponse[Any]) -> CallToolResult:
        if cfg is not None:
            _append_audit_record(cfg, op=name, resp=resp, duration_ms=(time.monotonic() - t0) * 1000.0)
        return build_tool_result(
            name,
            resp,
            serializer,
            emit_structured_content=emit_structured,
            force_full_ctx=force_full_ctx,
        )

    spec = spec_by_name.get(name)
    if spec is None:
        return _finish(
            ToolResponse(
                ok=False,
                rev=current_rev,
                error=ErrorDetail(code="ERR_NOT_FOUND", message=f"Unknown tool '{name}'"),
            )
        )

    if cfg is not None:
        if spec.toolset not in cfg.enabled_toolsets:
            return _finish(
                ToolResponse(
                    ok=False,
                    rev=current_rev,
                    error=ErrorDetail(
                        code="ERR_SANDBOX_DENIED",
                        message=f"Tool '{name}' belongs to disabled toolset '{spec.toolset}'.",
                    ),
                )
            )
        if cfg.read_only and spec.mutating:
            return _finish(
                ToolResponse(
                    ok=False,
                    rev=current_rev,
                    error=ErrorDetail(
                        code="ERR_SANDBOX_DENIED",
                        message=f"Tool '{name}' is blocked in read_only mode.",
                    ),
                )
            )

    try:
        validated = spec.model.model_validate(arguments)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first["loc"])
        return _finish(
            ToolResponse(
                ok=False,
                rev=current_rev,
                error=ErrorDetail(
                    code="ERR_VALIDATION",
                    message=f"{loc}: {first['msg']}" if loc else first["msg"],
                    hint="Check parameter types, bounds, and required discriminator fields.",
                ),
            )
        )

    dumped = validated.model_dump(mode="json")

    if cfg is not None:
        if name == "history.undo":
            if cfg.read_only and dumped.get("action") != "inspect_stack":
                return _finish(
                    ToolResponse(
                        ok=False,
                        rev=current_rev,
                        error=ErrorDetail(
                            code="ERR_SANDBOX_DENIED",
                            message="Only history.undo(action='inspect_stack') is allowed in read_only mode.",
                        ),
                    )
                )
            dumped["_undo_guard"] = cfg.undo_guard

        if name == "scene.batch":
            steps = dumped.get("steps", [])
            if len(steps) > cfg.max_batch_steps:
                return _finish(
                    ToolResponse(
                        ok=False,
                        rev=current_rev,
                        error=ErrorDetail(
                            code="ERR_LIMIT_EXCEEDED",
                            message=f"Batch has {len(steps)} steps, exceeding max_batch_steps={cfg.max_batch_steps}.",
                        ),
                    )
                )
            roots_list = [str(p) for p in cfg.workspace_roots]
            dumped["_workspace_roots"] = roots_list
            raw_steps = arguments.get("steps") if isinstance(arguments.get("steps"), list) else []
            for s_idx, step in enumerate(steps):
                step_op = step.get("op")
                inner_spec = spec_by_name.get(step_op)
                if inner_spec is None:
                    return _finish(
                        ToolResponse(
                            ok=False,
                            rev=current_rev,
                            error=ErrorDetail(
                                code="ERR_NOT_FOUND",
                                message=f"Batch step {s_idx} references unknown op '{step_op}'.",
                                step=s_idx,
                            ),
                        )
                    )
                if inner_spec.toolset not in cfg.enabled_toolsets:
                    return _finish(
                        ToolResponse(
                            ok=False,
                            rev=current_rev,
                            error=ErrorDetail(
                                code="ERR_SANDBOX_DENIED",
                                message=f"Batch step {s_idx} op '{step_op}' belongs to disabled toolset '{inner_spec.toolset}'.",
                                step=s_idx,
                            ),
                        )
                    )
                if cfg.read_only and inner_spec.mutating:
                    return _finish(
                        ToolResponse(
                            ok=False,
                            rev=current_rev,
                            error=ErrorDetail(
                                code="ERR_SANDBOX_DENIED",
                                message=f"Batch step {s_idx} op '{step_op}' is blocked in read_only mode.",
                                step=s_idx,
                            ),
                        )
                    )
                step_args = step.get("args")
                if isinstance(step_args, dict):
                    if step_op == "io.transfer":
                        step_args["_workspace_roots"] = roots_list
                    elif step_op == "viewport.capture":
                        raw_step = raw_steps[s_idx] if s_idx < len(raw_steps) and isinstance(raw_steps[s_idx], dict) else {}
                        raw_step_args = raw_step.get("args") if isinstance(raw_step.get("args"), dict) else {}
                        if "format" not in raw_step_args:
                            step_args["format"] = cfg.default_capture_format
                        step_args["width"] = min(int(step_args.get("width", 640)), cfg.max_capture_px)
                        step_args["height"] = min(int(step_args.get("height", 480)), cfg.max_capture_px)
                    elif step_op == "anim.keyframe":
                        cmd = step_args.get("command") or {}
                        if cmd.get("action") == "set_keyframes":
                            total_kfs = sum(len(t.get("points", [])) for t in cmd.get("tracks", []))
                            if total_kfs > cfg.max_keyframes_per_call:
                                return _finish(
                                    ToolResponse(
                                        ok=False,
                                        rev=current_rev,
                                        error=ErrorDetail(
                                            code="ERR_LIMIT_EXCEEDED",
                                            message=f"Batch step {s_idx} sets {total_kfs} keyframes, exceeding max_keyframes_per_call={cfg.max_keyframes_per_call}.",
                                            step=s_idx,
                                        ),
                                    )
                                )

        needs_expected_rev = spec.mutating or (
            name == "history.undo" and dumped.get("action") in ("undo", "redo")
        )
        if cfg.require_expected_rev and needs_expected_rev and dumped.get("expected_rev") is None:
            return _finish(
                ToolResponse(
                    ok=False,
                    rev=current_rev,
                    error=ErrorDetail(
                        code="ERR_VALIDATION",
                        message="Server policy requires expected_rev on all mutating calls.",
                    ),
                )
            )
        if name == "io.transfer" or (name == "scene.inspect" and dumped.get("scope") == "blend_audit"):
            dumped["_workspace_roots"] = [str(p) for p in cfg.workspace_roots]
        if name == "viewport.capture":
            if "format" not in arguments:
                dumped["format"] = cfg.default_capture_format
            dumped["width"] = min(int(dumped.get("width", 640)), cfg.max_capture_px)
            dumped["height"] = min(int(dumped.get("height", 480)), cfg.max_capture_px)
        if name == "anim.keyframe":
            cmd = dumped.get("command") or {}
            if cmd.get("action") == "set_keyframes":
                total_kfs = sum(len(t.get("points", [])) for t in cmd.get("tracks", []))
                if total_kfs > cfg.max_keyframes_per_call:
                    return _finish(
                        ToolResponse(
                            ok=False,
                            rev=current_rev,
                            error=ErrorDetail(
                                code="ERR_LIMIT_EXCEEDED",
                                message=f"Requested {total_kfs} keyframes, exceeding max_keyframes_per_call={cfg.max_keyframes_per_call}.",
                            ),
                        )
                    )
        if cfg.dry_run_validate:
            return _finish(
                ToolResponse(
                    ok=True,
                    rev=current_rev,
                    data={"dry_run": True, "op": name, "validated": True},
                )
            )

    expected_rev = dumped.pop("expected_rev", None)
    undo_label = dumped.pop("undo_label", None)

    try:
        raw_resp = await ipc_client.call(
            name,
            dumped,
            expected_rev=expected_rev,
            undo_label=undo_label,
        )
    except IPCClientError as exc:
        return _finish(
            ToolResponse(
                ok=False,
                rev=getattr(ipc_client, "latest_rev", current_rev),
                error=ErrorDetail(code=exc.code, message=exc.message, hint=exc.hint),
            )
        )

    payload = {k: v for k, v in raw_resp.items() if k != "id"}
    try:
        resp = ToolResponse[Any].model_validate(payload)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else None
        msg = first["msg"] if first else str(exc)
        return _finish(
            ToolResponse(
                ok=False,
                rev=getattr(ipc_client, "latest_rev", current_rev),
                error=ErrorDetail(
                    code="ERR_INTERNAL",
                    message=f"Malformed response from Blender for '{name}': {msg}",
                ),
            )
        )
    return _finish(resp)
