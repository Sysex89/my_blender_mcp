from __future__ import annotations

import re
from typing import Any, Callable

from ..errors import HandlerError
from ..transaction import AgentUndoTransaction, handle_history_undo
from .animation import handle_anim_keyframe
from .curve import handle_curve_manage
from .inspect import handle_scene_inspect
from .io_transfer import handle_io_transfer
from .mesh import handle_mesh_create, handle_mesh_edit_bmesh
from .modifiers import handle_modifier_configure
from .nodes import handle_nodegraph_build
from .object_ops import handle_object_manage
from .rigging import handle_armature_edit
from .spatial import handle_spatial_verify
from .uv import handle_uv_operate
from .viewport import handle_viewport_capture

_BATCH_REF_RE = re.compile(r"^\$(\d+)\.([a-zA-Z_][a-zA-Z0-9_]*)$")


def resolve_batch_refs(value: Any, prior_results: list[dict[str, Any]]) -> Any:
    """Replaces '$N.field' placeholders with concrete values returned by step N."""
    if isinstance(value, str):
        m = _BATCH_REF_RE.match(value)
        if not m:
            return value
        step_idx = int(m.group(1))
        field_name = m.group(2)
        if step_idx < 0 or step_idx >= len(prior_results):
            raise HandlerError(
                "ERR_VALIDATION",
                f"Batch ref '{value}' out of range (completed steps: {len(prior_results)}).",
            )
        step_data = prior_results[step_idx]
        if not isinstance(step_data, dict) or field_name not in step_data:
            raise HandlerError(
                "ERR_VALIDATION",
                f"Batch ref '{value}' field '{field_name}' missing from step {step_idx} output.",
            )
        return step_data[field_name]

    if isinstance(value, list):
        return [resolve_batch_refs(item, prior_results) for item in value]
    if isinstance(value, dict):
        return {k: resolve_batch_refs(v, prior_results) for k, v in value.items()}
    return value


def handle_scene_batch(args: dict[str, Any]) -> dict[str, Any]:
    steps: list[dict[str, Any]] = args["steps"]
    rollback_on_error: bool = bool(args.get("rollback_on_error", True))
    undo_label: str = args.get("_undo_label") or args.get("undo_label") or "Batch"
    results: list[Any] = []

    with AgentUndoTransaction(label=undo_label, rollback_on_error=rollback_on_error):
        for idx, step in enumerate(steps):
            op_name = step["op"]
            try:
                if op_name == "scene.batch":
                    raise HandlerError("ERR_VALIDATION", "Nested scene.batch calls are forbidden.")
                if op_name == "history.undo":
                    raise HandlerError("ERR_VALIDATION", "history.undo cannot be called inside scene.batch.")
                handler = DISPATCH.get(op_name)
                if handler is None:
                    raise HandlerError("ERR_NOT_FOUND", f"Unsupported batch op '{op_name}'.")

                resolved_args = resolve_batch_refs(step["args"], results)
                if op_name == "io.transfer" and "_workspace_roots" in args and "_workspace_roots" not in resolved_args:
                    resolved_args = {**resolved_args, "_workspace_roots": args["_workspace_roots"]}
                step_out = handler(resolved_args)
            except HandlerError as exc:
                exc.step = idx  # type: ignore[attr-defined]
                exc.details = {**(exc.details or {}), "failed_op": op_name}
                raise
            results.append(step_out)

    return {"steps": results}


DISPATCH: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "scene.inspect": handle_scene_inspect,
    "scene.batch": handle_scene_batch,
    "object.manage": handle_object_manage,
    "mesh.create": handle_mesh_create,
    "mesh.edit_bmesh": handle_mesh_edit_bmesh,
    "curve.manage": handle_curve_manage,
    "modifier.configure": handle_modifier_configure,
    "nodegraph.build": handle_nodegraph_build,
    "uv.operate": handle_uv_operate,
    "armature.edit": handle_armature_edit,
    "anim.keyframe": handle_anim_keyframe,
    "spatial.verify": handle_spatial_verify,
    "viewport.capture": handle_viewport_capture,
    "io.transfer": handle_io_transfer,
    "history.undo": handle_history_undo,
}


def dispatch_op(op: str, args: dict[str, Any]) -> dict[str, Any]:
    handler = DISPATCH.get(op)
    if handler is None:
        raise HandlerError("ERR_NOT_FOUND", f"Unknown operation '{op}'.")
    return handler(args)