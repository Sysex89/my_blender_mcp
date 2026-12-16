from __future__ import annotations

import re
from typing import Annotated, Any, Literal, Union
from pydantic import Field, model_validator
from .animation import AnimKeyframeArgs
from .common import (
    FiniteFloat, MutatingArgs, NameOrRef, NonNegativeFloat,
    PositiveFloat, StrictModel, Vec3,
)
from .curve import CurveManageArgs
from .modeling import (
    MeshCreateArgs, MeshEditBmeshArgs, ModifierConfigureArgs,
    NodeGraphBuildArgs, UvOperateArgs,
)
from .rigging import ArmatureEditArgs
from .scene import IoTransferArgs, ObjectManageArgs

_BATCH_REF_RE = re.compile(r"^\$(\d+)\.([a-zA-Z_][a-zA-Z0-9_]*)$")

# --- 10. spatial.verify ---

SpatialCheck = Literal[
    "topology",
    "bounds",
    "grounding",
    "intersections",
    "clearance",
    "uv_health",
]


class SpatialAssertions(StrictModel):
    """Optional invariant gates. Failure returns ERR_ASSERTION_FAILED (triggers batch rollback)."""
    max_non_manifold_edges: int | None = Field(default=None, ge=0)
    max_loose_verts: int | None = Field(default=None, ge=0)
    require_applied_scale: bool | None = None
    require_positive_volume: bool | None = None
    max_intersecting_pairs: int | None = Field(default=None, ge=0)
    require_grounded: bool | None = None
    min_clearance: NonNegativeFloat | None = None
    max_uv_out_of_bounds_ratio: Annotated[float, Field(ge=0.0, le=1.0)] | None = None


class SpatialVerifyArgs(StrictModel):
    targets: list[NameOrRef] = Field(min_length=1, max_length=64)
    checks: list[SpatialCheck] = Field(min_length=1, max_length=6)
    evaluated: bool = Field(
        default=True,
        description="Evaluate modifiers/GeoNodes via depsgraph before measuring.",
    )
    ground_target: NameOrRef | None = Field(
        default=None,
        description="Reference mesh for grounding check; null checks against ground_z plane.",
    )
    ground_z: FiniteFloat = 0.0
    ground_tolerance: PositiveFloat = 0.001
    intersection_epsilon: NonNegativeFloat = Field(
        default=0.0001,
        description="Negative shrink/tolerance to separate flush contact from true penetration.",
    )
    clearance_pairs: list[tuple[NameOrRef, NameOrRef]] | None = None
    assertions: SpatialAssertions | None = None


# --- 11. viewport.capture ---

class ViewportCaptureArgs(StrictModel):
    focus_objects: list[NameOrRef] | None = Field(
        default=None,
        description="Frame camera tightly around these objects' combined world AABB.",
    )
    view: Literal["iso", "front", "back", "left", "right", "top", "bottom", "user", "custom"] = "iso"
    camera_loc: Vec3 | None = Field(default=None, description="Used only when view='custom'.")
    camera_target: Vec3 | None = Field(default=None, description="Used only when view='custom'.")
    lens_mm: Annotated[float, Field(ge=10.0, le=250.0)] = 50.0
    frame_padding: Annotated[float, Field(ge=1.0, le=2.5)] = 1.2
    shading: Literal["SOLID", "WIREFRAME", "MATERIAL", "RENDERED"] = "SOLID"
    show_overlays: bool = False
    width: int = Field(default=640, ge=128, le=1024)
    height: int = Field(default=480, ge=128, le=1024)
    format: Literal["webp", "jpeg", "png"] = "webp"


# --- 12. scene.batch ---

class BatchObjectManageStep(StrictModel):
    op: Literal["object.manage"] = "object.manage"
    args: ObjectManageArgs


class BatchMeshCreateStep(StrictModel):
    op: Literal["mesh.create"] = "mesh.create"
    args: MeshCreateArgs


class BatchMeshEditStep(StrictModel):
    op: Literal["mesh.edit_bmesh"] = "mesh.edit_bmesh"
    args: MeshEditBmeshArgs


class BatchModifierStep(StrictModel):
    op: Literal["modifier.configure"] = "modifier.configure"
    args: ModifierConfigureArgs


class BatchNodeGraphStep(StrictModel):
    op: Literal["nodegraph.build"] = "nodegraph.build"
    args: NodeGraphBuildArgs


class BatchUvStep(StrictModel):
    op: Literal["uv.operate"] = "uv.operate"
    args: UvOperateArgs


class BatchVerifyStep(StrictModel):
    op: Literal["spatial.verify"] = "spatial.verify"
    args: SpatialVerifyArgs


class BatchIoStep(StrictModel):
    op: Literal["io.transfer"] = "io.transfer"
    args: IoTransferArgs


class BatchCurveManageStep(StrictModel):
    op: Literal["curve.manage"] = "curve.manage"
    args: CurveManageArgs


class BatchArmatureEditStep(StrictModel):
    op: Literal["armature.edit"] = "armature.edit"
    args: ArmatureEditArgs


class BatchAnimKeyframeStep(StrictModel):
    op: Literal["anim.keyframe"] = "anim.keyframe"
    args: AnimKeyframeArgs


BatchStep = Annotated[
    Union[
        BatchObjectManageStep,
        BatchMeshCreateStep,
        BatchMeshEditStep,
        BatchCurveManageStep,
        BatchModifierStep,
        BatchNodeGraphStep,
        BatchUvStep,
        BatchArmatureEditStep,
        BatchAnimKeyframeStep,
        BatchVerifyStep,
        BatchIoStep,
    ],
    Field(discriminator="op"),
]


class SceneBatchArgs(MutatingArgs):
    """Executes steps inside one main-thread tick and one AgentUndoTransaction."""
    steps: list[BatchStep] = Field(min_length=1, max_length=128)
    rollback_on_error: bool = True

    @model_validator(mode="after")
    def _validate_forward_refs(self) -> SceneBatchArgs:
        """Reject $N.field bindings pointing to current or future steps."""
        def _walk(val: Any, step_idx: int) -> None:
            if isinstance(val, str):
                m = _BATCH_REF_RE.match(val)
                if m and int(m.group(1)) >= step_idx:
                    raise ValueError(
                        f"Step {step_idx} references future/self step ${m.group(1)}"
                    )
            elif isinstance(val, dict):
                for v in val.values():
                    _walk(v, step_idx)
            elif isinstance(val, (list, tuple)):
                for item in val:
                    _walk(item, step_idx)

        for idx, step in enumerate(self.steps):
            _walk(step.args.model_dump(), idx)
        return self