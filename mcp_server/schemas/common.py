from __future__ import annotations

from typing import Annotated, Any, Generic, Literal, TypeVar
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

T = TypeVar("T")

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
PositiveFloat = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]

Vec2 = tuple[FiniteFloat, FiniteFloat]
Vec3 = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
Vec4 = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
QuatWXYZ = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
ColorRGB = tuple[
    Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)],
    Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)],
    Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)],
]
ColorRGBA = tuple[
    Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)],
    Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)],
    Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)],
    Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)],
]

# Matches either a Blender ID name or a batch output binding like "$0.name"
NameOrRef = Annotated[str, StringConstraints(min_length=1, max_length=128, strip_whitespace=True)]

ErrorCode = Literal[
    "ERR_STALE_CONTEXT",     # expected_rev != current rev
    "ERR_NOT_FOUND",         # target object/material/modifier/socket missing
    "ERR_VALIDATION",        # Pydantic or semantic constraint failed
    "ERR_MODE_CONFLICT",     # requested op incompatible with current mode
    "ERR_ASSERTION_FAILED",  # spatial.verify gate triggered rollback
    "ERR_UNAPPLIED_SCALE",   # precondition blocked op on non-uniform scale
    "ERR_LIMIT_EXCEEDED",    # vertex/face/batch/resolution cap hit
    "ERR_SANDBOX_DENIED",    # path outside workspace_roots or read_only mode
    "ERR_UNDO_GUARD",        # attempted to undo a non-agent user step
    "ERR_TIMEOUT",           # Blender main thread did not respond in time
    "ERR_DISCONNECTED",      # IPC socket unavailable
    "ERR_INTERNAL",          # unexpected Blender exception (rolled back)
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MutatingArgs(StrictModel):
    """Mixin for all state-changing tool inputs."""
    expected_rev: int | None = Field(
        default=None,
        ge=0,
        description="Optimistic concurrency check against active_context.rev.",
    )
    undo_label: str | None = Field(
        default=None,
        min_length=1,
        max_length=80,
        description="Human-readable label for the single Ctrl+Z entry.",
    )


class ActiveObjectSummary(StrictModel):
    name: str
    type: str
    dims: Vec3
    loc: Vec3
    scale_applied: bool


class View3DSnapshot(StrictModel):
    persp: Literal["PERSP", "ORTHO", "CAMERA"]
    loc: Vec3
    target: Vec3
    dist: NonNegativeFloat


class ActiveContext(StrictModel):
    rev: int = Field(ge=0)
    mode: str
    active: ActiveObjectSummary | None = None
    selected: list[str] = Field(default_factory=list)
    selected_total: int = Field(ge=0)
    collection: str | None = None
    cursor: Vec3
    frame: int
    unit_system: Literal["NONE", "METRIC", "IMPERIAL"]
    unit_scale: PositiveFloat
    view3d: View3DSnapshot | None = None


class ContextUnchanged(StrictModel):
    rev: int = Field(ge=0)
    unchanged: Literal[True] = True


class ErrorDetail(StrictModel):
    code: ErrorCode
    message: str
    step: int | None = None
    rolled_back: bool = False
    hint: str | None = None
    details: dict[str, Any] | None = None


class ToolResponse(StrictModel, Generic[T]):
    ok: bool
    rev: int = Field(ge=0)
    undo: str | None = None
    data: T | None = None
    error: ErrorDetail | None = None
    ctx: ActiveContext | ContextUnchanged | None = None