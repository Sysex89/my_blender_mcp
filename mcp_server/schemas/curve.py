from __future__ import annotations

from typing import Annotated, Literal, Union
from pydantic import Field, model_validator
from .common import (
    FiniteFloat, MutatingArgs, NameOrRef, NonNegativeFloat,
    PositiveFloat, StrictModel, Vec3,
)

HandleType = Literal["FREE", "VECTOR", "ALIGNED", "AUTO"]


class BezierPointSpec(StrictModel):
    co: Vec3
    handle_left_type: HandleType = "AUTO"
    handle_right_type: HandleType = "AUTO"
    handle_left: Vec3 | None = Field(
        default=None,
        description="Explicit local-space left handle; required for FREE/ALIGNED precision.",
    )
    handle_right: Vec3 | None = Field(
        default=None,
        description="Explicit local-space right handle; required for FREE/ALIGNED precision.",
    )
    radius: PositiveFloat = 1.0
    tilt_deg: FiniteFloat = 0.0


class ControlPointSpec(StrictModel):
    co: Vec3
    weight: PositiveFloat = 1.0
    radius: PositiveFloat = 1.0
    tilt_deg: FiniteFloat = 0.0


class BezierSplineSpec(StrictModel):
    spline_type: Literal["BEZIER"] = "BEZIER"
    points: list[BezierPointSpec] = Field(min_length=2, max_length=4096)
    cyclic: bool = False
    resolution_u: int = Field(default=12, ge=1, le=64)


class NurbsSplineSpec(StrictModel):
    spline_type: Literal["NURBS"] = "NURBS"
    points: list[ControlPointSpec] = Field(min_length=2, max_length=4096)
    cyclic: bool = False
    order_u: int = Field(default=4, ge=2, le=6)
    use_endpoint_u: bool = True
    resolution_u: int = Field(default=12, ge=1, le=64)


class PolySplineSpec(StrictModel):
    spline_type: Literal["POLY"] = "POLY"
    points: list[ControlPointSpec] = Field(min_length=2, max_length=4096)
    cyclic: bool = False


SplineSpec = Annotated[
    Union[BezierSplineSpec, NurbsSplineSpec, PolySplineSpec],
    Field(discriminator="spline_type"),
]


class CurveGeometrySettings(StrictModel):
    dimensions: Literal["2D", "3D"] = "3D"
    resolution_u: int = Field(default=12, ge=1, le=64)
    extrude: NonNegativeFloat = 0.0
    bevel_depth: NonNegativeFloat = 0.0
    bevel_resolution: int = Field(default=4, ge=0, le=32)
    bevel_object: NameOrRef | None = None
    taper_object: NameOrRef | None = None
    use_fill_caps: bool = False
    fill_mode: Literal["FULL", "BACK", "FRONT", "HALF", "NONE", "BOTH"] | None = None
    twist_mode: Literal["MINIMUM", "TANGENT", "Z_UP"] = "MINIMUM"

    @model_validator(mode="after")
    def _validate_fill_mode(self) -> CurveGeometrySettings:
        if self.dimensions == "2D":
            mode = self.fill_mode or "NONE"
            valid = ("NONE", "BACK", "FRONT", "BOTH")
        else:
            mode = self.fill_mode or "FULL"
            valid = ("FULL", "BACK", "FRONT", "HALF")
        if mode not in valid:
            raise ValueError(f"fill_mode='{mode}' is invalid for {self.dimensions} curve; expected one of {valid}")
        if self.fill_mode != mode:
            object.__setattr__(self, "fill_mode", mode)
        return self


class CurveManageArgs(MutatingArgs):
    action: Literal[
        "create",
        "replace_splines",
        "append_splines",
        "configure_geometry",
        "convert_to_mesh",
    ]
    target: NameOrRef = Field(description="New object name for 'create', existing curve otherwise.")
    splines: list[SplineSpec] | None = Field(default=None, min_length=1, max_length=64)
    geometry: CurveGeometrySettings | None = None
    loc: Vec3 = (0.0, 0.0, 0.0)
    rot_euler_deg: Vec3 = (0.0, 0.0, 0.0)
    collection: str | None = None
    # convert_to_mesh options
    mesh_name: str | None = Field(default=None, min_length=1, max_length=128)
    keep_original: bool = True

    @model_validator(mode="after")
    def _validate_action_fields(self) -> CurveManageArgs:
        if self.action in ("create", "replace_splines", "append_splines") and not self.splines:
            raise ValueError(f"splines is required when action='{self.action}'")
        if self.action == "configure_geometry" and self.geometry is None:
            raise ValueError("geometry is required when action='configure_geometry'")
        return self