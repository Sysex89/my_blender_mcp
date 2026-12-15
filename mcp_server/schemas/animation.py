from __future__ import annotations

from typing import Annotated, Literal, Union
from pydantic import Field, model_validator
from .common import (
    ColorRGB, FiniteFloat, MutatingArgs, NameOrRef,
    PositiveFloat, QuatWXYZ, StrictModel, Vec2, Vec3,
)

# Property arity table used by validation below
_PROP_ARITY: dict[str, int] = {
    # Object datablock
    "loc": 3,
    "rot_euler_deg": 3,
    "rot_quat": 4,
    "scale": 3,
    "hide_viewport": 1,
    "hide_render": 1,
    # Camera datablock (obj.data)
    "camera_lens_mm": 1,
    "camera_ortho_scale": 1,
    "camera_dof_dist": 1,
    "camera_dof_fstop": 1,
    "camera_shift": 2,
    # Light datablock (obj.data)
    "light_energy": 1,
    "light_color": 3,
    # Pose bone (requires subtarget="<bone_name>")
    "pose_loc": 3,
    "pose_rot_euler_deg": 3,
    "pose_rot_quat": 4,
    "pose_scale": 3,
    # Scalar named targets (requires subtarget)
    "shape_key": 1,       # subtarget="<key_name>"
    "modifier_prop": 1,   # subtarget="<modifier_name>:<prop_or_socket>"
    "shader_input": 1,    # subtarget="<node_name>:<socket_name>"
}

CanonicalAnimProp = Literal[
    "loc",
    "rot_euler_deg",
    "rot_quat",
    "scale",
    "hide_viewport",
    "hide_render",
    "camera_lens_mm",
    "camera_ortho_scale",
    "camera_dof_dist",
    "camera_dof_fstop",
    "camera_shift",
    "light_energy",
    "light_color",
    "pose_loc",
    "pose_rot_euler_deg",
    "pose_rot_quat",
    "pose_scale",
    "shape_key",
    "modifier_prop",
    "shader_input",
]

_NEEDS_SUBTARGET = {
    "pose_loc", "pose_rot_euler_deg", "pose_rot_quat", "pose_scale",
    "shape_key", "modifier_prop", "shader_input",
}

KeyframeValue = Union[FiniteFloat, bool, Vec2, Vec3, ColorRGB, QuatWXYZ]


class KeyframePoint(StrictModel):
    frame: FiniteFloat
    value: KeyframeValue
    interpolation: Literal["BEZIER", "LINEAR", "CONSTANT"] = "BEZIER"
    easing: Literal["AUTO", "EASE_IN", "EASE_OUT", "EASE_IN_OUT"] = "AUTO"
    handle_type: Literal["AUTO_CLAMPED", "AUTO", "VECTOR", "FREE", "ALIGNED"] = "AUTO_CLAMPED"


class KeyframeTrack(StrictModel):
    target: NameOrRef = Field(description="Object name (or Material name for shader_input).")
    prop: CanonicalAnimProp
    subtarget: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Bone name, shape key name, or 'owner:socket' identifier.",
    )
    action_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Reuse or create this Action; null uses the datablock's active Action.",
    )
    slot_name: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Blender 4.4+/5.x Action Slot name (ignored gracefully on 4.2 LTS).",
    )
    points: list[KeyframePoint] = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def _validate_arity_and_subtarget(self) -> KeyframeTrack:
        if self.prop in _NEEDS_SUBTARGET and not self.subtarget:
            raise ValueError(f"subtarget is required for prop='{self.prop}'")
        expected = _PROP_ARITY[self.prop]
        for pt in self.points:
            actual = len(pt.value) if isinstance(pt.value, tuple) else 1
            if actual != expected:
                raise ValueError(
                    f"prop='{self.prop}' expects arity {expected}, got {actual} at frame {pt.frame}"
                )
        return self


class SetKeyframesAction(StrictModel):
    action: Literal["set_keyframes"] = "set_keyframes"
    tracks: list[KeyframeTrack] = Field(min_length=1, max_length=32)


class DeleteKeyframesAction(StrictModel):
    action: Literal["delete_keyframes"] = "delete_keyframes"
    target: NameOrRef
    prop: CanonicalAnimProp | None = Field(default=None, description="Null clears all props on target.")
    subtarget: str | None = None
    frames: list[FiniteFloat] | None = Field(
        default=None,
        description="Null removes the entire F-curve track.",
    )


class AssignActionAction(StrictModel):
    action: Literal["assign_action"] = "assign_action"
    target: NameOrRef
    datablock: Literal["object", "data", "material"] = "object"
    action_name: str | None = Field(default=None, description="Null unassigns active action.")
    slot_name: str | None = None
    create_if_missing: bool = True


class ConfigureTimelineAction(StrictModel):
    action: Literal["configure_timeline"] = "configure_timeline"
    frame_start: int | None = None
    frame_end: int | None = None
    frame_current: int | None = None
    fps: PositiveFloat | None = None

    @model_validator(mode="after")
    def _validate_range(self) -> ConfigureTimelineAction:
        if (
            self.frame_start is not None
            and self.frame_end is not None
            and self.frame_end < self.frame_start
        ):
            raise ValueError("frame_end must be greater than or equal to frame_start")
        return self


AnimAction = Annotated[
    Union[
        SetKeyframesAction,
        DeleteKeyframesAction,
        AssignActionAction,
        ConfigureTimelineAction,
    ],
    Field(discriminator="action"),
]


class AnimKeyframeArgs(MutatingArgs):
    command: AnimAction