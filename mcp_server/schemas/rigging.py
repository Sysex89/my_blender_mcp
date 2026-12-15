from __future__ import annotations

from typing import Annotated, Literal, Union
from pydantic import Field, model_validator
from .common import (
    FiniteFloat, MutatingArgs, NameOrRef, PositiveFloat,
    QuatWXYZ, StrictModel, Vec3,
)

# --- Phase 1: Rest-pose edit_bones operations (single Edit Mode pass) ---

class AddBoneOp(StrictModel):
    op: Literal["add_bone"] = "add_bone"
    name: str = Field(min_length=1, max_length=64)
    head: Vec3
    tail: Vec3
    roll_deg: FiniteFloat = 0.0
    parent: str | None = Field(default=None, min_length=1, max_length=64)
    use_connect: bool = False
    use_deform: bool = True
    bone_collection: str | None = Field(default=None, min_length=1, max_length=64)

    @model_validator(mode="after")
    def _check_nonzero_length(self) -> AddBoneOp:
        if self.head == self.tail:
            raise ValueError("Bone head and tail cannot be identical (zero-length bones are deleted by Blender)")
        return self


class UpdateBoneOp(StrictModel):
    op: Literal["update_bone"] = "update_bone"
    name: str = Field(min_length=1, max_length=64)
    head: Vec3 | None = None
    tail: Vec3 | None = None
    roll_deg: FiniteFloat | None = None
    align_roll: Literal["GLOBAL_POS_X", "GLOBAL_POS_Y", "GLOBAL_POS_Z", "GLOBAL_NEG_X", "GLOBAL_NEG_Y", "GLOBAL_NEG_Z"] | None = None
    use_deform: bool | None = None
    bone_collection: str | None = None


class ReparentBoneOp(StrictModel):
    op: Literal["reparent_bone"] = "reparent_bone"
    name: str = Field(min_length=1, max_length=64)
    parent: str | None = Field(default=None, description="Null clears parent.")
    use_connect: bool = False


class DeleteBoneOp(StrictModel):
    op: Literal["delete_bone"] = "delete_bone"
    names: list[str] = Field(min_length=1, max_length=128)


class SymmetrizeBonesOp(StrictModel):
    op: Literal["symmetrize"] = "symmetrize"
    direction: Literal["POSITIVE_X", "NEGATIVE_X"] = "NEGATIVE_X"


EditBoneOp = Annotated[
    Union[AddBoneOp, UpdateBoneOp, ReparentBoneOp, DeleteBoneOp, SymmetrizeBonesOp],
    Field(discriminator="op"),
]

# --- Phase 2: Pose-bone operations (Object Mode, no mode switch) ---

class SetPoseBoneOp(StrictModel):
    op: Literal["set_pose"] = "set_pose"
    bone: str = Field(min_length=1, max_length=64)
    rotation_mode: Literal["QUATERNION", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"] | None = None
    loc: Vec3 | None = None
    rot_euler_deg: Vec3 | None = None
    rot_quat: QuatWXYZ | None = None
    scale: Vec3 | None = None


class ClearPoseOp(StrictModel):
    op: Literal["clear_pose"] = "clear_pose"
    bones: list[str] | None = Field(default=None, description="Null resets all pose bones.")


class AddBoneConstraintOp(StrictModel):
    op: Literal["add_constraint"] = "add_constraint"
    bone: str = Field(min_length=1, max_length=64)
    name: str | None = Field(default=None, min_length=1, max_length=64)
    constraint_type: Literal[
        "IK",
        "COPY_LOCATION",
        "COPY_ROTATION",
        "COPY_TRANSFORMS",
        "DAMPED_TRACK",
        "TRACK_TO",
        "LIMIT_ROTATION",
        "LIMIT_LOCATION",
    ]
    target_object: NameOrRef | None = None
    subtarget_bone: str | None = None
    influence: Annotated[float, Field(ge=0.0, le=1.0)] = 1.0
    # IK-specific options
    chain_count: int = Field(default=2, ge=0, le=64)
    pole_target: NameOrRef | None = None
    pole_subtarget: str | None = None
    pole_angle_deg: FiniteFloat = 0.0
    # Limit constraint bounds (degrees for rotation, meters for location)
    limit_min: Vec3 | None = None
    limit_max: Vec3 | None = None
    owner_space: Literal["WORLD", "POSE", "LOCAL"] = "LOCAL"


class RemoveBoneConstraintOp(StrictModel):
    op: Literal["remove_constraint"] = "remove_constraint"
    bone: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=64)


PoseBoneOp = Annotated[
    Union[SetPoseBoneOp, ClearPoseOp, AddBoneConstraintOp, RemoveBoneConstraintOp],
    Field(discriminator="op"),
]

# --- Phase 3: Mesh binding ---

class BindMeshOp(StrictModel):
    mesh_object: NameOrRef
    mode: Literal["ARMATURE_AUTO", "ARMATURE_ENVELOPE", "ARMATURE_NAME", "BONE"] = "ARMATURE_AUTO"
    parent_bone: str | None = Field(
        default=None,
        description="Required when mode='BONE' for rigid attachment without deformation.",
    )

    @model_validator(mode="after")
    def _validate_bone_parent(self) -> BindMeshOp:
        if self.mode == "BONE" and not self.parent_bone:
            raise ValueError("parent_bone is required when mode='BONE'")
        return self


class ArmatureEditArgs(MutatingArgs):
    target: NameOrRef
    create_if_missing: bool = False
    loc: Vec3 = (0.0, 0.0, 0.0)
    rot_euler_deg: Vec3 = (0.0, 0.0, 0.0)
    collection: str | None = None
    show_in_front: bool | None = None
    display_type: Literal["OCTAHEDRAL", "STICK", "BBONE", "ENVELOPE", "WIRE"] | None = None
    edit_ops: list[EditBoneOp] = Field(default_factory=list, max_length=128)
    pose_ops: list[PoseBoneOp] = Field(default_factory=list, max_length=128)
    bind_ops: list[BindMeshOp] = Field(default_factory=list, max_length=32)

    @model_validator(mode="after")
    def _require_work(self) -> ArmatureEditArgs:
        if not self.create_if_missing and not (self.edit_ops or self.pose_ops or self.bind_ops):
            raise ValueError("Provide at least one edit_op, pose_op, bind_op, or create_if_missing=True")
        return self