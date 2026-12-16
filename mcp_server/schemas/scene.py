from __future__ import annotations

from typing import Annotated, Literal, Union
from pydantic import Field, StringConstraints
from .common import (
    ColorRGB, FiniteFloat, MutatingArgs, NameOrRef, NonNegativeFloat,
    PositiveFloat, StrictModel, Vec2, Vec3,
)

# --- 1. scene.inspect ---

class SceneInspectArgs(StrictModel):
    scope: Literal[
        "scene_tree",
        "object_detail",
        "materials",
        "node_graph",
        "node_catalog",
        "collections",
        "render_settings",
        "undo_stack",
        "armature_detail",
        "animation_detail",
        "blend_audit",
    ] = "scene_tree"
    target: Annotated[str, StringConstraints(min_length=1, max_length=512, strip_whitespace=True)] | None = Field(
        default=None,
        description="Required for object_detail, node_graph, armature_detail, or animation_detail; optional blend path for blend_audit.",
    )
    node_domain: Literal["shader", "world", "geometry", "compositor"] | None = None
    object_types: list[Literal[
        "MESH", "CURVE", "EMPTY", "LIGHT", "CAMERA", "ARMATURE", "VOLUME"
    ]] | None = None
    collection: str | None = None
    include_evaluated_stats: bool = False
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0)


# --- 2. object.manage ---

class TransformAction(StrictModel):
    action: Literal["transform"] = "transform"
    targets: list[NameOrRef] = Field(min_length=1, max_length=64)
    loc: Vec3 | None = None
    rot_euler_deg: Vec3 | None = None
    scale: Vec3 | None = None
    relative: bool = False
    apply_loc: bool = False
    apply_rot: bool = False
    apply_scale: bool = False


class ParentAction(StrictModel):
    action: Literal["parent"] = "parent"
    children: list[NameOrRef] = Field(min_length=1, max_length=64)
    parent: NameOrRef | None = Field(default=None, description="Null clears parent.")
    keep_transform: bool = True


class CollectionLinkAction(StrictModel):
    action: Literal["collection_link"] = "collection_link"
    targets: list[NameOrRef] = Field(min_length=1, max_length=64)
    collection: str = Field(min_length=1, max_length=128)
    create_if_missing: bool = True
    move: bool = Field(default=True, description="Unlink from previous collections.")


class DuplicateAction(StrictModel):
    action: Literal["duplicate"] = "duplicate"
    target: NameOrRef
    new_name: str | None = Field(default=None, min_length=1, max_length=128)
    linked_data: bool = False
    offset: Vec3 = (0.0, 0.0, 0.0)


class DeleteAction(StrictModel):
    action: Literal["delete"] = "delete"
    targets: list[NameOrRef] = Field(min_length=1, max_length=64)
    purge_orphan_data: bool = True


class SetShadingAction(StrictModel):
    action: Literal["set_shading"] = "set_shading"
    targets: list[NameOrRef] = Field(min_length=1, max_length=64)
    mode: Literal["flat", "smooth", "smooth_angle"]
    angle_deg: Annotated[float, Field(gt=0.0, lt=180.0)] = 30.0


class SetOriginAction(StrictModel):
    action: Literal["set_origin"] = "set_origin"
    targets: list[NameOrRef] = Field(min_length=1, max_length=64)
    mode: Literal["geometry", "bounds_center", "bounds_bottom_center", "cursor", "world"]


class AssignMaterialAction(StrictModel):
    action: Literal["assign_material"] = "assign_material"
    targets: list[NameOrRef] = Field(min_length=1, max_length=64)
    material: NameOrRef
    slot_index: int | None = Field(default=None, ge=0, le=64)


class SetVisibilityAction(StrictModel):
    action: Literal["set_visibility"] = "set_visibility"
    targets: list[NameOrRef] = Field(min_length=1, max_length=64)
    viewport: bool | None = None
    render: bool | None = None
    display_type: Literal["TEXTURED", "SOLID", "WIRE", "BOUNDS"] | None = None


class RenameAction(StrictModel):
    action: Literal["rename"] = "rename"
    target: NameOrRef
    new_name: str = Field(min_length=1, max_length=128)


class CreateCameraAction(StrictModel):
    action: Literal["create_camera"] = "create_camera"
    name: str = Field(min_length=1, max_length=128)
    loc: Vec3 = (0.0, -5.0, 2.0)
    rot_euler_deg: Vec3 | None = None
    look_at: Vec3 | None = Field(
        default=None,
        description="Orients camera -Z toward this world point (overrides rot_euler_deg).",
    )
    camera_type: Literal["PERSP", "ORTHO"] = "PERSP"
    lens_mm: Annotated[float, Field(ge=1.0, le=5000.0)] = 50.0
    ortho_scale: PositiveFloat = 6.0
    sensor_width_mm: Annotated[float, Field(ge=1.0, le=200.0)] = 36.0
    clip_start: PositiveFloat = 0.1
    clip_end: PositiveFloat = 1000.0
    dof_target: NameOrRef | None = None
    dof_distance: PositiveFloat | None = None
    dof_fstop: Annotated[float, Field(ge=0.1, le=128.0)] = 2.8
    set_active: bool = True
    collection: str | None = None


class ConfigureCameraAction(StrictModel):
    action: Literal["configure_camera"] = "configure_camera"
    target: NameOrRef
    camera_type: Literal["PERSP", "ORTHO"] | None = None
    lens_mm: Annotated[float, Field(ge=1.0, le=5000.0)] | None = None
    ortho_scale: PositiveFloat | None = None
    sensor_width_mm: Annotated[float, Field(ge=1.0, le=200.0)] | None = None
    shift: Vec2 | None = None
    clip_start: PositiveFloat | None = None
    clip_end: PositiveFloat | None = None
    dof_enabled: bool | None = None
    dof_target: NameOrRef | None = None
    dof_distance: PositiveFloat | None = None
    dof_fstop: Annotated[float, Field(ge=0.1, le=128.0)] | None = None
    look_at: Vec3 | None = None
    set_active: bool | None = None


class CreateLightAction(StrictModel):
    action: Literal["create_light"] = "create_light"
    name: str = Field(min_length=1, max_length=128)
    light_type: Literal["POINT", "SUN", "SPOT", "AREA"] = "AREA"
    loc: Vec3 = (2.0, -2.0, 4.0)
    rot_euler_deg: Vec3 | None = None
    look_at: Vec3 | None = None
    energy: NonNegativeFloat = 100.0
    color: ColorRGB = (1.0, 1.0, 1.0)
    size: PositiveFloat = 1.0
    spot_size_deg: Annotated[float, Field(gt=1.0, lt=180.0)] = 45.0
    collection: str | None = None


class CreateEmptyAction(StrictModel):
    action: Literal["create_empty"] = "create_empty"
    name: str = Field(min_length=1, max_length=128)
    display_type: Literal["PLAIN_AXES", "ARROWS", "CUBE", "SPHERE", "CIRCLE"] = "PLAIN_AXES"
    display_size: PositiveFloat = 0.5
    loc: Vec3 = (0.0, 0.0, 0.0)
    rot_euler_deg: Vec3 = (0.0, 0.0, 0.0)
    collection: str | None = None


ObjectAction = Annotated[
    Union[
        TransformAction,
        ParentAction,
        CollectionLinkAction,
        DuplicateAction,
        DeleteAction,
        SetShadingAction,
        SetOriginAction,
        AssignMaterialAction,
        SetVisibilityAction,
        RenameAction,
        CreateCameraAction,
        ConfigureCameraAction,
        CreateLightAction,
        CreateEmptyAction,
    ],
    Field(discriminator="action"),
]


class ObjectManageArgs(MutatingArgs):
    command: ObjectAction


# --- 3. history.undo ---

class HistoryUndoArgs(StrictModel):
    action: Literal["undo", "redo", "inspect_stack"]
    steps: int = Field(default=1, ge=1, le=20)
    allow_user_steps: bool = Field(
        default=False,
        description="Blocked unless server policy permits undoing non-agent entries.",
    )
    expected_rev: int | None = Field(
        default=None,
        ge=0,
        description="Optimistic concurrency check against active_context.rev.",
    )


# --- 4. io.transfer ---

class IoTransferArgs(MutatingArgs):
    direction: Literal["import", "export", "save_blend"]
    format: Literal["glb", "gltf", "fbx", "obj", "stl", "usd", "blend"]
    path: str = Field(min_length=1, max_length=512, description="Relative to allowed workspace root.")
    targets: list[NameOrRef] | None = Field(
        default=None,
        description="For export: null exports entire scene; list exports only named objects.",
    )
    apply_modifiers: bool = True
    up_axis: Literal["Y", "Z"] = "Z"
    scale: PositiveFloat = 1.0