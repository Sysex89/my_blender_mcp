from __future__ import annotations

from typing import Annotated, Any, Literal, Union
from pydantic import Field, model_validator
from .common import (
    ColorRGBA, FiniteFloat, MutatingArgs, NameOrRef, NonNegativeFloat,
    PositiveFloat, StrictModel, Vec2, Vec3,
)

# --- 5. mesh.create ---

class BoxSpec(StrictModel):
    primitive: Literal["box"] = "box"
    dims: Vec3 = (1.0, 1.0, 1.0)


class CylinderSpec(StrictModel):
    primitive: Literal["cylinder"] = "cylinder"
    radius: PositiveFloat = 0.5
    depth: PositiveFloat = 1.0
    segments: int = Field(default=32, ge=3, le=256)
    cap_ends: bool = True


class ConeSpec(StrictModel):
    primitive: Literal["cone"] = "cone"
    radius1: NonNegativeFloat = 0.5
    radius2: NonNegativeFloat = 0.0
    depth: PositiveFloat = 1.0
    segments: int = Field(default=32, ge=3, le=256)
    cap_ends: bool = True


class UvSphereSpec(StrictModel):
    primitive: Literal["uv_sphere"] = "uv_sphere"
    radius: PositiveFloat = 0.5
    segments: int = Field(default=32, ge=3, le=256)
    rings: int = Field(default=16, ge=3, le=128)


class IcoSphereSpec(StrictModel):
    primitive: Literal["ico_sphere"] = "ico_sphere"
    radius: PositiveFloat = 0.5
    subdivisions: int = Field(default=2, ge=1, le=5)


class GridSpec(StrictModel):
    primitive: Literal["grid"] = "grid"
    size_x: PositiveFloat = 1.0
    size_y: PositiveFloat = 1.0
    x_subdivisions: int = Field(default=1, ge=1, le=256)
    y_subdivisions: int = Field(default=1, ge=1, le=256)


class RawIndexedMeshSpec(StrictModel):
    primitive: Literal["raw_indexed"] = "raw_indexed"
    vertices: list[Vec3] = Field(min_length=3, max_length=50_000)
    faces: list[list[int]] = Field(min_length=1, max_length=50_000)
    edges: list[tuple[int, int]] = Field(default_factory=list)
    recalc_normals: bool = True


MeshSpec = Annotated[
    Union[
        BoxSpec, CylinderSpec, ConeSpec, UvSphereSpec,
        IcoSphereSpec, GridSpec, RawIndexedMeshSpec,
    ],
    Field(discriminator="primitive"),
]


class MeshCreateArgs(MutatingArgs):
    name: str = Field(min_length=1, max_length=128)
    spec: MeshSpec
    loc: Vec3 = (0.0, 0.0, 0.0)
    rot_euler_deg: Vec3 = (0.0, 0.0, 0.0)
    collection: str | None = None
    shading: Literal["flat", "smooth", "smooth_angle"] = "flat"
    smooth_angle_deg: Annotated[float, Field(gt=0.0, lt=180.0)] = 30.0


# --- 6. mesh.edit_bmesh ---

class SelectAll(StrictModel):
    kind: Literal["all"] = "all"
    domain: Literal["VERT", "EDGE", "FACE"] = "FACE"


class SelectByIndex(StrictModel):
    kind: Literal["by_index"] = "by_index"
    domain: Literal["VERT", "EDGE", "FACE"]
    indices: list[int] = Field(min_length=1, max_length=10_000)


class SelectByNormal(StrictModel):
    kind: Literal["by_normal"] = "by_normal"
    direction: Vec3
    angle_tolerance_deg: Annotated[float, Field(ge=0.0, le=180.0)] = 5.0
    space: Literal["LOCAL", "WORLD"] = "LOCAL"


class SelectByBounds(StrictModel):
    kind: Literal["by_bounds"] = "by_bounds"
    domain: Literal["VERT", "EDGE", "FACE"] = "FACE"
    min_pt: Vec3
    max_pt: Vec3
    space: Literal["LOCAL", "WORLD"] = "LOCAL"


class SelectByDihedralAngle(StrictModel):
    kind: Literal["by_dihedral_angle"] = "by_dihedral_angle"
    min_angle_deg: Annotated[float, Field(ge=0.0, le=180.0)] = 30.0
    max_angle_deg: Annotated[float, Field(ge=0.0, le=180.0)] = 180.0


class SelectBoundaryEdges(StrictModel):
    kind: Literal["by_boundary"] = "by_boundary"


class SelectBySharpOrSeam(StrictModel):
    kind: Literal["by_edge_flag"] = "by_edge_flag"
    flag: Literal["sharp", "seam"]


ElementSelector = Annotated[
    Union[
        SelectAll, SelectByIndex, SelectByNormal, SelectByBounds,
        SelectByDihedralAngle, SelectBoundaryEdges, SelectBySharpOrSeam,
    ],
    Field(discriminator="kind"),
]


class BmeshExtrudeOp(StrictModel):
    op: Literal["extrude"] = "extrude"
    selector: ElementSelector
    offset: Vec3 | None = None
    along_normal: FiniteFloat | None = None


class BmeshInsetOp(StrictModel):
    op: Literal["inset"] = "inset"
    selector: ElementSelector
    thickness: PositiveFloat
    depth: FiniteFloat = 0.0
    individual: bool = False


class BmeshBevelOp(StrictModel):
    op: Literal["bevel"] = "bevel"
    selector: ElementSelector
    offset: PositiveFloat
    segments: int = Field(default=2, ge=1, le=32)
    profile: Annotated[float, Field(ge=0.0, le=1.0)] = 0.5
    clamp_overlap: bool = True
    affect: Literal["EDGES", "VERTICES"] = "EDGES"


class BmeshBisectOp(StrictModel):
    op: Literal["bisect"] = "bisect"
    plane_co: Vec3
    plane_no: Vec3
    clear_inner: bool = False
    clear_outer: bool = False
    fill: bool = True


class BmeshMergeByDistanceOp(StrictModel):
    op: Literal["merge_by_distance"] = "merge_by_distance"
    selector: ElementSelector = Field(default_factory=lambda: SelectAll(domain="VERT"))
    distance: PositiveFloat = 0.0001


class BmeshSubdivideOp(StrictModel):
    op: Literal["subdivide"] = "subdivide"
    selector: ElementSelector
    cuts: int = Field(default=1, ge=1, le=16)
    smoothness: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0


class BmeshTransformElementsOp(StrictModel):
    op: Literal["transform_elements"] = "transform_elements"
    selector: ElementSelector
    translate: Vec3 = (0.0, 0.0, 0.0)
    rot_euler_deg: Vec3 = (0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)
    pivot: Literal["median", "origin"] = "median"


class BmeshEdgeFlagOp(StrictModel):
    op: Literal["set_edge_flags"] = "set_edge_flags"
    selector: ElementSelector
    seam: bool | None = None
    sharp: bool | None = None
    bevel_weight: Annotated[float, Field(ge=0.0, le=1.0)] | None = None
    crease: Annotated[float, Field(ge=0.0, le=1.0)] | None = None


class BmeshCleanupOp(StrictModel):
    op: Literal["cleanup"] = "cleanup"
    recalc_normals: bool = True
    delete_loose: bool = True
    dissolve_degenerate_dist: NonNegativeFloat = 0.0001
    triangulate_ngons: bool = False


BmeshOp = Annotated[
    Union[
        BmeshExtrudeOp, BmeshInsetOp, BmeshBevelOp, BmeshBisectOp,
        BmeshMergeByDistanceOp, BmeshSubdivideOp, BmeshTransformElementsOp,
        BmeshEdgeFlagOp, BmeshCleanupOp,
    ],
    Field(discriminator="op"),
]


class MeshEditBmeshArgs(MutatingArgs):
    target: NameOrRef
    ops: list[BmeshOp] = Field(min_length=1, max_length=32)
    require_applied_scale: bool = True


# --- 7. modifier.configure ---

class BevelModConfig(StrictModel):
    type: Literal["BEVEL"] = "BEVEL"
    width: PositiveFloat = 0.002
    segments: int = Field(default=3, ge=1, le=32)
    limit_method: Literal["NONE", "ANGLE", "WEIGHT", "VGROUP"] = "ANGLE"
    angle_limit_deg: Annotated[float, Field(gt=0.0, lt=180.0)] = 30.0
    clamp_overlap: bool = True
    harden_normals: bool = False


class BooleanModConfig(StrictModel):
    type: Literal["BOOLEAN"] = "BOOLEAN"
    operation: Literal["DIFFERENCE", "UNION", "INTERSECT"]
    operand_object: NameOrRef
    solver: Literal["EXACT", "FAST", "MANIFOLD"] = "EXACT"
    hide_operand: bool = True


class SolidifyModConfig(StrictModel):
    type: Literal["SOLIDIFY"] = "SOLIDIFY"
    thickness: FiniteFloat = 0.005
    offset: Annotated[float, Field(ge=-1.0, le=1.0)] = -1.0
    use_even_offset: bool = True


class SubsurfModConfig(StrictModel):
    type: Literal["SUBSURF"] = "SUBSURF"
    levels: int = Field(default=2, ge=0, le=4)
    render_levels: int = Field(default=2, ge=0, le=5)
    subdivision_type: Literal["CATMULL_CLARK", "SIMPLE"] = "CATMULL_CLARK"


class ArrayModConfig(StrictModel):
    type: Literal["ARRAY"] = "ARRAY"
    count: int = Field(default=2, ge=1, le=256)
    relative_offset: Vec3 | None = (1.0, 0.0, 0.0)
    constant_offset: Vec3 | None = None
    use_merge_vertices: bool = False


class MirrorModConfig(StrictModel):
    type: Literal["MIRROR"] = "MIRROR"
    use_axis: tuple[bool, bool, bool] = (True, False, False)
    use_clip: bool = True
    mirror_object: NameOrRef | None = None


class WeightedNormalModConfig(StrictModel):
    type: Literal["WEIGHTED_NORMAL"] = "WEIGHTED_NORMAL"
    keep_sharp: bool = True
    weight: int = Field(default=50, ge=1, le=100)


class RemeshModConfig(StrictModel):
    type: Literal["REMESH"] = "REMESH"
    mode: Literal["VOXEL", "SHARP", "SMOOTH", "BLOCKS"] = "VOXEL"
    voxel_size: PositiveFloat = 0.02


class GeoNodesModConfig(StrictModel):
    type: Literal["NODES"] = "NODES"
    node_group: NameOrRef
    # Logical input names resolved via compat.py (handles 4.x Socket_N and 5.2+ RNA props)
    inputs: dict[str, int | float | bool | str | Vec3 | ColorRGBA] = Field(default_factory=dict)


ModifierConfig = Annotated[
    Union[
        BevelModConfig, BooleanModConfig, SolidifyModConfig, SubsurfModConfig,
        ArrayModConfig, MirrorModConfig, WeightedNormalModConfig, RemeshModConfig,
        GeoNodesModConfig,
    ],
    Field(discriminator="type"),
]


class ModifierConfigureArgs(MutatingArgs):
    target: NameOrRef
    action: Literal["upsert", "remove", "apply", "reorder"] = "upsert"
    name: str | None = Field(default=None, min_length=1, max_length=64)
    config: ModifierConfig | None = None
    index: int | None = Field(default=None, ge=0, description="Target stack position for reorder.")

    @model_validator(mode="after")
    def _validate_action_fields(self) -> ModifierConfigureArgs:
        if self.action == "upsert" and self.config is None:
            raise ValueError("config is required when action='upsert'")
        if self.action in ("remove", "apply", "reorder") and self.name is None:
            raise ValueError(f"name is required when action='{self.action}'")
        return self


# --- 8. nodegraph.build ---

class NodeInterfaceSocket(StrictModel):
    name: str = Field(min_length=1, max_length=64)
    in_out: Literal["INPUT", "OUTPUT"]
    socket_type: Literal[
        "NodeSocketGeometry", "NodeSocketFloat", "NodeSocketInt",
        "NodeSocketBool", "NodeSocketVector", "NodeSocketColor",
        "NodeSocketObject", "NodeSocketMaterial", "NodeSocketCollection",
    ]
    default_value: Any | None = None
    min_value: FiniteFloat | None = None
    max_value: FiniteFloat | None = None


class NodeSpec(StrictModel):
    id: str = Field(min_length=1, max_length=64, description="Local alias within this graph.")
    # Blender bl_idname or canonical alias absorbed by compat.py (e.g. "principled_bsdf")
    node_type: str = Field(min_length=1, max_length=80)
    label: str | None = None
    location: Vec2 | None = None
    props: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, Any] = Field(
        default_factory=dict,
        description="Socket defaults keyed by logical name (compat.py maps 4.x/5.x names).",
    )


class NodeLinkSpec(StrictModel):
    from_node: str = Field(min_length=1, max_length=64)
    from_socket: str | int
    to_node: str = Field(min_length=1, max_length=64)
    to_socket: str | int


class NodeGraphBuildArgs(MutatingArgs):
    domain: Literal["shader", "world", "geometry", "compositor"]
    target_name: NameOrRef = Field(description="Material, World, NodeGroup, or Scene name.")
    mode: Literal["replace", "patch"] = "replace"
    create_if_missing: bool = True
    interface_sockets: list[NodeInterfaceSocket] = Field(default_factory=list)
    nodes: list[NodeSpec] = Field(min_length=1, max_length=128)
    links: list[NodeLinkSpec] = Field(default_factory=list, max_length=256)
    assign_to_objects: list[NameOrRef] = Field(default_factory=list)


# --- 9. uv.operate ---

class UvOperateArgs(MutatingArgs):
    targets: list[NameOrRef] = Field(min_length=1, max_length=32)
    op: Literal[
        "smart_project",
        "unwrap_angle_based",
        "unwrap_conformal",
        "pack_islands",
        "auto_seams_by_angle",
        "clear_seams",
    ]
    uv_layer: str = "UVMap"
    angle_limit_deg: Annotated[float, Field(gt=0.0, le=89.0)] = 66.0
    island_margin: Annotated[float, Field(ge=0.0, le=0.25)] = 0.01
    rotate_islands: bool = True
    require_applied_scale: bool = True