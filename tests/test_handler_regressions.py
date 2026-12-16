from __future__ import annotations

import math
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from mcp_server.schemas.curve import CurveGeometrySettings


class _Vec:
    def __init__(self, seq: Any = (0.0, 0.0, 0.0)) -> None:
        vals = list(seq)
        self.x = float(vals[0]) if len(vals) > 0 else 0.0
        self.y = float(vals[1]) if len(vals) > 1 else 0.0
        self.z = float(vals[2]) if len(vals) > 2 else 0.0

    def __iter__(self):
        return iter((self.x, self.y, self.z))

    def __len__(self) -> int:
        return 3

    def __getitem__(self, idx: int) -> float:
        return (self.x, self.y, self.z)[idx]

    def __add__(self, other: _Vec) -> _Vec:
        return _Vec((self.x + other.x, self.y + other.y, self.z + other.z))

    def __sub__(self, other: _Vec) -> _Vec:
        return _Vec((self.x - other.x, self.y - other.y, self.z - other.z))

    def __mul__(self, scalar: float) -> _Vec:
        return _Vec((self.x * scalar, self.y * scalar, self.z * scalar))

    def __truediv__(self, scalar: float) -> _Vec:
        return _Vec((self.x / scalar, self.y / scalar, self.z / scalar))

    def __neg__(self) -> _Vec:
        return _Vec((-self.x, -self.y, -self.z))

    def copy(self) -> _Vec:
        return _Vec((self.x, self.y, self.z))

    def dot(self, other: _Vec) -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    @property
    def length_squared(self) -> float:
        return self.x * self.x + self.y * self.y + self.z * self.z

    @property
    def length(self) -> float:
        return math.sqrt(self.length_squared)

    def normalized(self) -> _Vec:
        l = self.length
        return _Vec((self.x / l, self.y / l, self.z / l)) if l > 1e-12 else _Vec((0.0, 0.0, 0.0))

    def normalize(self) -> None:
        n = self.normalized()
        self.x, self.y, self.z = n.x, n.y, n.z


class _Mat:
    def __init__(self, rows: list[list[float]] | None = None) -> None:
        if rows is None:
            self.rows = [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        else:
            self.rows = [list(r) for r in rows]

    @classmethod
    def Identity(cls, size: int = 4) -> _Mat:
        rows = [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]
        return cls(rows)

    @classmethod
    def Translation(cls, vec: Any) -> _Mat:
        m = cls.Identity(4)
        m.rows[0][3], m.rows[1][3], m.rows[2][3] = float(vec[0]), float(vec[1]), float(vec[2])
        return m

    @classmethod
    def Diagonal(cls, vec: Any) -> _Mat:
        vals = list(vec)
        n = len(vals)
        rows = [[float(vals[i]) if i == j else 0.0 for j in range(n)] for i in range(n)]
        return cls(rows)

    @classmethod
    def Rotation(cls, angle: float, size: int, axis: Any) -> _Mat:
        ax = _Vec(axis).normalized()
        c, s = math.cos(angle), math.sin(angle)
        t = 1.0 - c
        x, y, z = ax.x, ax.y, ax.z
        r3 = [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ]
        if size == 3:
            return cls(r3)
        return cls([r3[0] + [0.0], r3[1] + [0.0], r3[2] + [0.0], [0.0, 0.0, 0.0, 1.0]])

    def __matmul__(self, other: Any) -> Any:
        if isinstance(other, _Vec):
            if len(self.rows) == 3:
                return _Vec(
                    (
                        self.rows[0][0] * other.x + self.rows[0][1] * other.y + self.rows[0][2] * other.z,
                        self.rows[1][0] * other.x + self.rows[1][1] * other.y + self.rows[1][2] * other.z,
                        self.rows[2][0] * other.x + self.rows[2][1] * other.y + self.rows[2][2] * other.z,
                    )
                )
            return _Vec(
                (
                    self.rows[0][0] * other.x + self.rows[0][1] * other.y + self.rows[0][2] * other.z + self.rows[0][3],
                    self.rows[1][0] * other.x + self.rows[1][1] * other.y + self.rows[1][2] * other.z + self.rows[1][3],
                    self.rows[2][0] * other.x + self.rows[2][1] * other.y + self.rows[2][2] * other.z + self.rows[2][3],
                )
            )
        n = len(self.rows)
        out = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                out[i][j] = sum(self.rows[i][k] * other.rows[k][j] for k in range(n))
        return _Mat(out)

    def to_3x3(self) -> _Mat:
        return _Mat([r[:3] for r in self.rows[:3]])

    def to_4x4(self) -> _Mat:
        if len(self.rows) == 4:
            return _Mat(self.rows)
        return _Mat([self.rows[0] + [0.0], self.rows[1] + [0.0], self.rows[2] + [0.0], [0.0, 0.0, 0.0, 1.0]])

    @property
    def translation(self) -> _Vec:
        return _Vec((self.rows[0][3], self.rows[1][3], self.rows[2][3]))

    def determinant(self) -> float:
        r = self.rows
        return (
            r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
        )

    def inverted_safe(self) -> _Mat:
        # Gauss-Jordan inverse for 3x3 / 4x4
        n = len(self.rows)
        aug = [list(self.rows[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
            aug[col], aug[piv] = aug[piv], aug[col]
            div = aug[col][col]
            if abs(div) < 1e-12:
                return _Mat.Identity(n)
            aug[col] = [x / div for x in aug[col]]
            for r in range(n):
                if r != col:
                    factor = aug[r][col]
                    aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
        return _Mat([row[n:] for row in aug])

    def copy(self) -> _Mat:
        return _Mat(self.rows)


class _Euler:
    def __init__(self, angles: Any = (0.0, 0.0, 0.0), _mode: str = "XYZ") -> None:
        vals = list(angles)
        self.x = float(vals[0])
        self.y = float(vals[1])
        self.z = float(vals[2])

    def __iter__(self):
        return iter((self.x, self.y, self.z))

    def to_matrix(self) -> _Mat:
        rx = _Mat.Rotation(self.x, 3, (1, 0, 0))
        ry = _Mat.Rotation(self.y, 3, (0, 1, 0))
        rz = _Mat.Rotation(self.z, 3, (0, 0, 1))
        return rz @ ry @ rx

    def to_quaternion(self) -> _Quat:
        cy, sy = math.cos(self.z * 0.5), math.sin(self.z * 0.5)
        cp, sp = math.cos(self.y * 0.5), math.sin(self.y * 0.5)
        cr, sr = math.cos(self.x * 0.5), math.sin(self.x * 0.5)
        return _Quat(
            (
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            )
        )


class _Quat:
    def __init__(self, wxyz: Any = (1.0, 0.0, 0.0, 0.0)) -> None:
        vals = list(wxyz)
        self.w, self.x, self.y, self.z = float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])

    def to_matrix(self) -> _Mat:
        w, x, y, z = self.w, self.x, self.y, self.z
        return _Mat(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )

    def to_euler(self, _mode: str = "XYZ") -> _Euler:
        sinr_cosp = 2.0 * (self.w * self.x + self.y * self.z)
        cosr_cosp = 1.0 - 2.0 * (self.x * self.x + self.y * self.y)
        roll = math.atan2(sinr_cosp, cosr_cosp)
        sinp = max(-1.0, min(1.0, 2.0 * (self.w * self.y - self.z * self.x)))
        pitch = math.asin(sinp)
        siny_cosp = 2.0 * (self.w * self.z + self.x * self.y)
        cosy_cosp = 1.0 - 2.0 * (self.y * self.y + self.z * self.z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        return _Euler((roll, pitch, yaw))

    def to_axis_angle(self) -> tuple[_Vec, float]:
        angle = 2.0 * math.acos(max(-1.0, min(1.0, self.w)))
        s = math.sqrt(max(0.0, 1.0 - self.w * self.w))
        if s < 1e-8:
            return _Vec((0.0, 0.0, 1.0)), 0.0
        return _Vec((self.x / s, self.y / s, self.z / s)), angle


def _install_math_stubs(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    from tests.test_ipc_and_transactions import _install_mock_bpy

    mock_bpy = _install_mock_bpy()
    monkeypatch.setitem(sys.modules, "bpy", mock_bpy)
    monkeypatch.setitem(sys.modules, "bmesh", types.ModuleType("bmesh"))

    mu = types.ModuleType("mathutils")
    mu.Vector = _Vec  # type: ignore[attr-defined]
    mu.Matrix = _Mat  # type: ignore[attr-defined]
    mu.Euler = _Euler  # type: ignore[attr-defined]
    mu.Quaternion = _Quat  # type: ignore[attr-defined]
    mu_bvh = types.ModuleType("mathutils.bvhtree")
    mu_bvh.BVHTree = object  # type: ignore[attr-defined]
    mu_geo = types.ModuleType("mathutils.geometry")
    mu_geo.intersect_ray_tri = lambda *a, **kw: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mathutils", mu)
    monkeypatch.setitem(sys.modules, "mathutils.bvhtree", mu_bvh)
    monkeypatch.setitem(sys.modules, "mathutils.geometry", mu_geo)

    for mod_name in list(sys.modules):
        if mod_name.startswith("blender_extension"):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    return mock_bpy


def test_mesh_dedup_without_id_and_bisect_guards(monkeypatch: pytest.MonkeyPatch):
    _install_math_stubs(monkeypatch)
    from blender_extension.errors import HandlerError
    from blender_extension.handlers.mesh import _elems_to_edges, _elems_to_verts, handle_mesh_edit_bmesh

    class _Vert:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.link_edges: list[Any] = []

    class _Edge:
        def __init__(self, v0: _Vert, v1: _Vert) -> None:
            self.verts = [v0, v1]
            v0.link_edges.append(self)
            v1.link_edges.append(self)

        def other_vert(self, v: _Vert) -> _Vert:
            return self.verts[1] if v is self.verts[0] else self.verts[0]

    class _Face:
        def __init__(self, verts: list[_Vert], edges: list[_Edge]) -> None:
            self.verts = verts
            self.edges = edges

    v0, v1, v2 = _Vert(0), _Vert(1), _Vert(2)
    e0, e1, e2 = _Edge(v0, v1), _Edge(v1, v2), _Edge(v2, v0)
    f0 = _Face([v0, v1, v2], [e0, e1, e2])
    f1 = _Face([v0, v1, v2], [e0, e1, e2])

    assert len(_elems_to_verts("FACE", [f0, f1])) == 3
    assert len(_elems_to_edges("FACE", [f0, f1])) == 3

    # Zero bisect plane_no raises ERR_VALIDATION
    import bpy, bmesh

    bpy.data.objects = types.SimpleNamespace(
        get=lambda n: types.SimpleNamespace(
            name=n,
            type="MESH",
            scale=_Vec((1.0, 1.0, 1.0)),
            matrix_world=_Mat.Identity(4),
            data=types.SimpleNamespace(update=lambda: None),
        )
    )
    bmesh.new = lambda: types.SimpleNamespace(
        from_mesh=lambda _m: None,
        verts=[],
        edges=[],
        faces=[],
        free=lambda: None,
    )
    with pytest.raises(HandlerError) as exc:
        handle_mesh_edit_bmesh(
            {
                "target": "Cube",
                "ops": [{"op": "bisect", "plane_co": [0, 0, 0], "plane_no": [0, 0, 0]}],
            }
        )
    assert exc.value.code == "ERR_VALIDATION"


def test_object_ops_apply_transform_and_set_origin_parent_scale(monkeypatch: pytest.MonkeyPatch):
    _install_math_stubs(monkeypatch)
    import bpy
    from blender_extension.errors import HandlerError
    from blender_extension.handlers.object_ops import _apply_data_transform, _set_origin_pure_data, handle_object_manage

    class _FakeMeshData:
        def __init__(self) -> None:
            self.users = 1
            self.vertices = [types.SimpleNamespace(co=_Vec((1.0, 0.0, 0.0)))]
            self.flipped = False

        def transform(self, mat: _Mat) -> None:
            for v in self.vertices:
                v.co = mat @ v.co

        def flip_normals(self) -> None:
            self.flipped = True

        def update(self) -> None:
            pass

    # 1. Quaternion rotation + negative scale apply flips normals and preserves world vertex position
    mesh_data = _FakeMeshData()
    obj = types.SimpleNamespace(
        name="QuatBox",
        type="MESH",
        data=mesh_data,
        location=_Vec((2.0, 0.0, 0.0)),
        rotation_mode="QUATERNION",
        rotation_quaternion=_Euler((0.0, 0.0, math.pi / 2.0)).to_quaternion(),
        rotation_euler=_Euler((0.0, 0.0, 0.0)),
        scale=_Vec((-1.0, 1.0, 1.0)),
    )
    _apply_data_transform(obj, apply_loc=False, apply_rot=True, apply_scale=True)
    assert obj.rotation_quaternion == (1.0, 0.0, 0.0, 0.0)
    assert tuple(obj.scale) == (1.0, 1.0, 1.0)
    assert mesh_data.flipped is True
    # Local (1,0,0) * (-1,1,1) = (-1,0,0) -> rotated +90 deg Z = (0,-1,0)
    assert math.isclose(mesh_data.vertices[0].co.x, 0.0, abs_tol=1e-6)
    assert math.isclose(mesh_data.vertices[0].co.y, -1.0, abs_tol=1e-6)

    # 2. _set_origin_pure_data uses matrix_basis (doesn't double-apply parent scale)
    m2 = _FakeMeshData()
    m2.vertices = [types.SimpleNamespace(co=_Vec((2.0, 0.0, 0.0)))]
    obj2 = types.SimpleNamespace(
        name="Child",
        type="MESH",
        data=m2,
        location=_Vec((0.0, 0.0, 0.0)),
        matrix_basis=_Mat.Identity(4),
        matrix_world=_Mat.Diagonal((10.0, 10.0, 10.0, 1.0)),  # parent has 10x scale
        bound_box=[(-1, -1, -1), (1, 1, 1)],
    )
    new_loc = _set_origin_pure_data(obj2, "geometry")
    assert math.isclose(new_loc[0], 2.0, abs_tol=1e-6)

    # 3. Parent cycle raises ERR_VALIDATION
    a = types.SimpleNamespace(name="A", parent=None, matrix_world=_Mat.Identity(4))
    b = types.SimpleNamespace(name="B", parent=a, matrix_world=_Mat.Identity(4))
    bpy.data.objects = types.SimpleNamespace(get=lambda n: {"A": a, "B": b}.get(n))
    with pytest.raises(HandlerError) as exc:
        handle_object_manage({"command": {"action": "parent", "children": ["A"], "parent": "B"}})
    assert exc.value.code == "ERR_VALIDATION"


def test_rigging_limit_rotation_and_bone_validation(monkeypatch: pytest.MonkeyPatch):
    _install_math_stubs(monkeypatch)
    from blender_extension.errors import HandlerError
    from blender_extension.handlers.rigging import _apply_edit_ops, _apply_pose_ops

    class _Con:
        use_limit_x = False
        use_limit_y = False
        use_limit_z = False
        min_x = min_y = min_z = 0.0
        max_x = max_y = max_z = 0.0
        influence = 1.0
        owner_space = "LOCAL"
        name = "LimitRot"

    con = _Con()

    class _PB:
        name = "Bone"
        rotation_mode = "AXIS_ANGLE"
        rotation_euler = _Euler((0.0, 0.0, 0.0))
        constraints = types.SimpleNamespace(new=lambda type: con)

    pb = _PB()
    arm_obj = types.SimpleNamespace(
        name="Arm",
        pose=types.SimpleNamespace(bones=types.SimpleNamespace(get=lambda n: pb if n == "Bone" else None)),
    )

    _apply_pose_ops(
        arm_obj,
        [
            {"op": "set_pose", "bone": "Bone", "rot_euler_deg": [0, 0, 45]},
            {"op": "add_constraint", "bone": "Bone", "constraint_type": "LIMIT_ROTATION", "limit_min": [-10, 0, 0]},
        ],
    )
    assert pb.rotation_mode == "XYZ"
    assert con.use_limit_x is True and con.use_limit_y is True and con.use_limit_z is True
    assert math.isclose(con.min_x, math.radians(-10.0))

    # head == tail rejected in add_bone
    import bpy

    arm_obj2 = types.SimpleNamespace(
        name="Arm2",
        mode="OBJECT",
        data=types.SimpleNamespace(edit_bones={}),
        select_set=lambda _s: None,
    )
    bpy.ops.object.mode_set = staticmethod(lambda *_a, **_kw: {"FINISHED"})
    with pytest.raises(HandlerError) as exc:
        _apply_edit_ops(
            arm_obj2,
            [{"op": "add_bone", "name": "BadBone", "head": [1, 1, 1], "tail": [1, 1, 1]}],
        )
    assert exc.value.code == "ERR_VALIDATION"


def test_curve_2d_3d_fill_mode_validation(monkeypatch: pytest.MonkeyPatch):
    _install_math_stubs(monkeypatch)
    from blender_extension.errors import HandlerError
    from blender_extension.handlers.curve import _apply_geometry

    g2d = CurveGeometrySettings(dimensions="2D")
    assert g2d.fill_mode == "NONE"

    with pytest.raises(ValueError, match="fill_mode='FULL'"):
        CurveGeometrySettings(dimensions="2D", fill_mode="FULL")

    with pytest.raises(ValueError, match="fill_mode='BOTH'"):
        CurveGeometrySettings(dimensions="3D", fill_mode="BOTH")

    curve_data = types.SimpleNamespace()
    _apply_geometry(curve_data, {"dimensions": "2D", "fill_mode": None})
    assert curve_data.fill_mode == "NONE"

    with pytest.raises(HandlerError) as exc:
        _apply_geometry(curve_data, {"dimensions": "2D", "fill_mode": "FULL"})
    assert exc.value.code == "ERR_VALIDATION"


def test_modifiers_reorder_none_mod_none_and_geonodes_coercion(monkeypatch: pytest.MonkeyPatch):
    _install_math_stubs(monkeypatch)
    import bpy
    from blender_extension.errors import HandlerError
    from blender_extension.handlers.modifiers import handle_modifier_configure

    moved_to: list[int] = []
    bpy.ops.object.modifier_move_to_index = staticmethod(
        lambda *_a, modifier=None, index=0: moved_to.append(index) or {"FINISHED"}
    )
    bpy.context.temp_override = lambda **_kw: contextmanager(lambda: (yield))()

    mod_bevel = types.SimpleNamespace(name="Bevel", type="BEVEL")
    obj = types.SimpleNamespace(
        name="Box",
        type="MESH",
        data=types.SimpleNamespace(users=1, polygons=[]),
        modifiers=None,
    )
    # Hack: make list(obj.modifiers) work
    class _ModList(list):
        def get(self, name: str) -> Any:
            return next((m for m in self if m.name == name), None)

        def new(self, name: str, type: str) -> Any:
            return None

    obj.modifiers = _ModList([mod_bevel])
    bpy.data.objects = types.SimpleNamespace(get=lambda n: obj if n == "Box" else None)

    res = handle_modifier_configure({"target": "Box", "action": "reorder", "name": "Bevel", "index": None})
    assert res["stack_index"] == 0
    assert moved_to == [0]

    with pytest.raises(HandlerError) as exc_mod_none:
        handle_modifier_configure({"target": "Box", "action": "upsert", "name": "NewMod", "config": {"type": "BEVEL"}})
    assert exc_mod_none.value.code == "ERR_VALIDATION"

    # GeoNodes coercion & update_tag()
    from blender_extension.compat import coerce_socket_value, set_geonodes_modifier_input

    assert coerce_socket_value("NodeSocketFloat", "2.5") == 2.5
    assert coerce_socket_value("NodeSocketInt", "3") == 3
    assert coerce_socket_value("NodeSocketColor", [0.1, 0.2, 0.3]) == (0.1, 0.2, 0.3, 1.0)

    tagged: list[bool] = []

    class _FakeMod(dict):
        name = "GN"
        node_group = types.SimpleNamespace(
            name="Group",
            interface=types.SimpleNamespace(
                items_tree=[
                    types.SimpleNamespace(item_type="SOCKET", in_out="INPUT", name="Col", identifier="Socket_2", socket_type="NodeSocketColor")
                ]
            ),
        )
        id_data = types.SimpleNamespace(update_tag=lambda: tagged.append(True))

    gn_mod = _FakeMod()
    set_geonodes_modifier_input(gn_mod, "Col", [1.0, 0.0, 0.5])  # type: ignore[arg-type]
    assert gn_mod["Socket_2"] == (1.0, 0.0, 0.5, 1.0)
    assert tagged == [True]


def test_nodes_color_ramp_and_patch_mode(monkeypatch: pytest.MonkeyPatch):
    _install_math_stubs(monkeypatch)
    from blender_extension.errors import HandlerError
    from blender_extension.handlers.nodes import _apply_node_prop, handle_nodegraph_build

    class _Stop:
        def __init__(self, pos: float, color: tuple[float, float, float, float]) -> None:
            self._pos = pos
            self.color = color

        @property
        def position(self) -> float:
            return self._pos

        @position.setter
        def position(self, val: float) -> None:
            self._pos = val
            elems.sort(key=lambda e: e._pos)

    class _Elems(list):
        def new(self, pos: float) -> _Stop:
            s = _Stop(pos, (0.0, 0.0, 0.0, 1.0))
            self.append(s)
            self.sort(key=lambda e: e._pos)
            return s

        def remove(self, el: _Stop) -> None:
            super().remove(el)

    elems = _Elems([_Stop(0.0, (0, 0, 0, 1)), _Stop(1.0, (1, 1, 1, 1))])
    ramp_node = types.SimpleNamespace(bl_idname="ShaderNodeValToRGB", color_ramp=types.SimpleNamespace(elements=elems))

    _apply_node_prop(
        ramp_node,  # type: ignore[arg-type]
        "color_ramp_elements",
        [[0.8, [0.0, 0.0, 1.0]], [0.2, [1.0, 0.0, 0.0]], [0.5, [0.0, 1.0, 0.0, 1.0]]],
    )
    assert [(round(e.position, 2), e.color) for e in elems] == [
        (0.2, (1.0, 0.0, 0.0, 1.0)),
        (0.5, (0.0, 1.0, 0.0, 1.0)),
        (0.8, (0.0, 0.0, 1.0, 1.0)),
    ]

    # mode="patch" resolves by label alias and validates bl_idname
    import bpy

    existing = types.SimpleNamespace(
        name="ShaderNodeBsdfPrincipled",
        label="bsdf",
        bl_idname="ShaderNodeBsdfPrincipled",
        location=_Vec((0, 0, 0)),
        inputs=[],
        outputs=[],
    )
    class _NodeList(list):
        def get(self, _k: str) -> Any:
            return None

        def clear(self) -> None:
            pass

    tree = types.SimpleNamespace(
        name="ShaderTree",
        nodes=_NodeList([existing]),
        links=types.SimpleNamespace(new=lambda _a, _b: None),
    )
    mat = types.SimpleNamespace(name="Mat", node_tree=tree, use_nodes=True)
    bpy.data.materials = types.SimpleNamespace(get=lambda n: mat if n == "Mat" else None)

    with pytest.raises(HandlerError) as exc:
        handle_nodegraph_build(
            {
                "domain": "shader",
                "target_name": "Mat",
                "mode": "patch",
                "nodes": [{"id": "bsdf", "node_type": "ShaderNodeTexNoise"}],
            }
        )
    assert exc.value.code == "ERR_VALIDATION"


def test_compat_slots_collections_fbx_and_compositor(monkeypatch: pytest.MonkeyPatch):
    _install_math_stubs(monkeypatch)
    import bpy
    from blender_extension import compat
    from blender_extension.errors import HandlerError

    # 1. ensure_action_and_slot does not hijack CubeA's slot for CubeB
    class _SlotList(list):
        def new(self, id_type: str, name: str) -> Any:
            s = types.SimpleNamespace(target_id_type=id_type, name_display=name, identifier=f"{id_type[:2]}{name}")
            self.append(s)
            return s

    action = types.SimpleNamespace(name="SharedAct", slots=_SlotList())
    cube_a = types.SimpleNamespace(
        name="CubeA",
        id_type="OBJECT",
        animation_data=types.SimpleNamespace(action=action, action_slot=None),
    )
    cube_b = types.SimpleNamespace(
        name="CubeB",
        id_type="OBJECT",
        animation_data=types.SimpleNamespace(action=action, action_slot=None),
    )
    bpy.data.actions = types.SimpleNamespace(get=lambda n: action if n == "SharedAct" else None)
    _, slot_a = compat.ensure_action_and_slot(cube_a, action_name="SharedAct")
    _, slot_b = compat.ensure_action_and_slot(cube_b, action_name="SharedAct")
    assert slot_a is not slot_b
    assert slot_a.name_display == "CubeA"
    assert slot_b.name_display == "CubeB"

    # 2. ensure_collection returns root Scene Collection
    bpy.data.collections = types.SimpleNamespace(get=lambda _n: None)
    assert compat.ensure_collection("Scene Collection").name == "Scene Collection"

    # 3. resolve_io_operator checks WM_OT_fbx_import
    bpy.ops.wm = types.SimpleNamespace(fbx_import="wm_fbx")
    bpy.ops.import_scene = types.SimpleNamespace(fbx="legacy_fbx")
    assert compat.resolve_io_operator("import", "fbx") == "legacy_fbx"
    bpy.types.WM_OT_fbx_import = object
    assert compat.resolve_io_operator("import", "fbx") == "wm_fbx"

    # 4. get_or_create_node_tree raises ERR_NOT_FOUND for missing compositor scene name
    bpy.data.scenes = types.SimpleNamespace(get=lambda _n: None)
    with pytest.raises(HandlerError) as exc_comp:
        compat.get_or_create_node_tree("compositor", "NoSuchScene")
    assert exc_comp.value.code == "ERR_NOT_FOUND"

    # 5. _serialize_rna_value recurses into Matrix
    mat = _Mat.Identity(4)
    assert compat._serialize_rna_value(mat) == str(mat)  # _Mat has no __len__
    nested = [[1.0, 2.0], [3.0, 4.0]]
    assert compat._serialize_rna_value(nested) == [[1.0, 2.0], [3.0, 4.0]]


def test_spatial_containment_parity_and_uv_pack_override(monkeypatch: pytest.MonkeyPatch):
    _install_math_stubs(monkeypatch)
    import bpy
    from blender_extension.handlers.spatial import _WorldMeshSnapshot, _check_intersections
    from blender_extension.handlers.uv import handle_uv_operate

    # Minimal watertight box BVH stub for flush vs coincident containment test
    def _make_box_snap(name: str, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Any:
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        verts = [
            types.SimpleNamespace(co=_Vec((x, y, z)))
            for x in (x0, x1)
            for y in (y0, y1)
            for z in (z0, z1)
        ]
        # 6 box faces with outward normals
        faces = [
            types.SimpleNamespace(normal=_Vec((0, 0, -1)), calc_center_median=lambda: _Vec(((x0 + x1) / 2, (y0 + y1) / 2, z0))),
            types.SimpleNamespace(normal=_Vec((0, 0, 1)), calc_center_median=lambda: _Vec(((x0 + x1) / 2, (y0 + y1) / 2, z1))),
            types.SimpleNamespace(normal=_Vec((-1, 0, 0)), calc_center_median=lambda: _Vec((x0, (y0 + y1) / 2, (z0 + z1) / 2))),
            types.SimpleNamespace(normal=_Vec((1, 0, 0)), calc_center_median=lambda: _Vec((x1, (y0 + y1) / 2, (z0 + z1) / 2))),
            types.SimpleNamespace(normal=_Vec((0, -1, 0)), calc_center_median=lambda: _Vec(((x0 + x1) / 2, y0, (z0 + z1) / 2))),
            types.SimpleNamespace(normal=_Vec((0, 1, 0)), calc_center_median=lambda: _Vec(((x0 + x1) / 2, y1, (z0 + z1) / 2))),
        ]

        class _BoxBVH:
            @staticmethod
            def overlap(_other: Any) -> list[tuple[int, int]]:
                return []  # no penetrating tris, tests flush/containment

            @staticmethod
            def find_nearest(pt: _Vec) -> tuple[_Vec, _Vec, int, float]:
                cx = max(x0, min(x1, pt.x))
                cy = max(y0, min(y1, pt.y))
                cz = max(z0, min(z1, pt.z))
                inside = x0 < pt.x < x1 and y0 < pt.y < y1 and z0 < pt.z < z1
                if not inside:
                    loc = _Vec((cx, cy, cz))
                    return loc, _Vec((0, 0, 1)), 0, (pt - loc).length
                dists = [
                    (pt.x - x0, _Vec((x0, pt.y, pt.z))),
                    (x1 - pt.x, _Vec((x1, pt.y, pt.z))),
                    (pt.y - y0, _Vec((pt.x, y0, pt.z))),
                    (y1 - pt.y, _Vec((pt.x, y1, pt.z))),
                    (pt.z - z0, _Vec((pt.x, pt.y, z0))),
                    (z1 - pt.z, _Vec((pt.x, pt.y, z1))),
                ]
                d, loc = min(dists, key=lambda it: it[0])
                return loc, _Vec((0, 0, 1)), 0, d

            @staticmethod
            def ray_cast(origin: _Vec, direction: _Vec) -> tuple[_Vec | None, _Vec | None, int | None, float | None]:
                # Slab intersection for box [lo, hi]
                tmin, tmax = -1e18, 1e18
                for o, d, b0, b1 in ((origin.x, direction.x, x0, x1), (origin.y, direction.y, y0, y1), (origin.z, direction.z, z0, z1)):
                    if abs(d) < 1e-12:
                        if o < b0 or o > b1:
                            return None, None, None, None
                    else:
                        t1, t2 = (b0 - o) / d, (b1 - o) / d
                        if t1 > t2:
                            t1, t2 = t2, t1
                        tmin = max(tmin, t1)
                        tmax = min(tmax, t2)
                if tmax <= 1e-9 or tmin > tmax:
                    return None, None, None, None
                t_hit = tmin if tmin > 1e-9 else tmax
                if t_hit <= 1e-9:
                    return None, None, None, None
                hit = origin + direction * t_hit
                return hit, _Vec((0, 0, 1)), 0, t_hit

        bvh = _BoxBVH()
        tri_bm = types.SimpleNamespace(faces=[])
        return types.SimpleNamespace(
            name=name,
            aabb_min=_Vec(lo),
            aabb_max=_Vec(hi),
            is_watertight=True,
            bm=types.SimpleNamespace(verts=verts, faces=faces),
            ensure_tri_bvh=lambda: (tri_bm, bvh),
        )

    box_bottom = _make_box_snap("Bottom", (0, 0, 0), (1, 1, 1))
    box_top = _make_box_snap("Top", (0, 0, 1), (1, 1, 2))
    # Stacked flush boxes must NOT be reported as contained
    assert _check_intersections([box_bottom, box_top], 1e-4) == []

    box_dup = _make_box_snap("Dup", (0, 0, 0), (1, 1, 1))
    res_coincident = _check_intersections([box_bottom, box_dup], 1e-4)
    assert len(res_coincident) == 1
    assert res_coincident[0]["contact_type"] == "contained"

    # UV pack_islands temporarily switches area to IMAGE_EDITOR and restores
    area = types.SimpleNamespace(type="VIEW_3D", regions=[types.SimpleNamespace(type="WINDOW")])
    win = types.SimpleNamespace(screen=types.SimpleNamespace(areas=[area]), scene=bpy.context.scene, view_layer=None)
    bpy.context.window = win
    bpy.context.window_manager = types.SimpleNamespace(windows=[win])
    seen_area_types: list[str] = []

    @contextmanager
    def _temp_override(**kwargs: Any):
        if "area" in kwargs:
            seen_area_types.append(kwargs["area"].type)
        yield

    bpy.context.temp_override = _temp_override

    uv_layer = types.SimpleNamespace(name="UVMap", active_render=False)
    uv_layers = types.SimpleNamespace(get=lambda n: uv_layer, active=uv_layer)
    mesh_obj = types.SimpleNamespace(
        name="UVBox",
        type="MESH",
        mode="OBJECT",
        scale=_Vec((1, 1, 1)),
        data=types.SimpleNamespace(uv_layers=uv_layers),
        select_set=lambda _s: None,
    )
    bpy.data.objects = types.SimpleNamespace(get=lambda n: mesh_obj if n == "UVBox" else None)
    bpy.ops.mesh = types.SimpleNamespace(select_all=lambda *_a, **_kw: {"FINISHED"})

    def _op_pack(*_a: Any, **_kw: Any) -> set[str]:
        return {"FINISHED"}

    _op_pack.get_rna_type = lambda: types.SimpleNamespace(properties={"rotate": None, "margin": None})
    bpy.ops.uv = types.SimpleNamespace(
        select_all=lambda *_a, **_kw: {"FINISHED"},
        pack_islands=_op_pack,
    )

    handle_uv_operate({"op": "pack_islands", "targets": ["UVBox"]})
    assert "IMAGE_EDITOR" in seen_area_types
    assert area.type == "VIEW_3D"


def test_animation_inspect_and_io_transfer_regressions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _install_math_stubs(monkeypatch)
    import bpy
    from blender_extension.errors import HandlerError
    from blender_extension.handlers.animation import handle_anim_keyframe
    from blender_extension.handlers.inspect import handle_scene_inspect
    from blender_extension.handlers.io_transfer import _import_kwargs, handle_io_transfer

    # 1. delete_keyframes does not mutate rotation_mode and fps < 1e-4 rejected
    obj = types.SimpleNamespace(
        name="Cam",
        type="CAMERA",
        rotation_mode="QUATERNION",
        data=types.SimpleNamespace(dof=types.SimpleNamespace(use_dof=False), shape_keys=None),
        animation_data=None,
    )
    bpy.data.objects = types.SimpleNamespace(get=lambda n: obj if n == "Cam" else None)
    res_del = handle_anim_keyframe({"command": {"action": "delete_keyframes", "target": "Cam", "prop": "rot_euler_deg"}})
    assert res_del["removed_curves"] == 0
    assert obj.rotation_mode == "QUATERNION"

    with pytest.raises(HandlerError) as exc_fps:
        handle_anim_keyframe({"command": {"action": "configure_timeline", "fps": 0.0}})
    assert exc_fps.value.code == "ERR_VALIDATION"

    # 2. render_settings handles BLENDER_WORKBENCH without sc.cycles
    bpy.context.scene = types.SimpleNamespace(
        render=types.SimpleNamespace(engine="BLENDER_WORKBENCH", resolution_x=640, resolution_y=480, resolution_percentage=100),
        camera=None,
    )
    rs = handle_scene_inspect({"scope": "render_settings"})
    assert rs["engine"] == "BLENDER_WORKBENCH"
    assert rs["samples"] is None

    # 3. io_transfer rejects empty targets=[] and sets use_manual_orientation=True for FBX
    with pytest.raises(HandlerError) as exc_io:
        handle_io_transfer(
            {
                "direction": "export",
                "format": "glb",
                "path": "out.glb",
                "targets": [],
                "_workspace_roots": [str(tmp_path)],
            }
        )
    assert exc_io.value.code == "ERR_VALIDATION"
    assert _import_kwargs("fbx", "/tmp/a.fbx", up_axis="Z", scale=1.0)["use_manual_orientation"] is True
