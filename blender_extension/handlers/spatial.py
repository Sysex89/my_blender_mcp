from __future__ import annotations

import itertools
import math
from typing import Any

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import intersect_ray_tri

from ..errors import HandlerError, SpatialAssertionError

# Non-axis-aligned ray for deterministic inside/outside parity checks
_PARITY_RAY = Vector((0.57735027, 0.70710678, 0.40824829)).normalized()
_MAX_CLEARANCE_SAMPLES = 12_000
_MAX_GROUND_SAMPLES = 2_048

_ASSERTION_TO_CHECK = {
    "max_non_manifold_edges": "topology",
    "max_loose_verts": "topology",
    "require_positive_volume": "topology",
    "require_applied_scale": "bounds",
    "max_intersecting_pairs": "intersections",
    "require_grounded": "grounding",
    "min_clearance": "clearance",
    "max_uv_out_of_bounds_ratio": "uv_health",
}


class _WorldMeshSnapshot:
    """World-space evaluated (or raw) bmesh + lazily built triangulated BVHTree."""

    def __init__(self, obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph | None, evaluated: bool) -> None:
        self.name: str = obj.name
        self.obj: bpy.types.Object = obj
        self.evaluated: bool = evaluated
        self._eval_obj: bpy.types.Object | None = None
        self.bm: bmesh.types.BMesh = bmesh.new()
        self._tri_bm: bmesh.types.BMesh | None = None
        self._bvh: BVHTree | None = None
        self.is_watertight: bool = False

        try:
            if evaluated:
                assert depsgraph is not None
                self._eval_obj = obj.evaluated_get(depsgraph)
                mesh = self._eval_obj.to_mesh()
                if mesh is None:
                    raise HandlerError(
                        "ERR_VALIDATION",
                        f"Object '{obj.name}' (type {obj.type}) cannot be evaluated to a mesh.",
                    )
                self.bm.from_mesh(mesh)
                world_mat = self._eval_obj.matrix_world.copy()
            else:
                if obj.type != "MESH" or obj.data is None:
                    raise HandlerError(
                        "ERR_VALIDATION",
                        f"Object '{obj.name}' (type {obj.type}) is not a mesh for evaluated=False.",
                    )
                self.bm.from_mesh(obj.data)
                world_mat = obj.matrix_world.copy()

            self.matrix_world = world_mat
            self.bm.transform(world_mat)
            self.bm.verts.ensure_lookup_table()
            self.bm.edges.ensure_lookup_table()
            self.bm.faces.ensure_lookup_table()
            self.bm.normal_update()

            self.aabb_min, self.aabb_max = _compute_world_aabb(self.bm, obj, world_mat)

            # Track watertightness once so containment checks know whether parity ray-cast is valid
            has_open_or_non_manifold = any(not e.is_manifold for e in self.bm.edges)
            self.is_watertight = len(self.bm.faces) >= 4 and not has_open_or_non_manifold
        except Exception:
            self.close()
            raise

    def ensure_tri_bvh(self) -> tuple[bmesh.types.BMesh, BVHTree]:
        if self._bvh is not None and self._tri_bm is not None:
            return self._tri_bm, self._bvh

        tri_bm = self.bm.copy()
        if tri_bm.faces:
            bmesh.ops.triangulate(tri_bm, faces=list(tri_bm.faces))
        tri_bm.verts.ensure_lookup_table()
        tri_bm.faces.ensure_lookup_table()
        tri_bm.faces.index_update()
        tri_bm.normal_update()

        self._tri_bm = tri_bm
        self._bvh = BVHTree.FromBMesh(tri_bm, epsilon=0.0)
        return self._tri_bm, self._bvh

    def close(self) -> None:
        if self._tri_bm is not None:
            self._tri_bm.free()
            self._tri_bm = None
        self._bvh = None
        if self.bm is not None:
            self.bm.free()
            self.bm = None  # type: ignore[assignment]
        if self._eval_obj is not None:
            self._eval_obj.to_mesh_clear()
            self._eval_obj = None


def handle_spatial_verify(args: dict[str, Any]) -> dict[str, Any]:
    """Entry point registered in DISPATCH['spatial.verify']."""
    targets: list[str] = args["targets"]
    requested_checks: list[str] = list(args["checks"])
    evaluated: bool = args.get("evaluated", True)
    ground_target_name: str | None = args.get("ground_target")
    ground_z: float = float(args.get("ground_z", 0.0))
    ground_tol: float = float(args.get("ground_tolerance", 0.001))
    eps: float = float(args.get("intersection_epsilon", 0.0001))
    clearance_pairs: list[tuple[str, str]] | None = args.get("clearance_pairs")
    assertions: dict[str, Any] | None = args.get("assertions")

    # Auto-enable checks required by active assertions so no gate silently skips
    checks = set(requested_checks)
    if assertions:
        for rule_key, required_check in _ASSERTION_TO_CHECK.items():
            if assertions.get(rule_key) is not None:
                checks.add(required_check)

    # Resolve all needed Blender objects up front
    unique_targets: list[str] = list(dict.fromkeys(targets))
    needed_names: list[str] = list(unique_targets)
    if ground_target_name and ground_target_name not in needed_names:
        needed_names.append(ground_target_name)
    if clearance_pairs:
        for a_name, b_name in clearance_pairs:
            if a_name not in needed_names:
                needed_names.append(a_name)
            if b_name not in needed_names:
                needed_names.append(b_name)

    objs: dict[str, bpy.types.Object] = {}
    for name in needed_names:
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise HandlerError("ERR_NOT_FOUND", f"Object '{name}' does not exist in bpy.data.objects.")
        objs[name] = obj

    if not evaluated and bpy.context.view_layer:
        bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get() if evaluated else None
    snaps: dict[str, _WorldMeshSnapshot] = {}

    try:
        for name, obj in objs.items():
            snaps[name] = _WorldMeshSnapshot(obj, depsgraph, evaluated)

        target_snaps = [snaps[name] for name in unique_targets]
        report: dict[str, Any] = {}

        if "topology" in checks:
            report["topology"] = {s.name: _check_topology(s) for s in target_snaps}

        if "bounds" in checks:
            report["bounds"] = {s.name: _check_bounds(s) for s in target_snaps}

        if "grounding" in checks:
            ground_snap = snaps[ground_target_name] if ground_target_name else None
            report["grounding"] = {
                s.name: _check_grounding(s, ground_snap, ground_z, ground_tol)
                for s in target_snaps
            }

        if "intersections" in checks:
            report["intersections"] = _check_intersections(target_snaps, eps)

        if "clearance" in checks:
            if clearance_pairs:
                pair_list = [(snaps[a], snaps[b]) for a, b in clearance_pairs]
            else:
                pair_list = list(itertools.combinations(target_snaps, 2))
            report["clearance"] = [_check_clearance(a, b) for a, b in pair_list]

        if "uv_health" in checks:
            report["uv_health"] = {s.name: _check_uv_health(s) for s in target_snaps}

        if assertions:
            failures = _evaluate_assertions(report, assertions)
            if failures:
                raise SpatialAssertionError(failures=failures, report=report)

        return report
    finally:
        for snap in snaps.values():
            snap.close()


# ---------------------------------------------------------------------------
# Individual Check Implementations
# ---------------------------------------------------------------------------

def _compute_world_aabb(
    bm: bmesh.types.BMesh,
    obj: bpy.types.Object,
    world_mat: Any,
) -> tuple[Vector, Vector]:
    if bm.verts:
        xs = [v.co.x for v in bm.verts]
        ys = [v.co.y for v in bm.verts]
        zs = [v.co.z for v in bm.verts]
        return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))

    corners = [world_mat @ Vector(c) for c in obj.bound_box]
    return (
        Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners))),
        Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners))),
    )


def _check_topology(snap: _WorldMeshSnapshot) -> dict[str, Any]:
    bm = snap.bm
    boundary_edges = 0
    non_manifold_edges = 0
    for e in bm.edges:
        if e.is_boundary:
            boundary_edges += 1
        elif not e.is_manifold:
            # Wire edges (0 faces), T-junctions (3+ faces), or opposing winding on shared edge
            non_manifold_edges += 1

    loose_verts = sum(1 for v in bm.verts if not v.link_edges)

    tri_count = 0
    quad_count = 0
    ngon_count = 0
    zero_area_faces = 0
    for f in bm.faces:
        n = len(f.verts)
        if n == 3:
            tri_count += 1
        elif n == 4:
            quad_count += 1
        elif n > 4:
            ngon_count += 1
        if f.calc_area() <= 1e-10:
            zero_area_faces += 1

    signed_volume = float(bm.calc_volume(signed=True)) if bm.faces else 0.0

    return {
        "verts": len(bm.verts),
        "edges": len(bm.edges),
        "faces": len(bm.faces),
        "non_manifold_edges": non_manifold_edges,
        "boundary_edges": boundary_edges,
        "is_watertight": snap.is_watertight,
        "loose_verts": loose_verts,
        "zero_area_faces": zero_area_faces,
        "tri_count": tri_count,
        "quad_count": quad_count,
        "ngon_count": ngon_count,
        "signed_volume": signed_volume,
    }


def _check_bounds(snap: _WorldMeshSnapshot) -> dict[str, Any]:
    dims = snap.aabb_max - snap.aabb_min
    center = (snap.aabb_min + snap.aabb_max) * 0.5
    pivot = snap.matrix_world.translation
    pivot_offset = pivot - center
    sx, sy, sz = snap.obj.scale
    unapplied_scale = any(abs(s - 1.0) > 1e-4 for s in (sx, sy, sz))

    return {
        "aabb_min": [snap.aabb_min.x, snap.aabb_min.y, snap.aabb_min.z],
        "aabb_max": [snap.aabb_max.x, snap.aabb_max.y, snap.aabb_max.z],
        "dims": [dims.x, dims.y, dims.z],
        "center": [center.x, center.y, center.z],
        "pivot_offset": [pivot_offset.x, pivot_offset.y, pivot_offset.z],
        "unapplied_scale": unapplied_scale,
    }


def _check_grounding(
    snap: _WorldMeshSnapshot,
    ground_snap: _WorldMeshSnapshot | None,
    ground_z: float,
    tol: float,
) -> dict[str, Any]:
    if ground_snap is None:
        clearance_z = float(snap.aabb_min.z - ground_z)
        return {
            "vs": f"plane_z={ground_z}",
            "clearance_z": clearance_z,
            "status": _classify_clearance(clearance_z, tol),
        }

    if ground_snap.name == snap.name:
        return {"vs": ground_snap.name, "clearance_z": 0.0, "status": "grounded"}

    # Fast XY footprint overlap reject
    if (
        snap.aabb_max.x < ground_snap.aabb_min.x - tol
        or snap.aabb_min.x > ground_snap.aabb_max.x + tol
        or snap.aabb_max.y < ground_snap.aabb_min.y - tol
        or snap.aabb_min.y > ground_snap.aabb_max.y + tol
    ):
        return {"vs": ground_snap.name, "clearance_z": None, "status": "no_support"}

    _, ground_bvh = ground_snap.ensure_tri_bvh()
    verts = snap.bm.verts
    if not verts:
        return {"vs": ground_snap.name, "clearance_z": None, "status": "no_support"}

    # Focus on vertices and face centers in the bottom 25% of the object (bounded sample count)
    height = max(snap.aabb_max.z - snap.aabb_min.z, tol * 2.0)
    z_cutoff = snap.aabb_min.z + height * 0.25 + tol
    candidates: list[Vector] = [v.co for v in verts if v.co.z <= z_cutoff]
    for f in snap.bm.faces:
        fc = f.calc_center_median()
        if fc.z <= z_cutoff:
            candidates.append(fc)
    if len(candidates) > _MAX_GROUND_SAMPLES:
        stride = max(1, len(candidates) // _MAX_GROUND_SAMPLES)
        candidates = candidates[::stride]

    down = Vector((0.0, 0.0, -1.0))
    up = Vector((0.0, 0.0, 1.0))
    min_dz: float | None = None

    for pt in candidates:
        # 1. Check whether pt is genuinely inside/below ground surface (avoid hitting overhangs/roofs above)
        is_sunk = False
        if ground_snap.is_watertight:
            is_sunk = _point_inside_closed_bvh(pt, ground_bvh)
        else:
            near_loc, near_norm, _, _ = ground_bvh.find_nearest(pt)
            if near_loc is not None and near_norm is not None and (pt - near_loc).dot(near_norm) < -1e-6:
                is_sunk = True

        if is_sunk:
            hit_up, norm_up, _, _ = ground_bvh.ray_cast(pt, up)
            if hit_up is not None and norm_up.z > 0.1:
                dz = pt.z - hit_up.z  # Negative => penetrating
                if min_dz is None or dz < min_dz:
                    min_dz = dz
                continue

        # 2. Downward ray from slightly above pt detects floating or flush contact
        origin = Vector((pt.x, pt.y, pt.z + tol * 0.5))
        hit_dn, norm_dn, _, _ = ground_bvh.ray_cast(origin, down)
        if hit_dn is not None and norm_dn.z > 0.1:
            dz = pt.z - hit_dn.z
            if min_dz is None or dz < min_dz:
                min_dz = dz

    # 3. Pedestal fallback: sample ground_snap's top points within snap's XY bounds against snap's underside
    if min_dz is None and ground_snap.bm.verts:
        _, snap_bvh = snap.ensure_tri_bvh()
        g_height = max(ground_snap.aabb_max.z - ground_snap.aabb_min.z, tol * 2.0)
        g_cutoff = ground_snap.aabb_max.z - g_height * 0.25 - tol
        g_candidates: list[Vector] = [
            v.co
            for v in ground_snap.bm.verts
            if v.co.z >= g_cutoff
            and snap.aabb_min.x - tol <= v.co.x <= snap.aabb_max.x + tol
            and snap.aabb_min.y - tol <= v.co.y <= snap.aabb_max.y + tol
        ]
        for f in ground_snap.bm.faces:
            fc = f.calc_center_median()
            if (
                fc.z >= g_cutoff
                and snap.aabb_min.x - tol <= fc.x <= snap.aabb_max.x + tol
                and snap.aabb_min.y - tol <= fc.y <= snap.aabb_max.y + tol
            ):
                g_candidates.append(fc)
        if len(g_candidates) > _MAX_GROUND_SAMPLES:
            stride = max(1, len(g_candidates) // _MAX_GROUND_SAMPLES)
            g_candidates = g_candidates[::stride]

        for gpt in g_candidates:
            origin = Vector((gpt.x, gpt.y, gpt.z - tol * 0.5))
            hit_up, norm_up, _, _ = snap_bvh.ray_cast(origin, up)
            if hit_up is not None and norm_up.z < -0.1:
                dz = hit_up.z - gpt.z
                if min_dz is None or dz < min_dz:
                    min_dz = dz

    if min_dz is None:
        return {"vs": ground_snap.name, "clearance_z": None, "status": "no_support"}

    return {
        "vs": ground_snap.name,
        "clearance_z": float(min_dz),
        "status": _classify_clearance(min_dz, tol),
    }


def _classify_clearance(dz: float, tol: float) -> str:
    if dz < -tol:
        return "penetrating"
    if dz > tol:
        return "floating"
    return "grounded"


def _aabb_overlaps(a: _WorldMeshSnapshot, b: _WorldMeshSnapshot, pad: float) -> bool:
    return not (
        a.aabb_max.x < b.aabb_min.x - pad
        or a.aabb_min.x > b.aabb_max.x + pad
        or a.aabb_max.y < b.aabb_min.y - pad
        or a.aabb_min.y > b.aabb_max.y + pad
        or a.aabb_max.z < b.aabb_min.z - pad
        or a.aabb_min.z > b.aabb_max.z + pad
    )


def _edge_strictly_crosses_tri(
    p0: Vector,
    p1: Vector,
    d0: float,
    d1: float,
    tri: tuple[Vector, Vector, Vector],
    eps: float,
) -> bool:
    """True iff segment (p0, p1) crosses triangle plane by > eps on both sides and hits inside tri."""
    if not ((d0 < -eps and d1 > eps) or (d1 < -eps and d0 > eps)):
        return False
    seg = p1 - p0
    seg_len = seg.length
    if seg_len <= eps:
        return False
    ray = seg / seg_len
    hit = intersect_ray_tri(tri[0], tri[1], tri[2], ray, p0, True)
    if hit is None:
        return False
    t = (hit - p0).dot(ray)
    return 0.0 < t < seg_len


def _tris_penetrate(
    fa: bmesh.types.BMFace,
    fb: bmesh.types.BMFace,
    eps: float,
) -> bool:
    """Distinguishes true triangle penetration from coplanar/edge flush contact."""
    va = (fa.verts[0].co, fa.verts[1].co, fa.verts[2].co)
    vb = (fb.verts[0].co, fb.verts[1].co, fb.verts[2].co)
    na = fa.normal
    nb = fb.normal

    # Signed distances of A's verts to B's plane
    da = [(v - vb[0]).dot(nb) for v in va]
    if max(da) <= eps or min(da) >= -eps:
        return False

    # Signed distances of B's verts to A's plane
    db = [(v - va[0]).dot(na) for v in vb]
    if max(db) <= eps or min(db) >= -eps:
        return False

    # Check A's edges piercing B, then B's edges piercing A
    for i in range(3):
        j = (i + 1) % 3
        if _edge_strictly_crosses_tri(va[i], va[j], da[i], da[j], vb, eps):
            return True
    for i in range(3):
        j = (i + 1) % 3
        if _edge_strictly_crosses_tri(vb[i], vb[j], db[i], db[j], va, eps):
            return True

    return False


def _point_inside_closed_bvh(point: Vector, bvh: BVHTree, eps: float = 1e-4) -> bool:
    """Strict interior ray-casting parity test for watertight world-space meshes."""
    near_loc, _, _, near_dist = bvh.find_nearest(point)
    if near_loc is not None and near_dist <= eps:
        return False
    step = max(1e-6, eps * 0.01)
    origin = point.copy()
    hits = 0
    for _ in range(64):
        loc, _, _, _ = bvh.ray_cast(origin, _PARITY_RAY)
        if loc is None:
            break
        hits += 1
        origin = loc + _PARITY_RAY * step
    return (hits % 2) == 1


def _interior_sample_points(snap: _WorldMeshSnapshot, bvh: BVHTree, eps: float) -> list[Vector]:
    verts = snap.bm.verts
    if not verts:
        return []
    pts: list[Vector] = []
    centroid = sum((v.co for v in verts), Vector((0.0, 0.0, 0.0))) / len(verts)
    if not snap.is_watertight or _point_inside_closed_bvh(centroid, bvh, eps):
        pts.append(centroid)

    span = snap.aabb_max - snap.aabb_min
    min_dim = min(span.x, span.y, span.z)
    nudge = max(eps * 2.0, 1e-4)
    if min_dim > 0.0:
        nudge = min(nudge, min_dim * 0.1)

    faces = snap.bm.faces
    if faces:
        stride = max(1, len(faces) // 32)
        for i in range(0, len(faces), stride):
            f = faces[i]
            if f.normal.length_squared > 1e-12:
                cand = f.calc_center_median() - f.normal.normalized() * nudge
                if not snap.is_watertight or _point_inside_closed_bvh(cand, bvh, eps):
                    pts.append(cand)
    return pts


def _strictly_contained_in(
    inner: _WorldMeshSnapshot,
    inner_bvh: BVHTree,
    outer: _WorldMeshSnapshot,
    outer_bvh: BVHTree,
    eps: float,
) -> bool:
    if not outer.is_watertight or not inner.bm.verts:
        return False
    if not _aabb_overlaps(inner, outer, -eps):
        return False
    for pt in _interior_sample_points(inner, inner_bvh, eps):
        if _point_inside_closed_bvh(pt, outer_bvh, eps):
            return True
    return False


def _check_intersections(
    snaps: list[_WorldMeshSnapshot],
    eps: float,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for a, b in itertools.combinations(snaps, 2):
        if not _aabb_overlaps(a, b, eps):
            continue

        tri_a, bvh_a = a.ensure_tri_bvh()
        tri_b, bvh_b = b.ensure_tri_bvh()
        raw_pairs = bvh_a.overlap(bvh_b)

        penetrating_tris = 0
        flush_tris = 0
        for idx_a, idx_b in raw_pairs:
            fa = tri_a.faces[idx_a]
            fb = tri_b.faces[idx_b]
            if _tris_penetrate(fa, fb, eps):
                penetrating_tris += 1
            else:
                flush_tris += 1

        if penetrating_tris > 0:
            results.append(
                {
                    "a": a.name,
                    "b": b.name,
                    "overlapping_tris": penetrating_tris,
                    "flush_tris": flush_tris,
                    "contact_type": "penetrating",
                }
            )
            continue

        # No surface crossing: test complete containment (e.g. part swallowed inside shell)
        contained = _strictly_contained_in(a, bvh_a, b, bvh_b, eps) or _strictly_contained_in(
            b, bvh_b, a, bvh_a, eps
        )

        if contained:
            results.append(
                {
                    "a": a.name,
                    "b": b.name,
                    "overlapping_tris": 0,
                    "contact_type": "contained",
                }
            )
        elif flush_tris > 0:
            results.append(
                {
                    "a": a.name,
                    "b": b.name,
                    "overlapping_tris": flush_tris,
                    "contact_type": "flush",
                }
            )

    return results


def _sample_verts(bm: bmesh.types.BMesh, max_count: int) -> list[Vector]:
    total = len(bm.verts)
    if total <= max_count:
        return [v.co for v in bm.verts]
    stride = max(1, total // max_count)
    return [bm.verts[i].co for i in range(0, total, stride)]


def _check_clearance(a: _WorldMeshSnapshot, b: _WorldMeshSnapshot) -> dict[str, Any]:
    _, bvh_a = a.ensure_tri_bvh()
    _, bvh_b = b.ensure_tri_bvh()

    best_dist = math.inf
    best_pt_a: Vector | None = None
    best_pt_b: Vector | None = None

    # Query A's vertices against B's surface
    for pt in _sample_verts(a.bm, _MAX_CLEARANCE_SAMPLES):
        loc, _, _, dist = bvh_b.find_nearest(pt)
        if loc is not None and dist < best_dist:
            best_dist = dist
            best_pt_a = pt
            best_pt_b = loc

    # Query B's vertices against A's surface (catches asymmetric low/high-poly proximity)
    for pt in _sample_verts(b.bm, _MAX_CLEARANCE_SAMPLES):
        loc, _, _, dist = bvh_a.find_nearest(pt)
        if loc is not None and dist < best_dist:
            best_dist = dist
            best_pt_a = loc
            best_pt_b = pt

    if best_pt_a is None or best_pt_b is None:
        return {"a": a.name, "b": b.name, "min_distance": None, "closest_pair": None}

    return {
        "a": a.name,
        "b": b.name,
        "min_distance": float(best_dist),
        "closest_pair": [
            [best_pt_a.x, best_pt_a.y, best_pt_a.z],
            [best_pt_b.x, best_pt_b.y, best_pt_b.z],
        ],
    }


def _uv_face_area(uvs: list[Any]) -> float:
    n = len(uvs)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        u0, v0 = uvs[i].x, uvs[i].y
        u1, v1 = uvs[(i + 1) % n].x, uvs[(i + 1) % n].y
        acc += u0 * v1 - u1 * v0
    return abs(acc) * 0.5


def _check_uv_health(snap: _WorldMeshSnapshot) -> dict[str, Any]:
    uv_layer = snap.bm.loops.layers.uv.active
    if uv_layer is None:
        return {
            "has_uv": False,
            "uv_layer": None,
            "out_of_bounds_ratio": 1.0,
            "zero_area_uv_faces": len(snap.bm.faces),
        }

    total_loops = 0
    oob_loops = 0
    zero_area_faces = 0
    for face in snap.bm.faces:
        face_uvs = []
        for loop in face.loops:
            uv = loop[uv_layer].uv
            face_uvs.append(uv)
            total_loops += 1
            if uv.x < -1e-5 or uv.x > 1.0 + 1e-5 or uv.y < -1e-5 or uv.y > 1.0 + 1e-5:
                oob_loops += 1
        if _uv_face_area(face_uvs) <= 1e-10:
            zero_area_faces += 1

    oob_ratio = (oob_loops / total_loops) if total_loops > 0 else 0.0
    return {
        "has_uv": True,
        "uv_layer": uv_layer.name,
        "out_of_bounds_ratio": float(oob_ratio),
        "zero_area_uv_faces": zero_area_faces,
    }


# ---------------------------------------------------------------------------
# SpatialAssertions Gate
# ---------------------------------------------------------------------------

def _evaluate_assertions(
    report: dict[str, Any],
    assertions: dict[str, Any],
) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []

    def fail(target: str, rule: str, actual: Any, expected: Any) -> None:
        failures.append({"target": target, "rule": rule, "actual": actual, "expected": expected})

    max_nm = assertions.get("max_non_manifold_edges")
    max_loose = assertions.get("max_loose_verts")
    req_pos_vol = assertions.get("require_positive_volume")
    for name, topo in report.get("topology", {}).items():
        if max_nm is not None and topo["non_manifold_edges"] > max_nm:
            fail(name, "max_non_manifold_edges", topo["non_manifold_edges"], f"<= {max_nm}")
        if max_loose is not None and topo["loose_verts"] > max_loose:
            fail(name, "max_loose_verts", topo["loose_verts"], f"<= {max_loose}")
        if req_pos_vol is True and topo["signed_volume"] <= 0.0:
            fail(name, "require_positive_volume", topo["signed_volume"], "> 0")

    if assertions.get("require_applied_scale") is True:
        for name, bnd in report.get("bounds", {}).items():
            if bnd["unapplied_scale"]:
                fail(name, "require_applied_scale", True, False)

    if assertions.get("require_grounded") is True:
        for name, grd in report.get("grounding", {}).items():
            if grd["status"] != "grounded":
                fail(name, "require_grounded", grd["status"], "grounded")

    max_inter = assertions.get("max_intersecting_pairs")
    if max_inter is not None:
        # Flush contact is valid; only penetrating and contained pairs count as collisions
        violating = [
            p for p in report.get("intersections", [])
            if p["contact_type"] in ("penetrating", "contained")
        ]
        if len(violating) > max_inter:
            fail("scene", "max_intersecting_pairs", len(violating), f"<= {max_inter}")

    min_clr = assertions.get("min_clearance")
    if min_clr is not None:
        for pair in report.get("clearance", []):
            dist = pair["min_distance"]
            if dist is None or dist < min_clr:
                fail(f"{pair['a']}<->{pair['b']}", "min_clearance", dist, f">= {min_clr}")

    max_uv_oob = assertions.get("max_uv_out_of_bounds_ratio")
    if max_uv_oob is not None:
        for name, uv in report.get("uv_health", {}).items():
            if not uv["has_uv"] or uv["out_of_bounds_ratio"] > max_uv_oob:
                fail(name, "max_uv_out_of_bounds_ratio", uv["out_of_bounds_ratio"], f"<= {max_uv_oob}")

    return failures