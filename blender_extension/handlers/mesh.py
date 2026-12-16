from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from .. import compat
from ..errors import HandlerError


def handle_mesh_create(args: dict[str, Any]) -> dict[str, Any]:
    name: str = args["name"]
    spec: dict[str, Any] = args["spec"]
    primitive: str = spec["primitive"]

    mesh = bpy.data.meshes.new(name=name)
    bm = bmesh.new()
    obj: bpy.types.Object | None = None
    try:
        try:
            if primitive == "box":
                dx, dy, dz = (float(v) for v in spec.get("dims", (1.0, 1.0, 1.0)))
                if dx <= 0.0 or dy <= 0.0 or dz <= 0.0:
                    raise HandlerError("ERR_VALIDATION", "Box dims must be strictly positive.")
                bmesh.ops.create_cube(bm, size=1.0)
                bmesh.ops.scale(bm, vec=(dx, dy, dz), verts=list(bm.verts))

            elif primitive == "cylinder":
                r = float(spec.get("radius", 0.5))
                bmesh.ops.create_cone(
                    bm,
                    cap_ends=bool(spec.get("cap_ends", True)),
                    cap_tris=False,
                    segments=int(spec.get("segments", 32)),
                    radius1=r,
                    radius2=r,
                    depth=float(spec.get("depth", 1.0)),
                )

            elif primitive == "cone":
                bmesh.ops.create_cone(
                    bm,
                    cap_ends=bool(spec.get("cap_ends", True)),
                    cap_tris=False,
                    segments=int(spec.get("segments", 32)),
                    radius1=float(spec.get("radius1", 0.5)),
                    radius2=float(spec.get("radius2", 0.0)),
                    depth=float(spec.get("depth", 1.0)),
                )

            elif primitive == "uv_sphere":
                bmesh.ops.create_uvsphere(
                    bm,
                    u_segments=int(spec.get("segments", 32)),
                    v_segments=int(spec.get("rings", 16)),
                    radius=float(spec.get("radius", 0.5)),
                )

            elif primitive == "ico_sphere":
                bmesh.ops.create_icosphere(
                    bm,
                    subdivisions=int(spec.get("subdivisions", 2)),
                    radius=float(spec.get("radius", 0.5)),
                )

            elif primitive == "grid":
                sx = float(spec.get("size_x", 1.0))
                sy = float(spec.get("size_y", 1.0))
                bmesh.ops.create_grid(
                    bm,
                    x_segments=int(spec.get("x_subdivisions", 1)),
                    y_segments=int(spec.get("y_subdivisions", 1)),
                    size=0.5,
                )
                bmesh.ops.scale(bm, vec=(sx, sy, 1.0), verts=list(bm.verts))

            elif primitive == "raw_indexed":
                verts_in = spec["vertices"]
                faces_in = spec["faces"]
                edges_in = spec.get("edges", [])
                n_verts = len(verts_in)
                for f_idx, face in enumerate(faces_in):
                    if len(face) < 3:
                        raise HandlerError(
                            "ERR_VALIDATION",
                            f"raw_indexed face {f_idx} has {len(face)} vertices; minimum is 3.",
                        )
                    for vi in face:
                        if vi < 0 or vi >= n_verts:
                            raise HandlerError(
                                "ERR_VALIDATION",
                                f"raw_indexed face {f_idx} vertex index {vi} out of range (0..{n_verts - 1}).",
                            )
                for e_idx, edge in enumerate(edges_in):
                    if len(edge) != 2 or any(vi < 0 or vi >= n_verts for vi in edge):
                        raise HandlerError(
                            "ERR_VALIDATION",
                            f"raw_indexed edge {e_idx} has invalid vertex indices for {n_verts} vertices.",
                        )
                mesh.from_pydata(verts_in, edges_in, faces_in)
                mesh.validate(verbose=False)
                bm.from_mesh(mesh)
                if spec.get("recalc_normals", True) and bm.faces:
                    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

            else:
                raise HandlerError("ERR_VALIDATION", f"Unknown mesh primitive '{primitive}'.")

            bm.normal_update()
            bm.to_mesh(mesh)
            vert_count = len(bm.verts)
            edge_count = len(bm.edges)
            face_count = len(bm.faces)
        finally:
            bm.free()

        obj = bpy.data.objects.new(name=name, object_data=mesh)
        obj.location = Vector(args.get("loc", (0.0, 0.0, 0.0)))
        obj.rotation_euler = compat.euler_deg_to_rad(args.get("rot_euler_deg", (0.0, 0.0, 0.0)))
        col = compat.link_object(obj, args.get("collection"))

        compat.set_shading(
            obj,
            mode=args.get("shading", "flat"),
            angle_deg=float(args.get("smooth_angle_deg", 30.0)),
        )

        vl = bpy.context.view_layer
        if vl:
            prev_active = vl.objects.active
            prev_selected = [o for o in vl.objects if o.select_get()]
            try:
                for o in prev_selected:
                    o.select_set(False)
                obj.select_set(True)
                vl.objects.active = obj
            except RuntimeError as exc:
                for o in vl.objects:
                    try:
                        o.select_set(False)
                    except RuntimeError:
                        pass
                for o in prev_selected:
                    if o.name in bpy.data.objects:
                        try:
                            o.select_set(True)
                        except RuntimeError:
                            pass
                vl.objects.active = prev_active
                raise HandlerError("ERR_VALIDATION", f"Cannot select created object '{obj.name}': {exc}") from exc
            vl.update()
    except Exception:
        if obj is None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        raise

    return {
        "name": obj.name,
        "collection": col.name,
        "verts": vert_count,
        "edges": edge_count,
        "faces": face_count,
    }


# ---------------------------------------------------------------------------
# mesh.edit_bmesh
# ---------------------------------------------------------------------------

def _select_elements(
    bm: bmesh.types.BMesh,
    selector: dict[str, Any],
    world_mat: Matrix,
) -> tuple[str, list[Any]]:
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    kind = selector["kind"]

    if kind == "all":
        domain = selector.get("domain", "FACE")
        seq = {"VERT": bm.verts, "EDGE": bm.edges, "FACE": bm.faces}[domain]
        return domain, list(seq)

    if kind == "by_index":
        domain = selector["domain"]
        seq = {"VERT": bm.verts, "EDGE": bm.edges, "FACE": bm.faces}[domain]
        n = len(seq)
        picked = []
        for idx in selector["indices"]:
            if idx < 0 or idx >= n:
                raise HandlerError("ERR_VALIDATION", f"{domain} index {idx} out of range (0..{n - 1}).")
            picked.append(seq[idx])
        return domain, picked

    if kind == "by_normal":
        target_dir = Vector(selector["direction"])
        if target_dir.length_squared <= 1e-12:
            raise HandlerError("ERR_VALIDATION", "by_normal direction cannot be zero vector.")
        target_dir.normalize()
        cos_tol = math.cos(math.radians(float(selector.get("angle_tolerance_deg", 5.0))))
        use_world = selector.get("space", "LOCAL") == "WORLD"
        normal_mat = world_mat.to_3x3().inverted_safe().transposed() if use_world else None

        faces = []
        for f in bm.faces:
            n_vec = (normal_mat @ f.normal).normalized() if normal_mat is not None else f.normal
            if n_vec.dot(target_dir) >= cos_tol:
                faces.append(f)
        return "FACE", faces

    if kind == "by_bounds":
        domain = selector.get("domain", "FACE")
        lo = Vector(selector["min_pt"])
        hi = Vector(selector["max_pt"])
        use_world = selector.get("space", "LOCAL") == "WORLD"

        def in_box(p: Vector) -> bool:
            pt = (world_mat @ p) if use_world else p
            return lo.x <= pt.x <= hi.x and lo.y <= pt.y <= hi.y and lo.z <= pt.z <= hi.z

        if domain == "VERT":
            return "VERT", [v for v in bm.verts if in_box(v.co)]
        if domain == "EDGE":
            return "EDGE", [e for e in bm.edges if in_box((e.verts[0].co + e.verts[1].co) * 0.5)]
        return "FACE", [f for f in bm.faces if in_box(f.calc_center_median())]

    if kind == "by_dihedral_angle":
        min_rad = math.radians(float(selector.get("min_angle_deg", 30.0)))
        max_rad = math.radians(float(selector.get("max_angle_deg", 180.0)))
        edges = []
        for e in bm.edges:
            if len(e.link_faces) == 2:
                ang = e.calc_face_angle(0.0)
                if min_rad <= ang <= max_rad:
                    edges.append(e)
        return "EDGE", edges

    if kind == "by_boundary":
        return "EDGE", [e for e in bm.edges if e.is_boundary]

    if kind == "by_edge_flag":
        flag = selector["flag"]
        if flag == "sharp":
            return "EDGE", [e for e in bm.edges if not e.smooth]
        return "EDGE", [e for e in bm.edges if e.seam]

    raise HandlerError("ERR_VALIDATION", f"Unknown element selector kind '{kind}'.")


def _elems_to_verts(domain: str, elems: list[Any]) -> list[bmesh.types.BMVert]:
    if domain == "VERT":
        return list(elems)
    seen: set[bmesh.types.BMVert] = set()
    verts: list[bmesh.types.BMVert] = []
    for elem in elems:
        for v in elem.verts:
            if v not in seen:
                seen.add(v)
                verts.append(v)
    return verts


def _elems_to_edges(domain: str, elems: list[Any]) -> list[bmesh.types.BMEdge]:
    if domain == "EDGE":
        return list(elems)
    seen: set[bmesh.types.BMEdge] = set()
    edges: list[bmesh.types.BMEdge] = []
    if domain == "FACE":
        for f in elems:
            for e in f.edges:
                if e not in seen:
                    seen.add(e)
                    edges.append(e)
    elif domain == "VERT":
        vset = set(elems)
        for v in elems:
            for e in v.link_edges:
                if e.other_vert(v) in vset and e not in seen:
                    seen.add(e)
                    edges.append(e)
    return edges


def handle_mesh_edit_bmesh(args: dict[str, Any]) -> dict[str, Any]:
    obj = compat.require_object(args["target"], expected_type="MESH")
    if args.get("require_applied_scale", True):
        compat.check_applied_scale(obj)

    mesh: bpy.types.Mesh = obj.data
    world_mat = obj.matrix_world.copy()

    bm = bmesh.new()
    op_summaries: list[dict[str, Any]] = []
    try:
        bm.from_mesh(mesh)

        for step in args["ops"]:
            op = step["op"]

            if op == "extrude":
                domain, elems = _select_elements(bm, step["selector"], world_mat)
                if not elems:
                    op_summaries.append({"op": op, "matched": 0})
                    continue

                if domain == "FACE":
                    avg_normal = Vector((0.0, 0.0, 0.0))
                    for f in elems:
                        avg_normal += f.normal
                    if avg_normal.length_squared > 1e-12:
                        avg_normal.normalize()
                    res = bmesh.ops.extrude_face_region(bm, geom=elems)
                    new_verts = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
                elif domain == "EDGE":
                    avg_normal = Vector((0.0, 0.0, 1.0))
                    res = bmesh.ops.extrude_edge_only(bm, edges=elems)
                    new_verts = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
                else:
                    avg_normal = Vector((0.0, 0.0, 1.0))
                    res = bmesh.ops.extrude_vert_indiv(bm, verts=elems)
                    new_verts = res["verts"]

                delta = Vector((0.0, 0.0, 0.0))
                if step.get("offset") is not None:
                    delta += Vector(step["offset"])
                if step.get("along_normal") is not None:
                    delta += avg_normal * float(step["along_normal"])
                if delta.length_squared > 0.0:
                    bmesh.ops.translate(bm, verts=new_verts, vec=delta)

                op_summaries.append({"op": op, "matched": len(elems), "created_verts": len(new_verts)})

            elif op == "inset":
                domain, elems = _select_elements(bm, step["selector"], world_mat)
                faces = [e for e in elems if isinstance(e, bmesh.types.BMFace)]
                if not faces:
                    op_summaries.append({"op": op, "matched": 0})
                    continue
                thickness = float(step["thickness"])
                depth = float(step.get("depth", 0.0))
                if step.get("individual", False):
                    res = bmesh.ops.inset_individual(bm, faces=faces, thickness=thickness, depth=depth)
                else:
                    res = bmesh.ops.inset_region(bm, faces=faces, thickness=thickness, depth=depth)
                op_summaries.append({"op": op, "matched": len(faces), "created_faces": len(res.get("faces", []))})

            elif op == "bevel":
                domain, elems = _select_elements(bm, step["selector"], world_mat)
                affect = step.get("affect", "EDGES")
                geom = _elems_to_verts(domain, elems) if affect == "VERTICES" else _elems_to_edges(domain, elems)
                if not geom:
                    op_summaries.append({"op": op, "matched": 0})
                    continue
                res = bmesh.ops.bevel(
                    bm,
                    geom=geom,
                    offset=float(step["offset"]),
                    offset_type="OFFSET",
                    segments=int(step.get("segments", 2)),
                    profile=float(step.get("profile", 0.5)),
                    affect=affect,
                    clamp_overlap=bool(step.get("clamp_overlap", True)),
                )
                op_summaries.append({"op": op, "matched": len(geom), "created_faces": len(res.get("faces", []))})

            elif op == "bisect":
                plane_no = Vector(step["plane_no"])
                if plane_no.length_squared <= 1e-12:
                    raise HandlerError("ERR_VALIDATION", "bisect plane_no cannot be zero vector.")
                clear_inner = bool(step.get("clear_inner", False))
                clear_outer = bool(step.get("clear_outer", False))
                geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
                res = bmesh.ops.bisect_plane(
                    bm,
                    geom=geom,
                    plane_co=Vector(step["plane_co"]),
                    plane_no=plane_no.normalized(),
                    clear_inner=clear_inner,
                    clear_outer=clear_outer,
                )
                cut_edges = [g for g in res["geom_cut"] if isinstance(g, bmesh.types.BMEdge)]
                filled = 0
                if step.get("fill", True) and (clear_inner or clear_outer) and cut_edges:
                    fill_res = bmesh.ops.triangle_fill(bm, use_beauty=True, edges=cut_edges)
                    filled = len(fill_res.get("geom", []))
                op_summaries.append({"op": op, "cut_edges": len(cut_edges), "filled_geom": filled})

            elif op == "merge_by_distance":
                domain, elems = _select_elements(bm, step["selector"], world_mat)
                verts = _elems_to_verts(domain, elems)
                before = len(bm.verts)
                bmesh.ops.remove_doubles(bm, verts=verts, dist=float(step.get("distance", 0.0001)))
                op_summaries.append({"op": op, "merged": before - len(bm.verts)})

            elif op == "subdivide":
                domain, elems = _select_elements(bm, step["selector"], world_mat)
                edges = _elems_to_edges(domain, elems)
                if not edges:
                    op_summaries.append({"op": op, "matched": 0})
                    continue
                res = bmesh.ops.subdivide_edges(
                    bm,
                    edges=edges,
                    cuts=int(step.get("cuts", 1)),
                    smooth=float(step.get("smoothness", 0.0)),
                    use_grid_fill=True,
                )
                op_summaries.append({"op": op, "matched": len(edges), "created_geom": len(res.get("geom", []))})

            elif op == "transform_elements":
                domain, elems = _select_elements(bm, step["selector"], world_mat)
                verts = _elems_to_verts(domain, elems)
                if not verts:
                    op_summaries.append({"op": op, "matched": 0})
                    continue
                pivot_mode = step.get("pivot", "median")
                if pivot_mode == "median":
                    pivot = sum((v.co for v in verts), Vector((0.0, 0.0, 0.0))) / len(verts)
                else:
                    pivot = Vector((0.0, 0.0, 0.0))

                t_vec = Vector(step.get("translate", (0.0, 0.0, 0.0)))
                r_mat = compat.euler_deg_to_rad(step.get("rot_euler_deg", (0.0, 0.0, 0.0))).to_matrix().to_4x4()
                s_vec = step.get("scale", (1.0, 1.0, 1.0))
                s_mat = Matrix.Diagonal((s_vec[0], s_vec[1], s_vec[2], 1.0))
                xform = Matrix.Translation(pivot + t_vec) @ r_mat @ s_mat @ Matrix.Translation(-pivot)
                bmesh.ops.transform(bm, matrix=xform, verts=verts)
                op_summaries.append({"op": op, "transformed_verts": len(verts)})

            elif op == "set_edge_flags":
                domain, elems = _select_elements(bm, step["selector"], world_mat)
                edges = _elems_to_edges(domain, elems)
                seam = step.get("seam")
                sharp = step.get("sharp")
                bevel_w = step.get("bevel_weight")
                crease_w = step.get("crease")

                bw_layer = compat.get_or_create_edge_float_layer(bm, "bevel_weight_edge") if bevel_w is not None else None
                cr_layer = compat.get_or_create_edge_float_layer(bm, "crease_edge") if crease_w is not None else None

                for e in edges:
                    if seam is not None:
                        e.seam = bool(seam)
                    if sharp is not None:
                        e.smooth = not bool(sharp)
                    if bw_layer is not None:
                        e[bw_layer] = float(bevel_w)
                    if cr_layer is not None:
                        e[cr_layer] = float(crease_w)
                op_summaries.append({"op": op, "updated_edges": len(edges)})

            elif op == "cleanup":
                deg_dist = float(step.get("dissolve_degenerate_dist", 0.0001))
                if deg_dist > 0.0 and bm.edges:
                    bmesh.ops.dissolve_degenerate(bm, edges=list(bm.edges), dist=deg_dist)
                if step.get("delete_loose", True):
                    loose_v = [v for v in bm.verts if not v.link_edges]
                    if loose_v:
                        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
                if step.get("triangulate_ngons", False):
                    ngons = [f for f in bm.faces if len(f.verts) > 4]
                    if ngons:
                        bmesh.ops.triangulate(bm, faces=ngons)
                if step.get("recalc_normals", True) and bm.faces:
                    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
                op_summaries.append({"op": op, "verts": len(bm.verts), "faces": len(bm.faces)})

            else:
                raise HandlerError("ERR_VALIDATION", f"Unknown bmesh op '{op}'.")

        bm.normal_update()
        bm.to_mesh(mesh)
        mesh.update()
        return {
            "name": obj.name,
            "verts": len(bm.verts),
            "edges": len(bm.edges),
            "faces": len(bm.faces),
            "ops": op_summaries,
        }
    finally:
        bm.free()