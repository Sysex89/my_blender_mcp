---
id: hard_surface_bevel
summary: Clean non-destructive beveling and weighted-normal shading on mechanical meshes without shading artifacts or pinched corners.
aliases:
  - chamfer
  - fillet
  - bevel
  - hard surface
  - weighted normal
  - sharp edges
requires_toolsets:
  - core
  - mesh
  - verify
object_types:
  - MESH
min_blender: "4.2"
mutating: true
---

# Hard-Surface Bevel & Weighted-Normal Shading

## Preconditions
1. Check `active_context.active.scale_applied` (or run `spatial.verify(checks=["bounds", "topology"])`). Non-uniform scale distorts bevel widths asymmetrically across axes.
2. Confirm the base mesh has `non_manifold_edges == 0` and no duplicate vertices before beveling; overlapping vertices trigger clamp collapse.
3. Choose bevel width relative to the object's smallest feature dimension (`dims` from `active_context` or `bounds`), typically 1%–3% of the shortest edge adjacent to the chamfer.

## Canonical Tool Sequence
Execute the preparation, bevel stack, shading, and geometric gate in one atomic `scene.batch` turn so a broken bevel rolls back cleanly:

```json
{
  "op": "scene.batch",
  "undo_label": "Hard-surface bevel and weighted normals on Housing",
  "args": {
    "steps": [
      {
        "op": "object.manage",
        "args": {
          "command": {
            "action": "transform",
            "targets": ["Housing"],
            "apply_scale": true
          }
        }
      },
      {
        "op": "mesh.edit_bmesh",
        "args": {
          "target": "Housing",
          "ops": [
            {
              "op": "merge_by_distance",
              "selector": {"kind": "all", "domain": "VERT"},
              "distance": 0.0001
            },
            {
              "op": "cleanup",
              "recalc_normals": true,
              "delete_loose": true,
              "dissolve_degenerate_dist": 0.0001
            }
          ]
        }
      },
      {
        "op": "modifier.configure",
        "args": {
          "target": "Housing",
          "action": "upsert",
          "name": "Bevel",
          "config": {
            "type": "BEVEL",
            "width": 0.003,
            "segments": 3,
            "limit_method": "ANGLE",
            "angle_limit_deg": 30.0,
            "clamp_overlap": true,
            "harden_normals": false
          }
        }
      },
      {
        "op": "object.manage",
        "args": {
          "command": {
            "action": "set_shading",
            "targets": ["Housing"],
            "mode": "smooth_angle",
            "angle_deg": 35.0
          }
        }
      },
      {
        "op": "modifier.configure",
        "args": {
          "target": "Housing",
          "action": "upsert",
          "name": "WeightedNormal",
          "config": {
            "type": "WEIGHTED_NORMAL",
            "keep_sharp": true,
            "weight": 50
          }
        }
      },
      {
        "op": "spatial.verify",
        "args": {
          "targets": ["Housing"],
          "checks": ["topology", "bounds"],
          "evaluated": true,
          "assertions": {
            "max_non_manifold_edges": 0,
            "max_loose_verts": 0,
            "require_applied_scale": true,
            "require_positive_volume": true
          }
        }
      }
    ]
  }
}
```
