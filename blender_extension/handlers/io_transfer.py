from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import bpy

from .. import compat
from ..errors import HandlerError
from ..transaction import window_override

_ALLOWED_EXTENSIONS: dict[str, frozenset[str]] = {
    "glb": frozenset({".glb"}),
    "gltf": frozenset({".gltf"}),
    "fbx": frozenset({".fbx"}),
    "obj": frozenset({".obj"}),
    "stl": frozenset({".stl"}),
    "usd": frozenset({".usd", ".usda", ".usdc", ".usdz"}),
    "blend": frozenset({".blend"}),
}


def _load_workspace_roots(args: dict[str, Any]) -> list[Path]:
    """Reads allowed roots from server policy (_workspace_roots) or BLENDER_MCP_WORKSPACE_ROOTS."""
    raw_roots: list[str] = []
    if isinstance(args.get("_workspace_roots"), list):
        raw_roots = [str(r) for r in args["_workspace_roots"] if r]
    else:
        env_val = os.environ.get("BLENDER_MCP_WORKSPACE_ROOTS", "").strip()
        if env_val:
            raw_roots = [p for p in env_val.split(os.pathsep) if p.strip()]

    roots: list[Path] = []
    for raw in raw_roots:
        resolved = Path(raw).expanduser().resolve(strict=False)
        if resolved.exists() and resolved.is_dir():
            roots.append(resolved)
    return roots


def _resolve_sandboxed_path(raw_path: str, fmt: str, direction: str, roots: list[Path]) -> Path:
    if not roots:
        raise HandlerError(
            "ERR_SANDBOX_DENIED",
            "io.transfer is disabled because no valid workspace_roots are configured.",
            hint="Set ServerConfig.workspace_roots or BLENDER_MCP_WORKSPACE_ROOTS.",
        )

    if "\x00" in raw_path or not raw_path.strip():
        raise HandlerError("ERR_SANDBOX_DENIED", "Invalid file path.")

    candidate = Path(raw_path).expanduser()
    resolved: Path | None = None

    if candidate.is_absolute():
        probe = candidate.resolve(strict=False)
        if any(probe.is_relative_to(r) for r in roots):
            resolved = probe
    else:
        if direction == "import":
            # Search roots in priority order for existing file
            for root in roots:
                probe = (root / candidate).resolve(strict=False)
                if probe.is_relative_to(root) and probe.exists():
                    resolved = probe
                    break
        if resolved is None:
            probe = (roots[0] / candidate).resolve(strict=False)
            if probe.is_relative_to(roots[0]):
                resolved = probe

    if resolved is None:
        raise HandlerError(
            "ERR_SANDBOX_DENIED",
            f"Path '{raw_path}' escapes configured workspace_roots.",
        )

    allowed_exts = _ALLOWED_EXTENSIONS.get(fmt)
    if not allowed_exts or resolved.suffix.lower() not in allowed_exts:
        raise HandlerError(
            "ERR_VALIDATION",
            f"File extension '{resolved.suffix}' does not match format '{fmt}'.",
            hint=f"Expected one of: {sorted(allowed_exts or ())}",
        )

    if direction == "import":
        if not resolved.exists() or not resolved.is_file():
            raise HandlerError("ERR_NOT_FOUND", f"Import file not found: '{resolved.name}'.")
    else:
        if resolved.exists() and resolved.is_dir():
            raise HandlerError("ERR_VALIDATION", f"Destination path '{resolved.name}' is a directory.")
        parent = resolved.parent
        try:
            parent.mkdir(parents=True, exist_ok=True)
            # Re-verify real parent path after creation against symlink tricks
            real_parent = parent.resolve(strict=True)
        except (FileExistsError, IsADirectoryError, OSError) as exc:
            raise HandlerError("ERR_VALIDATION", f"Invalid destination path '{resolved.name}': {exc}") from exc
        if not any(real_parent.is_relative_to(r) for r in roots):
            raise HandlerError("ERR_SANDBOX_DENIED", "Resolved destination directory escapes workspace_roots.")

    return resolved


@contextmanager
def _isolated_selection(target_names: list[str] | None) -> Iterator[list[str]]:
    """Temporarily selects only target_names when specified, restoring prior state on exit."""
    vl = bpy.context.view_layer
    if target_names is None or vl is None:
        yield [o.name for o in bpy.context.scene.objects]
        return

    objs = [compat.require_object(name) for name in target_names]
    prev_active = vl.objects.active
    prev_selected = [o for o in vl.objects if o.select_get()]

    try:
        try:
            for o in prev_selected:
                o.select_set(False)
            for o in objs:
                o.select_set(True)
            vl.objects.active = objs[0] if objs else None
        except RuntimeError as exc:
            raise HandlerError("ERR_VALIDATION", f"Cannot select export target(s): {exc}") from exc
        yield [o.name for o in objs]
    finally:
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
        if prev_active is not None and prev_active.name in bpy.data.objects:
            vl.objects.active = prev_active


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _export_kwargs(
    fmt: str,
    filepath: str,
    *,
    use_selection: bool,
    apply_modifiers: bool,
    up_axis: str,
    scale: float,
) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    if fmt in ("glb", "gltf"):
        if abs(scale - 1.0) > 1e-5:
            warnings.append("glTF mandates 1 unit = 1 meter; scale parameter ignored by exporter.")
        return {
            "filepath": filepath,
            "export_format": "GLB" if fmt == "glb" else "GLTF_SEPARATE",
            "use_selection": use_selection,
            "export_apply": apply_modifiers,
            "export_yup": (up_axis == "Y"),
        }, warnings

    if fmt == "fbx":
        return {
            "filepath": filepath,
            "use_selection": use_selection,
            "use_mesh_modifiers": apply_modifiers,
            "global_scale": scale,
            "axis_up": up_axis,
            "axis_forward": "-Z" if up_axis == "Y" else "-Y",
            "add_leaf_bones": False,
        }, warnings

    if fmt == "obj":
        return {
            "filepath": filepath,
            "export_selected_objects": use_selection,
            "apply_modifiers": apply_modifiers,
            "global_scale": scale,
            "up_axis": up_axis,
            "forward_axis": "NEGATIVE_Z" if up_axis == "Y" else "Y",
        }, warnings

    if fmt == "stl":
        return {
            "filepath": filepath,
            "export_selected_objects": use_selection,
            "apply_modifiers": apply_modifiers,
            "global_scale": scale,
            "up_axis": up_axis,
            "forward_axis": "NEGATIVE_Z" if up_axis == "Y" else "Y",
        }, warnings

    if fmt == "usd":
        if abs(scale - 1.0) > 1e-5:
            warnings.append("wm.usd_export writes scene meter units directly; scale ignored.")
        return {
            "filepath": filepath,
            "selected_objects_only": use_selection,
            "evaluation_mode": "RENDER" if apply_modifiers else "VIEWPORT",
            "export_materials": True,
        }, warnings

    raise HandlerError("ERR_VALIDATION", f"Unsupported export format '{fmt}'.")


def _import_kwargs(fmt: str, filepath: str, *, up_axis: str, scale: float) -> dict[str, Any]:
    if fmt in ("glb", "gltf"):
        return {"filepath": filepath}
    if fmt == "fbx":
        return {
            "filepath": filepath,
            "global_scale": scale,
            "use_manual_orientation": True,
            "axis_up": up_axis,
            "axis_forward": "-Z" if up_axis == "Y" else "-Y",
        }
    if fmt == "obj":
        return {
            "filepath": filepath,
            "global_scale": scale,
            "up_axis": up_axis,
            "forward_axis": "NEGATIVE_Z" if up_axis == "Y" else "Y",
        }
    if fmt == "stl":
        return {
            "filepath": filepath,
            "global_scale": scale,
            "up_axis": up_axis,
            "forward_axis": "NEGATIVE_Z" if up_axis == "Y" else "Y",
        }
    if fmt == "usd":
        return {
            "filepath": filepath,
            "scale": scale,
        }
    raise HandlerError("ERR_VALIDATION", f"Unsupported import format '{fmt}'.")


def _append_from_blend(path: Path, targets: list[str] | None) -> list[str]:
    """Appends objects from another .blend via bpy.data.libraries.load (undo-safe)."""
    before = set(bpy.data.objects.keys())
    with bpy.data.libraries.load(str(path), link=False) as (data_from, data_to):
        if targets is not None:
            wanted = set(targets)
            missing = wanted - set(data_from.objects)
            if missing:
                raise HandlerError("ERR_NOT_FOUND", f"Objects not found in '{path.name}': {sorted(missing)}")
            data_to.objects = [name for name in data_from.objects if name in wanted]
        else:
            data_to.objects = list(data_from.objects)

    imported: list[str] = []
    for obj in data_to.objects:
        if obj is not None:
            compat.link_object(obj)
            imported.append(obj.name)

    # Include any newly created names if Blender deduplicated (.001)
    if not imported:
        imported = sorted(set(bpy.data.objects.keys()) - before)
    return imported


def handle_io_transfer(args: dict[str, Any]) -> dict[str, Any]:
    direction: str = args["direction"]
    fmt: str = args["format"]
    raw_path: str = args["path"]
    targets: list[str] | None = args.get("targets")
    apply_modifiers: bool = bool(args.get("apply_modifiers", True))
    up_axis: str = args.get("up_axis", "Z")
    scale: float = float(args.get("scale", 1.0))

    if direction == "save_blend" and fmt != "blend":
        raise HandlerError("ERR_VALIDATION", "direction='save_blend' requires format='blend'.")
    if targets is not None and len(targets) == 0:
        raise HandlerError(
            "ERR_VALIDATION",
            "targets cannot be an empty list; omit or pass null to target the entire scene.",
        )

    roots = _load_workspace_roots(args)
    resolved = _resolve_sandboxed_path(raw_path, fmt, direction, roots)

    if direction == "save_blend" or (direction == "export" and fmt == "blend"):
        is_copy = direction == "export"
        with window_override():
            res = compat.call_operator_filtered(
                bpy.ops.wm.save_as_mainfile,
                filepath=str(resolved),
                copy=is_copy,
            )
        if "FINISHED" not in res:
            raise HandlerError("ERR_INTERNAL", f"save_as_mainfile failed for '{resolved.name}'.")
        return {
            "direction": direction,
            "format": "blend",
            "path": str(resolved),
            "bytes": resolved.stat().st_size,
            "sha256": _sha256_file(resolved),
            "saved_as_copy": is_copy,
        }

    if direction == "export":
        op = compat.resolve_io_operator("export", fmt)
        kwargs, warnings = _export_kwargs(
            fmt,
            str(resolved),
            use_selection=(targets is not None),
            apply_modifiers=apply_modifiers,
            up_axis=up_axis,
            scale=scale,
        )
        with _isolated_selection(targets) as exported_names:
            with window_override():
                res = compat.call_operator_filtered(op, **kwargs)
        if "FINISHED" not in res or not resolved.exists():
            raise HandlerError("ERR_INTERNAL", f"Export operator for '{fmt}' failed.")
        out: dict[str, Any] = {
            "direction": direction,
            "format": fmt,
            "path": str(resolved),
            "bytes": resolved.stat().st_size,
            "sha256": _sha256_file(resolved),
            "exported_objects": exported_names,
        }
        if warnings:
            out["warnings"] = warnings
        return out

    if direction == "import":
        if fmt == "blend":
            imported = _append_from_blend(resolved, targets)
            return {
                "direction": direction,
                "format": "blend",
                "path": str(resolved),
                "imported_objects": imported,
            }

        op = compat.resolve_io_operator("import", fmt)
        before_names = set(bpy.data.objects.keys())
        kwargs = _import_kwargs(fmt, str(resolved), up_axis=up_axis, scale=scale)
        with window_override():
            res = compat.call_operator_filtered(op, **kwargs)
        if "FINISHED" not in res:
            raise HandlerError("ERR_INTERNAL", f"Import operator for '{fmt}' failed.")

        imported = sorted(set(bpy.data.objects.keys()) - before_names)
        return {
            "direction": direction,
            "format": fmt,
            "path": str(resolved),
            "imported_objects": imported,
        }

    raise HandlerError("ERR_VALIDATION", f"Unknown io.transfer direction '{direction}'.")