from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Callable

import bpy

from . import compat
from .transaction import reset_agent_undo_ledger

CtxChangeCallback = Callable[[int, dict[str, Any]], None]


def _r4(val: float) -> float:
    q = round(float(val), 4)
    return 0.0 if q == 0.0 else q


def _vec3(seq: Any) -> list[float]:
    return [_r4(seq[0]), _r4(seq[1]), _r4(seq[2])]


def _collect_view3d_snapshot() -> dict[str, Any] | None:
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return None
    for win in wm.windows:
        screen = getattr(win, "screen", None)
        if screen is None:
            continue
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            r3d = getattr(space, "region_3d", None) if space is not None else None
            if r3d is None:
                continue
            persp = getattr(r3d, "view_perspective", "PERSP")
            if persp not in ("PERSP", "ORTHO", "CAMERA"):
                persp = "PERSP"
            try:
                view_mat = r3d.view_matrix.inverted()
            except ValueError:
                return None
            return {
                "persp": persp,
                "loc": _vec3(view_mat.translation),
                "target": _vec3(r3d.view_location),
                "dist": _r4(max(0.0, float(r3d.view_distance))),
            }
    return None


class ContextWatcher:
    """Tracks ambient Blender state, computes revision hashes, and pushes debounced updates."""

    def __init__(
        self,
        *,
        on_change: CtxChangeCallback | None = None,
        max_selected: int = 10,
        debounce_s: float = 0.15,
    ) -> None:
        self._on_change = on_change
        self._max_selected = max(1, int(max_selected))
        self._debounce_s = max(0.02, float(debounce_s))

        self._rev: int = 0
        self._last_hash: str = ""
        self._last_ctx: dict[str, Any] | None = None
        self._dirty: bool = True
        self._dirty_since: float = 0.0
        self._registered: bool = False
        self._msgbus_owner = object()

        persistent = getattr(getattr(bpy.app, "handlers", None), "persistent", None)

        def _wrap_persistent(fn: Callable[..., Any]) -> Callable[..., Any]:
            return persistent(fn) if callable(persistent) else fn

        self._depsgraph_cb = _wrap_persistent(lambda _scene=None, _depsgraph=None: self._on_depsgraph(_scene, _depsgraph))
        self._undo_redo_cb = _wrap_persistent(lambda _scene=None: self._on_undo_redo(_scene))
        self._load_post_cb = _wrap_persistent(lambda _filepath=None: self._on_load_post(_filepath))
        self._msgbus_cb = _wrap_persistent(lambda: self._mark_dirty())

    @property
    def rev(self) -> int:
        return self._rev

    def register(self) -> None:
        if self._registered:
            return
        self._registered = True

        # Initial baseline snapshot
        self.refresh(notify=False)

        # App handlers
        self._append_handler(bpy.app.handlers.depsgraph_update_post, self._depsgraph_cb)
        self._append_handler(bpy.app.handlers.undo_post, self._undo_redo_cb)
        self._append_handler(bpy.app.handlers.redo_post, self._undo_redo_cb)
        self._append_handler(bpy.app.handlers.load_post, self._load_post_cb)

        # Msgbus subscriptions for UI interactions (selection, mode, frame)
        if hasattr(bpy, "msgbus"):
            for key in (
                (bpy.types.LayerObjects, "active"),
                (bpy.types.Object, "mode"),
                (bpy.types.Scene, "frame_current"),
            ):
                try:
                    try:
                        bpy.msgbus.subscribe_rna(
                            key=key,
                            owner=self._msgbus_owner,
                            args=(),
                            notify=self._msgbus_cb,
                            options={"PERSISTENT"},
                        )
                    except TypeError:
                        bpy.msgbus.subscribe_rna(
                            key=key,
                            owner=self._msgbus_owner,
                            args=(),
                            notify=self._msgbus_cb,
                        )
                except Exception:
                    pass

    def unregister(self) -> None:
        if not self._registered:
            return
        self._registered = False

        self._remove_handler(bpy.app.handlers.depsgraph_update_post, self._depsgraph_cb)
        self._remove_handler(bpy.app.handlers.undo_post, self._undo_redo_cb)
        self._remove_handler(bpy.app.handlers.redo_post, self._undo_redo_cb)
        self._remove_handler(bpy.app.handlers.load_post, self._load_post_cb)

        if hasattr(bpy, "msgbus"):
            try:
                bpy.msgbus.clear_by_owner(self._msgbus_owner)
            except Exception:
                pass

    def snapshot(self, *, force_refresh: bool = False) -> dict[str, Any]:
        if force_refresh or self._last_ctx is None or self._dirty:
            self.refresh(notify=False)
        assert self._last_ctx is not None
        return dict(self._last_ctx)

    def refresh(self, *, notify: bool = True, force_bump: bool = False) -> tuple[int, dict[str, Any]]:
        """Collects ambient Blender context, bumps rev on change, and optionally broadcasts."""
        body = self._collect_state()
        digest = hashlib.sha1(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        changed = digest != self._last_hash
        if self._last_ctx is None:
            self._last_hash = digest
            self._last_ctx = {"rev": self._rev, **body}
            self._dirty = False
            return self._rev, dict(self._last_ctx)

        if changed or force_bump:
            self._rev += 1
            self._last_hash = digest
            self._last_ctx = {"rev": self._rev, **body}
            self._dirty = False
            if notify and self._on_change is not None:
                try:
                    self._on_change(self._rev, dict(self._last_ctx))
                except Exception:
                    pass
        else:
            self._dirty = False

        return self._rev, dict(self._last_ctx)

    def poll_if_due(self) -> None:
        """Called periodically from IPCServer's main-thread timer pump."""
        if not self._dirty:
            return
        if (time.monotonic() - self._dirty_since) < self._debounce_s:
            return
        self.refresh(notify=True)

    # ------------------------------------------------------------------
    # Internal collectors & Blender callbacks
    # ------------------------------------------------------------------

    def _collect_state(self) -> dict[str, Any]:
        scene = getattr(bpy.context, "scene", None)
        scenes = getattr(bpy.data, "scenes", None)
        if scene is None and scenes is not None and len(scenes) > 0:
            scene = scenes[0]

        vl = getattr(bpy.context, "view_layer", None)
        if vl is None and scene is not None and len(scene.view_layers) > 0:
            vl = scene.view_layers[0]

        mode = str(getattr(bpy.context, "mode", "OBJECT") or "OBJECT")

        active_obj = None
        selected_names: list[str] = []
        if vl is not None:
            active_obj = vl.objects.active
            for o in vl.objects:
                try:
                    is_sel = o.select_get(view_layer=vl)
                except TypeError:
                    is_sel = o.select_get()
                if is_sel:
                    selected_names.append(o.name)

        active_summary: dict[str, Any] | None = None
        if active_obj is not None:
            active_summary = {
                "name": active_obj.name,
                "type": active_obj.type,
                "dims": _vec3(active_obj.dimensions),
                "loc": _vec3(active_obj.location),
                "scale_applied": compat.is_scale_applied(active_obj),
            }

        active_col_name: str | None = None
        layer_col = getattr(bpy.context, "collection", None)
        if layer_col is not None:
            active_col_name = layer_col.name
        elif scene is not None and scene.collection is not None:
            active_col_name = scene.collection.name

        cursor = [0.0, 0.0, 0.0]
        frame = 1
        unit_system = "METRIC"
        unit_scale = 1.0
        if scene is not None:
            cursor = _vec3(scene.cursor.location)
            frame = int(scene.frame_current)
            us = getattr(scene.unit_settings, "system", "METRIC")
            unit_system = us if us in ("NONE", "METRIC", "IMPERIAL") else "METRIC"
            raw_scale = float(getattr(scene.unit_settings, "scale_length", 1.0) or 1.0)
            if raw_scale > 0.0:
                rounded = _r4(raw_scale)
                unit_scale = rounded if rounded > 0.0 else raw_scale
            else:
                unit_scale = 1.0

        return {
            "mode": mode,
            "active": active_summary,
            "selected": selected_names[: self._max_selected],
            "selected_total": len(selected_names),
            "collection": active_col_name,
            "cursor": cursor,
            "frame": frame,
            "unit_system": unit_system,
            "unit_scale": unit_scale,
            "view3d": _collect_view3d_snapshot(),
        }

    def _mark_dirty(self) -> None:
        if not self._dirty:
            self._dirty_since = time.monotonic()
        self._dirty = True

    def _on_depsgraph(self, _scene: Any = None, _depsgraph: Any = None) -> None:
        self._mark_dirty()

    def _on_undo_redo(self, _scene: Any = None) -> None:
        self._mark_dirty()

    def _on_load_post(self, _filepath: Any = None) -> None:
        reset_agent_undo_ledger()
        self._mark_dirty()

    @staticmethod
    def _append_handler(handler_list: list[Any], fn: Any) -> None:
        if fn not in handler_list:
            handler_list.append(fn)

    @staticmethod
    def _remove_handler(handler_list: list[Any], fn: Any) -> None:
        try:
            handler_list.remove(fn)
        except ValueError:
            pass
