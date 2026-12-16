from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import bpy

from .errors import HandlerError

_UNDO_GUARD: str = "agent_only"  # "agent_only" | "any" | "disabled"
_AGENT_UNDO_STACK: list[str] = []
_AGENT_REDO_STACK: list[str] = []
_TX_DEPTH: int = 0


def set_undo_guard(policy: str) -> None:
    global _UNDO_GUARD
    if policy not in ("agent_only", "any", "disabled"):
        raise HandlerError("ERR_VALIDATION", f"Invalid undo_guard policy '{policy}'.")
    _UNDO_GUARD = policy


def get_undo_guard() -> str:
    return _UNDO_GUARD


def reset_agent_undo_ledger() -> None:
    """Clears the in-memory agent undo ledger (e.g., on file load)."""
    _AGENT_UNDO_STACK.clear()
    _AGENT_REDO_STACK.clear()


@contextmanager
def window_override(*, area_type: str = "VIEW_3D", pin_scene: bool = True, **extra: Any) -> Iterator[None]:
    """Provides a safe bpy.context.temp_override for operators in both GUI and headless runs.

    pin_scene=False leaves scene and view_layer to resolve from the window; see undo_context().
    """
    wm = getattr(bpy.context, "window_manager", None)
    win = getattr(bpy.context, "window", None)
    if win is None and wm is not None and len(wm.windows) > 0:
        win = wm.windows[0]

    override: dict[str, Any] = {}
    if win is not None:
        override["window"] = win
        screen = getattr(win, "screen", None)
        if screen is not None:
            override["screen"] = screen
            chosen_area = None
            for area in screen.areas:
                if area.type == area_type:
                    chosen_area = area
                    break
            if chosen_area is None and len(screen.areas) > 0:
                chosen_area = screen.areas[0]
            if chosen_area is not None:
                override["area"] = chosen_area
                chosen_region = None
                for region in chosen_area.regions:
                    if region.type == "WINDOW":
                        chosen_region = region
                        break
                if chosen_region is None and len(chosen_area.regions) > 0:
                    chosen_region = chosen_area.regions[0]
                if chosen_region is not None:
                    override["region"] = chosen_region
        if pin_scene and getattr(win, "scene", None) is not None:
            override["scene"] = win.scene
        if pin_scene and getattr(win, "view_layer", None) is not None:
            override["view_layer"] = win.view_layer
    elif pin_scene:
        if getattr(bpy.context, "scene", None) is not None:
            override["scene"] = bpy.context.scene
        if getattr(bpy.context, "view_layer", None) is not None:
            override["view_layer"] = bpy.context.view_layer

    for k, v in extra.items():
        if v is not None:
            override[k] = v

    if override and hasattr(bpy.context, "temp_override"):
        with bpy.context.temp_override(**override):
            yield
    else:
        yield


def undo_context() -> Any:
    """Context for bpy.ops.ed.undo/redo.

    Memfile undo and redo rebuild the Scene and ViewLayer data. A temp_override that pins
    them keeps pointers to the freed data and Blender segfaults inside the operator.
    """
    return window_override(pin_scene=False)


class AgentUndoTransaction:
    """Single-turn undo transaction with atomic rollback on unhandled exceptions."""

    def __init__(self, label: str, *, rollback_on_error: bool = True) -> None:
        clean = (label or "Operation").strip()
        self.label = clean if clean.startswith("Agent: ") else f"Agent: {clean}"
        self.rollback_on_error = bool(rollback_on_error)
        self.rolled_back = False
        self._is_outer = False

    def __enter__(self) -> AgentUndoTransaction:
        global _TX_DEPTH
        self._is_outer = _TX_DEPTH == 0
        _TX_DEPTH += 1

        if self._is_outer:
            # Normalize mode before recording mutations to avoid Edit/Memfile undo splits.
            if getattr(bpy.context, "mode", "OBJECT") != "OBJECT":
                try:
                    with window_override():
                        bpy.ops.object.mode_set("EXEC_DEFAULT", False, mode="OBJECT")
                except Exception:
                    pass
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        global _TX_DEPTH
        _TX_DEPTH = max(0, _TX_DEPTH - 1)

        if not self._is_outer:
            return False

        if exc_type is None:
            pushed = False
            try:
                with window_override():
                    res = bpy.ops.ed.undo_push(message=self.label)
                    pushed = res is None or "FINISHED" in res
            except Exception:
                pushed = False
            if pushed:
                _AGENT_UNDO_STACK.append(self.label)
                _AGENT_REDO_STACK.clear()
            return False

        if self.rollback_on_error:
            try:
                with undo_context():
                    if getattr(bpy.context, "mode", "OBJECT") != "OBJECT":
                        try:
                            bpy.ops.object.mode_set("EXEC_DEFAULT", False, mode="OBJECT")
                        except Exception:
                            pass
                    bpy.ops.ed.undo_push(message="__agent_rollback_tmp")
                    res = bpy.ops.ed.undo()
                    if "FINISHED" in res:
                        self.rolled_back = True
                        _AGENT_REDO_STACK.clear()
            except Exception:
                self.rolled_back = False

            if self.rolled_back and exc_val is not None:
                try:
                    setattr(exc_val, "rolled_back", True)
                except Exception:
                    pass
        else:
            pushed = False
            try:
                with window_override():
                    res = bpy.ops.ed.undo_push(message=self.label)
                    pushed = res is None or "FINISHED" in res
            except Exception:
                pushed = False
            if pushed:
                _AGENT_UNDO_STACK.append(self.label)
                _AGENT_REDO_STACK.clear()

        return False


def _normalize_to_object_mode() -> None:
    if getattr(bpy.context, "mode", "OBJECT") != "OBJECT":
        try:
            bpy.ops.object.mode_set("EXEC_DEFAULT", False, mode="OBJECT")
        except Exception:
            pass


def handle_history_undo(args: dict[str, Any]) -> dict[str, Any]:
    action = str(args.get("action", "inspect_stack"))
    steps = int(args.get("steps", 1))
    allow_user_steps = bool(args.get("allow_user_steps", False))
    guard = str(args.get("_undo_guard") or _UNDO_GUARD)

    if action == "inspect_stack":
        return {
            "undo_guard": guard,
            "agent_undo_depth": len(_AGENT_UNDO_STACK),
            "agent_redo_depth": len(_AGENT_REDO_STACK),
            "undo_entries": list(reversed(_AGENT_UNDO_STACK[-20:])),
            "redo_entries": list(reversed(_AGENT_REDO_STACK[-20:])),
        }

    if steps < 1:
        raise HandlerError("ERR_VALIDATION", "steps must be >= 1.")

    if guard == "disabled":
        raise HandlerError(
            "ERR_UNDO_GUARD",
            "history.undo is disabled by server policy (undo_guard='disabled').",
        )

    if action == "undo":
        if guard == "agent_only" and steps > len(_AGENT_UNDO_STACK):
            raise HandlerError(
                "ERR_UNDO_GUARD",
                f"Requested {steps} undo step(s), but only {len(_AGENT_UNDO_STACK)} agent step(s) are on the stack.",
                hint="Server undo_guard='agent_only' forbids undoing user steps; inspect the undo stack first.",
            )
        if guard == "any" and not allow_user_steps and steps > len(_AGENT_UNDO_STACK):
            raise HandlerError(
                "ERR_UNDO_GUARD",
                f"Requested {steps} undo step(s), but only {len(_AGENT_UNDO_STACK)} agent step(s) are on the stack.",
                hint="Pass allow_user_steps=true (under undo_guard='any') or inspect the undo stack first.",
            )

        undone: list[str] = []
        applied = 0
        with undo_context():
            _normalize_to_object_mode()
            for _ in range(steps):
                if hasattr(bpy.ops.ed.undo, "poll") and not bpy.ops.ed.undo.poll():
                    break
                try:
                    res = bpy.ops.ed.undo()
                except RuntimeError:
                    break
                if "FINISHED" not in res:
                    break
                applied += 1
                if _AGENT_UNDO_STACK:
                    lbl = _AGENT_UNDO_STACK.pop()
                    _AGENT_REDO_STACK.append(lbl)
                    undone.append(lbl)
                else:
                    undone.append("<user_step>")

        return {
            "action": "undo",
            "steps_applied": applied,
            "undone": undone,
            "remaining_agent_steps": len(_AGENT_UNDO_STACK),
        }

    if action == "redo":
        if guard == "agent_only" and steps > len(_AGENT_REDO_STACK):
            raise HandlerError(
                "ERR_UNDO_GUARD",
                f"Requested {steps} redo step(s), but only {len(_AGENT_REDO_STACK)} agent redo step(s) are available.",
            )
        if guard == "any" and not allow_user_steps and steps > len(_AGENT_REDO_STACK):
            raise HandlerError(
                "ERR_UNDO_GUARD",
                f"Requested {steps} redo step(s), but only {len(_AGENT_REDO_STACK)} agent redo step(s) are available.",
                hint="Pass allow_user_steps=true (under undo_guard='any') to redo user steps.",
            )

        redone: list[str] = []
        applied = 0
        with undo_context():
            _normalize_to_object_mode()
            for _ in range(steps):
                if hasattr(bpy.ops.ed.redo, "poll") and not bpy.ops.ed.redo.poll():
                    break
                try:
                    res = bpy.ops.ed.redo()
                except RuntimeError:
                    break
                if "FINISHED" not in res:
                    break
                applied += 1
                if _AGENT_REDO_STACK:
                    lbl = _AGENT_REDO_STACK.pop()
                    _AGENT_UNDO_STACK.append(lbl)
                    redone.append(lbl)
                else:
                    redone.append("<user_step>")

        return {
            "action": "redo",
            "steps_applied": applied,
            "redone": redone,
            "remaining_redo_steps": len(_AGENT_REDO_STACK),
        }

    raise HandlerError("ERR_VALIDATION", f"Unknown history.undo action '{action}'.")
