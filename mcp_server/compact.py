from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from .schemas.common import ActiveContext, ContextUnchanged, ToolResponse

if TYPE_CHECKING:
    from .config import ServerConfig

# Empty lists under these keys carry semantic proof that a check ran with 0 hits
DEFAULT_PRESERVE_EMPTY_KEYS: frozenset[str] = frozenset(
    {
        "intersections",
        "pairs",
        "steps",
        "selected",
        "issues",
        "missing_files",
    }
)


@dataclass(frozen=True)
class CompactOptions:
    enabled: bool = True
    float_precision: int = 4
    max_list_items: int = 25
    max_selected_ctx: int = 10
    ctx_delivery: str = "both"  # "both" | "piggyback" | "resource_push" | "none"
    preserve_empty_keys: frozenset[str] = field(default=DEFAULT_PRESERVE_EMPTY_KEYS)

    @classmethod
    def from_config(cls, cfg: ServerConfig) -> CompactOptions:
        return cls(
            enabled=cfg.compact,
            float_precision=cfg.float_precision,
            max_list_items=cfg.max_list_items,
            max_selected_ctx=cfg.max_selected_ctx,
            ctx_delivery=cfg.ctx_delivery,
        )


def quantize_float(value: float, precision: int) -> float | None:
    """Round finite floats, clamp tiny residuals and -0.0 to 0.0."""
    if not math.isfinite(value):
        return None
    q = round(value, precision)
    if q == 0.0:
        return 0.0  # Eliminates -0.0 from Blender matrices
    return q


def _is_numeric_vector(seq: list[Any]) -> bool:
    """True for Vec2/Vec3/Vec4 or flat 4x4 matrices (never truncate)."""
    if not seq or len(seq) > 16:
        return False
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in seq)


def _strip_none_recursive(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _strip_none_recursive(v) for k, v in val.items() if v is not None}
    if isinstance(val, list):
        return [_strip_none_recursive(x) for x in val]
    return val


class CompactSerializer:
    """Session-scoped response serializer with float quantization and ctx delta collapsing."""

    def __init__(self, options: CompactOptions) -> None:
        self.opts = options
        self._last_sent_rev: int | None = None

    def reset_session(self) -> None:
        """Call on Blender reconnect or .blend reload to force full context on next response."""
        self._last_sent_rev = None

    def note_pushed_rev(self, rev: int) -> None:
        """Optionally sync when the MCP host acknowledges a resource push."""
        self._last_sent_rev = rev

    def serialize_dict(
        self,
        resp: ToolResponse[Any],
        *,
        force_full_ctx: bool = False,
    ) -> dict[str, Any]:
        payload = resp.model_dump(mode="python")

        # 1. Context delivery & revision delta collapsing
        payload["ctx"] = self._shape_context(
            resp=resp,
            force_full_ctx=force_full_ctx,
        )

        # 2. Compact error object: keep actionable fields only
        if resp.ok:
            payload.pop("error", None)
        else:
            payload.pop("data", None)

        if not self.opts.enabled:
            return _strip_none_recursive(payload)

        return self._compact_mapping(payload)

    def serialize_json(
        self,
        resp: ToolResponse[Any],
        *,
        force_full_ctx: bool = False,
    ) -> str:
        data = self.serialize_dict(resp, force_full_ctx=force_full_ctx)
        if self.opts.enabled:
            return json.dumps(data, separators=(",", ":"), ensure_ascii=False)
        return json.dumps(data, indent=2, ensure_ascii=False)

    def to_mcp_payload(
        self,
        resp: ToolResponse[Any],
        *,
        force_full_ctx: bool = False,
    ) -> tuple[dict[str, Any], str, bool]:
        """Returns (structured_dict, text_payload, is_error) in a single pass."""
        data = self.serialize_dict(resp, force_full_ctx=force_full_ctx)
        if self.opts.enabled:
            text = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
        else:
            text = json.dumps(data, indent=2, ensure_ascii=False)
        return data, text, (not resp.ok)

    def to_mcp_tool_result(
        self,
        resp: ToolResponse[Any],
        *,
        force_full_ctx: bool = False,
    ) -> tuple[str, bool]:
        """Returns (text_payload, is_error) ensuring MCP protocol isError matches resp.ok."""
        _data, text, is_error = self.to_mcp_payload(resp, force_full_ctx=force_full_ctx)
        return text, is_error

    def _shape_context(
        self,
        resp: ToolResponse[Any],
        force_full_ctx: bool,
    ) -> dict[str, Any] | None:
        if self.opts.ctx_delivery in ("none", "resource_push"):
            return None
        if resp.ctx is None:
            return None

        # Always emit full context when optimistic concurrency rejected a stale call
        stale_error = resp.error is not None and resp.error.code == "ERR_STALE_CONTEXT"
        must_emit_full = force_full_ctx or stale_error

        if isinstance(resp.ctx, ContextUnchanged):
            return {"rev": resp.ctx.rev, "unchanged": True}

        if isinstance(resp.ctx, ActiveContext):
            if not must_emit_full and self._last_sent_rev == resp.ctx.rev:
                return {"rev": resp.ctx.rev, "unchanged": True}

            self._last_sent_rev = resp.ctx.rev
            ctx_dict = resp.ctx.model_dump(mode="python")

            # Enforce selected list cap from ServerConfig
            selected = ctx_dict.get("selected") or []
            if len(selected) > self.opts.max_selected_ctx:
                ctx_dict["selected"] = selected[: self.opts.max_selected_ctx]

            # In compact mode, omit default metric 1.0 unit metadata unless non-default
            if self.opts.enabled:
                if ctx_dict.get("unit_system") == "METRIC" and ctx_dict.get("unit_scale") == 1.0:
                    ctx_dict.pop("unit_system", None)
                    ctx_dict.pop("unit_scale", None)

            return ctx_dict

        return None

    def _compact_value(self, value: Any, key: str | None = None) -> Any:
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, float):
            return quantize_float(value, self.opts.float_precision)
        if isinstance(value, int) or isinstance(value, str):
            return value
        if isinstance(value, tuple):
            value = list(value)
        if isinstance(value, list):
            return self._compact_list(value, key=key)
        if isinstance(value, dict):
            return self._compact_mapping(value)
        return value

    def _compact_list(self, items: list[Any], key: str | None = None) -> Any:
        if not items:
            return []

        if _is_numeric_vector(items):
            return [
                quantize_float(x, self.opts.float_precision) if isinstance(x, float) else x
                for x in items
            ]

        total = len(items)
        limit = self.opts.max_list_items
        if total > limit and key != "selected":
            sliced = [self._compact_value(x) for x in items[:limit]]
            return {
                "items": sliced,
                "total": total,
                "truncated": True,
            }

        return [self._compact_value(x) for x in items]

    def _compact_mapping(self, mapping: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in mapping.items():
            if v is None:
                continue
            compacted = self._compact_value(v, key=k)
            if compacted is None:
                continue
            if compacted == {} and k not in self.opts.preserve_empty_keys:
                continue
            if compacted == [] and k not in self.opts.preserve_empty_keys:
                continue
            # Strip rolled_back=False noise on non-mutating errors
            if k == "rolled_back" and compacted is False:
                continue
            out[k] = compacted
        return out