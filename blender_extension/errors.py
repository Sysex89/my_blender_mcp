from __future__ import annotations

from typing import Any


class HandlerError(Exception):
    """Structured domain error mapped directly to MCP ErrorDetail."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        hint: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.details = details


class SpatialAssertionError(HandlerError):
    """Raised when SpatialAssertions fail; triggers AgentUndoTransaction rollback."""

    def __init__(self, failures: list[dict[str, Any]], report: dict[str, Any]) -> None:
        summary = "; ".join(f"{f['target']}.{f['rule']} ({f['actual']} vs {f['expected']})" for f in failures[:3])
        if len(failures) > 3:
            summary += f" (+{len(failures) - 3} more)"
        super().__init__(
            code="ERR_ASSERTION_FAILED",
            message=f"Spatial verification failed: {summary}",
            hint="Inspect details.failures and details.report; scene changes were rolled back.",
            details={"failures": failures, "report": report},
        )