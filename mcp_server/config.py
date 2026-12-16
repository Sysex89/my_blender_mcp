from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Any, Literal
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


ToolsetName = Literal[
    "core", "mesh", "curve", "rigging", "anim", "nodes", "uv", "verify", "vision", "io"
]


class ServerConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BLENDER_MCP_", extra="forbid")

    # --- Transport & IPC ---
    transport: Literal["stdio", "streamable-http"] = "stdio"
    http_host: str = "127.0.0.1"
    http_port: int = Field(default=8765, ge=1024, le=65535)
    stateless_http: bool = Field(
        default=False,
        description="Run Streamable HTTP in stateless mode (no server-side HTTP session state).",
    )
    ipc_endpoint: str = Field(
        default="auto",
        description="'auto' resolves $XDG_RUNTIME_DIR/blender-mcp.sock on POSIX or tcp://127.0.0.1:0 lockfile on Windows.",
    )
    auth_token_file: Path | None = None
    connect_timeout_s: float = Field(default=5.0, gt=0.0)
    op_timeout_s: float = Field(default=15.0, gt=0.0)
    batch_timeout_s: float = Field(default=60.0, gt=0.0)

    # --- Headless / CI Auto-Spawn ---
    headless_blender_bin: Path | None = Field(
        default=None,
        description="If set and no live GUI Blender socket exists, spawn `blender --background` on demand.",
    )
    headless_startup_blend: Path | None = None

    # --- Compaction & Token Budgets ---
    compact: bool = Field(default=True, description="CLI: --compact")
    float_precision: int = Field(default=4, ge=1, le=8)
    max_list_items: int = Field(default=25, ge=5, le=500)
    max_selected_ctx: int = Field(default=10, ge=1, le=100)
    ctx_delivery: Literal["both", "piggyback", "resource_push", "none"] = "both"
    max_capture_px: int = Field(default=768, ge=128, le=2048)
    default_capture_format: Literal["webp", "jpeg", "png"] = "webp"

    # --- Safety, Concurrency & Resource Guardrails ---
    read_only: bool = Field(
        default=False,
        description="Exposes only scene.inspect, spatial.verify, viewport.capture, and history.undo(inspect_stack).",
    )
    require_expected_rev: bool = Field(
        default=False,
        description="Force optimistic concurrency rev check on every mutating call.",
    )
    undo_guard: Literal["agent_only", "any", "disabled"] = "agent_only"
    workspace_roots: Annotated[list[Path], NoDecode] = Field(
        default_factory=list,
        description="Strict directory jail for io.transfer. Empty disables io.transfer.",
    )
    max_batch_steps: int = Field(default=32, ge=1, le=128)
    max_mesh_verts: int = Field(
        default=250_000,
        ge=1_000,
        description="Rejects mesh creation / subsurf / remesh ops predicted to exceed this vertex budget.",
    )
    max_bones_per_armature: int = Field(default=512, ge=16, le=4096)
    max_keyframes_per_call: int = Field(default=1024, ge=16, le=10_000)
    disallow_ops_fallback: bool = Field(
        default=False,
        description="Fail instead of invoking bpy.ops helpers (useful for strict headless/background runs).",
    )

    # --- Tool Surface, Skills & Client Compatibility ---
    enabled_toolsets: list[ToolsetName] = Field(
        default_factory=lambda: [
            "core", "mesh", "curve", "rigging", "anim", "nodes", "uv", "verify", "vision", "io"
        ]
    )
    skills_dirs: list[Path] = Field(
        default_factory=list,
        description="Extra directories of user Markdown playbooks merged with bundled skills.",
    )
    flatten_json_schema: bool = Field(
        default=True,
        description="Inline $defs/$ref and strip unsupported keywords for stricter MCP/LLM tool-calling parsers.",
    )
    emit_structured_content: bool = Field(
        default=True,
        description="Expose outputSchema on tools and emit structuredContent alongside TextContent (MCP 2025/2026).",
    )

    # --- Observability & Testing ---
    audit_log: Path | None = Field(
        default=None,
        description="Append JSONL audit records (timestamp, op, rev, duration_ms, ok, rolled_back).",
    )
    dry_run_validate: bool = Field(
        default=False,
        description="Validate Pydantic schemas and batch bindings without dispatching to Blender.",
    )
    compat_profile_override: Literal["auto", "4.2", "4.5", "5.0", "5.2"] = "auto"

    @field_validator("workspace_roots", mode="before")
    @classmethod
    def _parse_workspace_roots(cls, value: Any) -> Any:
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [Path(str(p)) for p in parsed if str(p).strip()]
            return [Path(p.strip()) for p in raw.split(os.pathsep) if p.strip()]
        return value