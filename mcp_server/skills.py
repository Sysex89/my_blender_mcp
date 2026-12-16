from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, field_validator

from .config import ServerConfig, ToolsetName
from .schemas.common import StrictModel

_SKILL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?(.*)\Z", re.DOTALL)


class SkillMetadata(StrictModel):
    id: str = Field(min_length=2, max_length=64)
    summary: str = Field(min_length=8, max_length=240)
    aliases: list[str] = Field(default_factory=list, max_length=32)
    requires_toolsets: list[ToolsetName] = Field(min_length=1)
    object_types: list[str] = Field(
        default_factory=list,
        description="Blender object types where this skill is most relevant (empty = any).",
    )
    min_blender: tuple[int, int] = (4, 2)
    mutating: bool = True

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not _SKILL_ID_RE.match(value):
            raise ValueError(f"Invalid skill id '{value}': use lowercase alphanumeric, '_' or '-'.")
        return value

    @field_validator("aliases")
    @classmethod
    def _normalize_aliases(cls, value: list[str]) -> list[str]:
        return [a.strip().lower() for a in value if a.strip()]

    @field_validator("object_types")
    @classmethod
    def _normalize_object_types(cls, value: list[str]) -> list[str]:
        return [t.strip().upper() for t in value if t.strip()]

    @field_validator("min_blender", mode="before")
    @classmethod
    def _parse_min_blender(cls, value: Any) -> tuple[int, int]:
        if isinstance(value, bool):
            raise ValueError(f"min_blender must be 'major.minor' or [major, minor], got {value!r}")
        if isinstance(value, int):
            return (value, 0)
        if isinstance(value, float):
            parts = [int(p) for p in str(value).split(".")[:2]]
            return (parts[0], parts[1] if len(parts) > 1 else 0)
        if isinstance(value, str):
            parts = [int(p) for p in value.strip().split(".")[:2]]
            if len(parts) == 1:
                return (parts[0], 0)
            return (parts[0], parts[1])
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            return (int(value[0]), int(value[1]))
        raise ValueError(f"min_blender must be 'major.minor' or [major, minor], got {value!r}")


@dataclass(frozen=True)
class SkillDocument:
    meta: SkillMetadata
    body: str
    source_path: Path

    @property
    def uri(self) -> str:
        return f"blender://skills/{self.meta.id}"


def parse_skill_file(path: Path) -> SkillDocument:
    raw = path.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        raise ValueError(f"Skill file '{path}' is missing YAML frontmatter delimited by '---'.")

    fm_raw, body = match.group(1), match.group(2).strip()
    fm_data = yaml.safe_load(fm_raw)
    if not isinstance(fm_data, dict):
        raise ValueError(f"Skill frontmatter in '{path}' must be a YAML mapping.")

    meta = SkillMetadata.model_validate(fm_data)
    return SkillDocument(meta=meta, body=body, source_path=path)


def _version_ge(current: list[int] | tuple[int, ...], minimum: tuple[int, int]) -> bool:
    cur_major = int(current[0]) if len(current) >= 1 else 0
    cur_minor = int(current[1]) if len(current) >= 2 else 0
    return (cur_major, cur_minor) >= minimum


class SkillRegistry:
    """Loads, validates, filters, and serves Markdown workflow playbooks."""

    def __init__(
        self,
        bundled_dir: Path | None = None,
        extra_dirs: list[Path] | None = None,
    ) -> None:
        self._bundled_dir = bundled_dir or (Path(__file__).resolve().parent / "skills")
        self._extra_dirs = list(extra_dirs or [])
        self._skills: dict[str, SkillDocument] = {}
        self._alias_index: dict[str, list[str]] = {}
        self.reload()

    def reload(self) -> None:
        loaded: dict[str, SkillDocument] = {}
        dirs: list[Path] = [self._bundled_dir, *self._extra_dirs]

        for directory in dirs:
            if not directory.exists() or not directory.is_dir():
                continue
            for md_path in sorted(directory.glob("*.md")):
                try:
                    doc = parse_skill_file(md_path)
                except (OSError, ValueError, yaml.YAMLError) as exc:
                    print(f"[blender-mcp] skipping invalid skill '{md_path}': {exc}", file=sys.stderr)
                    continue
                loaded[doc.meta.id] = doc

        alias_map: dict[str, list[str]] = {}
        for skill_id, doc in loaded.items():
            for alias in doc.meta.aliases:
                alias_map.setdefault(alias, []).append(skill_id)

        self._skills = loaded
        self._alias_index = alias_map

    def _is_eligible(
        self,
        doc: SkillDocument,
        cfg: ServerConfig,
        blender_version: list[int] | None,
    ) -> bool:
        if cfg.read_only and doc.meta.mutating:
            return False
        if not set(doc.meta.requires_toolsets).issubset(set(cfg.enabled_toolsets)):
            return False
        if blender_version is not None and not _version_ge(blender_version, doc.meta.min_blender):
            return False
        return True

    def _context_score(self, doc: SkillDocument, active_ctx: dict[str, Any] | None) -> int:
        if not active_ctx:
            return 0
        active = active_ctx.get("active")
        if not isinstance(active, dict):
            return 0
        obj_type = str(active.get("type") or "").upper()
        if doc.meta.object_types and obj_type in doc.meta.object_types:
            return 2
        if not doc.meta.object_types:
            return 1
        return 0

    def list_eligible(
        self,
        cfg: ServerConfig,
        *,
        blender_version: list[int] | None = None,
        active_ctx: dict[str, Any] | None = None,
    ) -> list[tuple[SkillDocument, bool]]:
        """Returns [(doc, is_context_relevant), ...] sorted by ambient relevance then id."""
        scored: list[tuple[int, str, SkillDocument]] = []
        for doc in self._skills.values():
            if not self._is_eligible(doc, cfg, blender_version):
                continue
            score = self._context_score(doc, active_ctx)
            scored.append((score, doc.meta.id, doc))

        scored.sort(key=lambda row: (-row[0], row[1]))
        return [(doc, score >= 2) for score, _, doc in scored]

    def get(
        self,
        skill_id_or_alias: str,
        cfg: ServerConfig | None = None,
        *,
        blender_version: list[int] | None = None,
    ) -> SkillDocument | None:
        key = skill_id_or_alias.strip().lower()
        doc = self._skills.get(key)
        if doc is None:
            matched_ids = self._alias_index.get(key)
            if matched_ids and len(matched_ids) == 1:
                doc = self._skills.get(matched_ids[0])
        if doc is None:
            return None
        if cfg is not None and not self._is_eligible(doc, cfg, blender_version):
            return None
        return doc

    def search(
        self,
        query: str,
        cfg: ServerConfig,
        *,
        blender_version: list[int] | None = None,
        active_ctx: dict[str, Any] | None = None,
        limit: int = 5,
    ) -> list[SkillDocument]:
        """Deterministic lexical + alias scorer (drop-in seam for SQLite FTS5 if N grows > 50)."""
        tokens = [t for t in re.split(r"[^a-z0-9]+", query.lower()) if t]
        if not tokens:
            return [doc for doc, _ in self.list_eligible(cfg, blender_version=blender_version, active_ctx=active_ctx)][:limit]

        ranked: list[tuple[int, str, SkillDocument]] = []
        for doc, is_rel in self.list_eligible(cfg, blender_version=blender_version, active_ctx=active_ctx):
            score = 2 if is_rel else 0
            hay_id = doc.meta.id.lower()
            hay_summary = doc.meta.summary.lower()
            aliases = doc.meta.aliases
            matched_token = False

            for tok in tokens:
                if tok == hay_id or tok in aliases:
                    score += 6
                    matched_token = True
                elif any(tok in a for a in aliases) or tok in hay_id:
                    score += 3
                    matched_token = True
                elif tok in hay_summary:
                    score += 1
                    matched_token = True

            if matched_token and score > 0:
                ranked.append((score, doc.meta.id, doc))

        ranked.sort(key=lambda row: (-row[0], row[1]))
        return [doc for _, _, doc in ranked[:limit]]

    def render_index(
        self,
        cfg: ServerConfig,
        *,
        blender_version: list[int] | None = None,
        active_ctx: dict[str, Any] | None = None,
    ) -> str:
        """Serializes blender://skills/index according to cfg.compact."""
        eligible = self.list_eligible(cfg, blender_version=blender_version, active_ctx=active_ctx)
        active_type = None
        if isinstance(active_ctx, dict) and isinstance(active_ctx.get("active"), dict):
            active_type = active_ctx["active"].get("type")

        entries: list[dict[str, Any]] = []
        for doc, is_rel in eligible:
            item: dict[str, Any] = {
                "id": doc.meta.id,
                "uri": doc.uri,
                "summary": doc.meta.summary,
                "aliases": doc.meta.aliases,
            }
            if is_rel:
                item["relevant"] = True
            entries.append(item)

        payload: dict[str, Any] = {
            "count": len(entries),
            "skills": entries,
        }
        if active_type:
            payload["active_object_type"] = active_type

        if cfg.compact:
            return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        return json.dumps(payload, indent=2, ensure_ascii=False)