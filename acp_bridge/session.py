from __future__ import annotations

import asyncio
import json
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from mcp_server.config import ServerConfig
from mcp_server.ipc_client import BlenderIPCClient, IPCClientError

from .client import ACPClient, ACPError

EventSink = Callable[[dict[str, Any]], Awaitable[None]]

READ_ONLY_BLENDER_TOOLS: frozenset[str] = frozenset(
    {
        "scene.inspect",
        "spatial.verify",
        "viewport.capture",
    }
)


@dataclass
class PendingPermission:
    perm_id: str
    params: dict[str, Any]
    future: asyncio.Future[dict[str, Any]]


@dataclass
class BlenderACPSessionManager:
    """Bridges an external ACP agent (e.g. `agy acp`), Blender's live IPC socket, and the sidecar UI."""

    agent_cmd: list[str]
    cwd: Path
    mcp_config: ServerConfig
    auto_approve_readonly: bool = True
    mcp_server_name: str = "blender"

    _subscribers: set[EventSink] = field(default_factory=set, init=False)
    _acp: ACPClient | None = field(default=None, init=False)
    _blender: BlenderIPCClient | None = field(default=None, init=False)
    _session_id: str | None = field(default=None, init=False)
    _timeline: list[dict[str, Any]] = field(default_factory=list, init=False)
    _pending_perms: dict[str, PendingPermission] = field(default_factory=dict, init=False)
    _turn_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _turn_active: bool = field(default=False, init=False)

    async def start(self) -> None:
        self._blender = BlenderIPCClient(
            config=self.mcp_config,
            on_ctx_changed=self._on_blender_ctx_changed,
            on_reconnect=self._on_blender_reconnect,
        )
        await self._blender.start()
        await self._ensure_acp_session()

    async def close(self) -> None:
        await self._cancel_pending_permissions()

        if self._acp is not None:
            await self._acp.close()
            self._acp = None
        if self._blender is not None:
            await self._blender.close()
            self._blender = None

    async def _cancel_pending_permissions(self) -> None:
        perms = list(self._pending_perms.values())
        self._pending_perms.clear()
        for perm in perms:
            if not perm.future.done():
                perm.future.set_result({"outcome": {"outcome": "cancelled"}})
            await self._broadcast(
                {"type": "permission_resolved", "perm_id": perm.perm_id, "option_id": None}
            )

    def subscribe(self, sink: EventSink) -> None:
        self._subscribers.add(sink)

    def unsubscribe(self, sink: EventSink) -> None:
        self._subscribers.discard(sink)

    def build_mcp_server_entry(self) -> dict[str, Any]:
        """Builds the ACP session/new mcpServers entry targeting this exact Blender instance."""
        args = ["-m", "mcp_server.server"]
        args.append("--compact" if self.mcp_config.compact else "--no-compact")
        if self.mcp_config.read_only:
            args.append("--read-only")

        resolved_ep = self._blender.resolved_ipc_endpoint if self._blender is not None else None
        if resolved_ep is not None:
            args.extend(["--ipc-endpoint", str(resolved_ep)])
        else:
            if self.mcp_config.ipc_endpoint:
                args.extend(["--ipc-endpoint", self.mcp_config.ipc_endpoint])
            if self.mcp_config.headless_blender_bin is not None:
                args.extend(["--headless-blender-bin", str(self.mcp_config.headless_blender_bin)])
            if self.mcp_config.headless_startup_blend is not None:
                args.extend(["--headless-startup-blend", str(self.mcp_config.headless_startup_blend)])
        for root in self.mcp_config.workspace_roots:
            args.extend(["--workspace-root", str(root)])

        return {
            "name": self.mcp_server_name,
            "command": sys.executable,
            "args": args,
            "env": [],
        }

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "type": "state_snapshot",
            "session_id": self._session_id,
            "agent_cmd": self.agent_cmd,
            "agent_info": self._acp.agent_info if self._acp else {},
            "agent_running": self._acp.running if self._acp else False,
            "blender_connected": self._blender.connected if self._blender else False,
            "blender_version": self._blender.blender_version if self._blender else None,
            "blender_rev": self._blender.latest_rev if self._blender else 0,
            "blender_ctx": self._blender.latest_ctx if self._blender else None,
            "turn_active": self._turn_active,
            "auto_approve_readonly": self.auto_approve_readonly,
            "timeline": list(self._timeline[-200:]),
            "pending_permissions": [
                {**p.params, "perm_id": p.perm_id} for p in self._pending_perms.values()
            ],
        }

    async def new_session(self) -> dict[str, Any]:
        if self._turn_active and self._session_id and self._acp and self._acp.running:
            await self._acp.cancel(self._session_id)
        await self._cancel_pending_permissions()
        async with self._turn_lock:
            self._timeline.clear()
            self._session_id = None
            await self._ensure_acp_session()
            snap = self.snapshot_state()
        await self._broadcast(snap)
        return snap

    async def send_prompt(
        self,
        text: str,
        *,
        include_context: bool = True,
        include_viewport: bool = False,
    ) -> dict[str, Any]:
        clean = text.strip()
        if not clean:
            raise ValueError("Prompt text cannot be empty.")

        async with self._turn_lock:
            await self._ensure_acp_session()
            assert self._acp is not None and self._session_id is not None

            turn_id = f"turn_{uuid.uuid4().hex[:8]}"
            before_undo_depth = await self._query_undo_depth()

            blocks: list[dict[str, Any]] = []
            ctx_attached = None
            if include_context and self._blender is not None and self._blender.latest_ctx is not None:
                ctx_attached = self._blender.latest_ctx
                ctx_summary = json.dumps(ctx_attached, separators=(",", ":"))
                blocks.append(
                    {
                        "type": "text",
                        "text": f"[Ambient Blender Context rev={self._blender.latest_rev}]\n{ctx_summary}",
                    }
                )

            viewport_preview: dict[str, Any] | None = None
            if include_viewport:
                vp = await self.capture_viewport()
                if vp is not None and isinstance(vp.get("data_b64"), str):
                    viewport_preview = {
                        "mime_type": vp.get("mime_type", "image/webp"),
                        "data_b64": vp["data_b64"],
                    }
                    blocks.append(
                        {
                            "type": "image",
                            "data": vp["data_b64"],
                            "mimeType": vp.get("mime_type", "image/webp"),
                        }
                    )

            blocks.append({"type": "text", "text": clean})

            user_entry = {
                "kind": "user",
                "turn_id": turn_id,
                "text": clean,
                "context_attached": ctx_attached is not None,
                "viewport_attached": viewport_preview,
            }
            self._append_timeline(user_entry)
            await self._broadcast({"type": "timeline_item", "item": user_entry})

            self._turn_active = True
            await self._broadcast({"type": "turn_started", "turn_id": turn_id})

            try:
                result = await self._acp.prompt(
                    session_id=self._session_id,
                    prompt_blocks=blocks,
                    timeout_s=None,
                )
            except ACPError as exc:
                err_entry = {"kind": "error", "turn_id": turn_id, "message": exc.message}
                self._append_timeline(err_entry)
                await self._broadcast({"type": "timeline_item", "item": err_entry})
                raise
            finally:
                self._turn_active = False

            after_undo_depth = await self._query_undo_depth()
            undo_steps_added = (
                max(0, after_undo_depth - before_undo_depth)
                if before_undo_depth is not None and after_undo_depth is not None
                else 0
            )
            turn_done = {
                "type": "turn_completed",
                "turn_id": turn_id,
                "stop_reason": result.get("stopReason", "end_turn"),
                "undo_steps_added": undo_steps_added,
                "blender_rev": self._blender.latest_rev if self._blender else 0,
            }
            self._append_timeline({"kind": "turn_meta", **turn_done})
            await self._broadcast(turn_done)
            return turn_done

    async def cancel_turn(self) -> None:
        await self._cancel_pending_permissions()
        if self._acp is not None and self._acp.running and self._session_id is not None:
            await self._acp.cancel(self._session_id)
            await self._broadcast({"type": "turn_cancelled", "session_id": self._session_id})

    async def resolve_permission(self, perm_id: str, option_id: str | None) -> bool:
        pending = self._pending_perms.pop(perm_id, None)
        if pending is None or pending.future.done():
            return False
        if option_id is None:
            pending.future.set_result({"outcome": {"outcome": "cancelled"}})
        else:
            pending.future.set_result({"outcome": {"outcome": "selected", "optionId": option_id}})
        await self._broadcast(
            {"type": "permission_resolved", "perm_id": perm_id, "option_id": option_id}
        )
        return True

    async def undo_steps(self, steps: int = 1) -> dict[str, Any]:
        if self._blender is None:
            raise IPCClientError("ERR_DISCONNECTED", "Blender IPC client is not initialized.")
        req_steps = max(1, int(steps))
        resp = await self._blender.call("history.undo", {"action": "undo", "steps": req_steps})
        data = resp.get("data")
        applied = data.get("steps_applied", req_steps) if isinstance(data, dict) else req_steps
        await self._broadcast(
            {
                "type": "blender_undo",
                "ok": bool(resp.get("ok")),
                "steps": applied,
                "data": data,
                "error": resp.get("error"),
                "blender_version": self._blender.blender_version,
                "blender_rev": self._blender.latest_rev,
                "blender_ctx": self._blender.latest_ctx,
            }
        )
        return resp

    async def capture_viewport(self) -> dict[str, Any] | None:
        if self._blender is None:
            return None
        try:
            resp = await self._blender.call(
                "viewport.capture",
                {"view": "iso", "width": 512, "height": 384, "format": "webp"},
            )
            if resp.get("ok") and isinstance(resp.get("data"), dict):
                return resp["data"]
        except IPCClientError:
            return None
        return None

    # ------------------------------------------------------------------
    # Internal ACP & Blender callbacks
    # ------------------------------------------------------------------

    async def _ensure_acp_session(self) -> None:
        if self._acp is None or not self._acp.running:
            if self._acp is not None:
                await self._acp.close()
                self._acp = None
            acp = ACPClient(
                self.agent_cmd,
                cwd=str(self.cwd),
                on_update=self._on_acp_update,
                on_permission=self._on_acp_permission,
            )
            await acp.start()
            self._acp = acp
            self._session_id = None

        if self._session_id is None:
            res = await self._acp.new_session(
                cwd=str(self.cwd),
                mcp_servers=[self.build_mcp_server_entry()],
            )
            sid = res.get("sessionId")
            if not isinstance(sid, str) or not sid:
                raise ACPError(f"ACP session/new did not return a valid sessionId: {res!r}")
            self._session_id = sid

    async def _query_undo_depth(self) -> int | None:
        if self._blender is None or not self._blender.connected:
            return None
        try:
            resp = await self._blender.call("history.undo", {"action": "inspect_stack"})
            if resp.get("ok") and isinstance(resp.get("data"), dict):
                return int(resp["data"].get("agent_undo_depth", 0))
        except (IPCClientError, ValueError, TypeError):
            return None
        return None

    async def _on_blender_reconnect(self) -> None:
        if self._blender is None:
            return
        await self._broadcast(
            {
                "type": "blender_ctx",
                "blender_connected": True,
                "blender_version": self._blender.blender_version,
                "blender_rev": self._blender.latest_rev,
                "blender_ctx": self._blender.latest_ctx,
            }
        )

    async def _on_blender_ctx_changed(self, rev: int, ctx: dict[str, Any]) -> None:
        await self._broadcast(
            {
                "type": "blender_ctx",
                "blender_connected": True,
                "blender_version": self._blender.blender_version if self._blender else None,
                "blender_rev": rev,
                "blender_ctx": ctx,
            }
        )

    async def _on_acp_update(self, session_id: str, update: dict[str, Any]) -> None:
        if self._session_id is not None and session_id != self._session_id:
            return
        entry = {"kind": "acp_update", "session_id": session_id, "update": update}
        self._append_timeline(entry)
        await self._broadcast({"type": "acp_update", "session_id": session_id, "update": update})

    async def _on_acp_permission(self, params: dict[str, Any]) -> dict[str, Any]:
        # Optional auto-approve for strictly read-only Blender MCP tools
        if self.auto_approve_readonly and self._is_readonly_blender_permission(params):
            options = params.get("options") or []
            allow_once_id: str | None = None
            allow_always_id: str | None = None
            for opt in options:
                if not isinstance(opt, dict):
                    continue
                opt_id = opt.get("optionId")
                kind = opt.get("kind")
                if not opt_id:
                    continue
                if kind == "allow_once" and allow_once_id is None:
                    allow_once_id = str(opt_id)
                elif kind == "allow_always" and allow_always_id is None:
                    allow_always_id = str(opt_id)
            chosen_id = allow_once_id or allow_always_id
            if chosen_id is not None:
                return {"outcome": {"outcome": "selected", "optionId": chosen_id}}

        perm_id = f"perm_{uuid.uuid4().hex[:8]}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_perms[perm_id] = PendingPermission(perm_id=perm_id, params=params, future=fut)

        await self._broadcast(
            {
                **params,
                "type": "permission_request",
                "perm_id": perm_id,
            }
        )
        return await fut

    def _is_readonly_blender_permission(self, params: dict[str, Any]) -> bool:
        tool_call = params.get("toolCall")
        if not isinstance(tool_call, dict):
            return False
        raw_name = str(tool_call.get("name") or tool_call.get("title") or "").strip()
        srv = self.mcp_server_name
        allowed_exact = {
            name
            for ro in READ_ONLY_BLENDER_TOOLS
            for name in (ro, f"{srv}/{ro}", f"{srv}__{ro}", f"mcp__{srv}__{ro}")
        }
        return raw_name in allowed_exact

    def _append_timeline(self, item: dict[str, Any]) -> None:
        self._timeline.append(item)
        if len(self._timeline) > 500:
            del self._timeline[:100]

    async def _broadcast(self, event: dict[str, Any]) -> None:
        sinks = list(self._subscribers)
        if not sinks:
            return

        async def _deliver(sink: EventSink) -> EventSink | None:
            try:
                await asyncio.wait_for(sink(event), timeout=2.0)
                return None
            except Exception:
                return sink

        results = await asyncio.gather(*(_deliver(s) for s in sinks))
        for dead_sink in results:
            if dead_sink is not None:
                self._subscribers.discard(dead_sink)
