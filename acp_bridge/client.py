from __future__ import annotations

import asyncio
import inspect
import json
import sys
from collections.abc import Awaitable, Callable
from typing import Any

ACP_PROTOCOL_VERSION = 1

UpdateCallback = Callable[[str, dict[str, Any]], Awaitable[None] | None]
PermissionCallback = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class ACPError(Exception):
    """Structured error from the ACP transport or agent JSON-RPC response."""

    def __init__(self, message: str, *, code: int | None = None, data: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.data = data


class ACPClient:
    """Async JSON-RPC 2.0 Agent Client Protocol (ACP) stdio client."""

    def __init__(
        self,
        agent_cmd: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        client_name: str = "blender-mcp-acp",
        client_version: str = "0.1.0",
        on_update: UpdateCallback | None = None,
        on_permission: PermissionCallback | None = None,
    ) -> None:
        if not agent_cmd:
            raise ValueError("agent_cmd must be a non-empty command list.")
        self.agent_cmd = list(agent_cmd)
        self.cwd = cwd
        self.env = env
        self.client_name = client_name
        self.client_version = client_version
        self._on_update = on_update
        self._on_permission = on_permission

        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._agent_request_tasks: set[asyncio.Task[None]] = set()
        self._write_lock = asyncio.Lock()
        self._req_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._closed = False

        self.agent_info: dict[str, Any] = {}
        self.agent_capabilities: dict[str, Any] = {}
        self.stderr_tail: list[str] = []

    @property
    def running(self) -> bool:
        return (
            self._proc is not None
            and self._proc.returncode is None
            and self._reader_task is not None
            and not self._reader_task.done()
        )

    async def start(self, *, init_timeout_s: float = 20.0) -> dict[str, Any]:
        """Spawns the ACP agent subprocess and performs the ACP initialize handshake."""
        if self.running:
            return self.agent_info

        self._closed = False
        self._proc = await asyncio.create_subprocess_exec(
            *self.agent_cmd,
            cwd=self.cwd,
            env=self.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=16 * 1024 * 1024,
        )
        self._reader_task = asyncio.create_task(self._stdout_loop(), name="acp-stdout-reader")
        self._stderr_task = asyncio.create_task(self._stderr_loop(), name="acp-stderr-reader")

        try:
            result = await self.request(
                "initialize",
                {
                    "protocolVersion": ACP_PROTOCOL_VERSION,
                    "clientInfo": {
                        "name": self.client_name,
                        "version": self.client_version,
                    },
                    "clientCapabilities": {},
                },
                timeout_s=init_timeout_s,
            )
        except Exception:
            await self.close()
            raise
        self.agent_info = result.get("agentInfo") or result.get("serverInfo") or {}
        self.agent_capabilities = result.get("agentCapabilities") or result.get("capabilities") or {}
        return result

    async def new_session(
        self,
        *,
        cwd: str,
        mcp_servers: list[dict[str, Any]] | None = None,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        return await self.request(
            "session/new",
            {
                "cwd": cwd,
                "mcpServers": mcp_servers or [],
            },
            timeout_s=timeout_s,
        )

    async def prompt(
        self,
        *,
        session_id: str,
        prompt_blocks: list[dict[str, Any]],
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        return await self.request(
            "session/prompt",
            {
                "sessionId": session_id,
                "prompt": prompt_blocks,
            },
            timeout_s=timeout_s,
        )

    async def cancel(self, session_id: str) -> None:
        await self.notify("session/cancel", {"sessionId": session_id})

    async def request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout_s: float | None = 60.0,
    ) -> dict[str, Any]:
        if not self.running:
            raise ACPError(f"ACP agent process is not running (cannot call '{method}').")

        self._req_id += 1
        req_id = self._req_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut

        try:
            await self._write_message(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": method,
                    "params": params,
                }
            )
            if timeout_s is None:
                resp = await fut
            else:
                resp = await asyncio.wait_for(fut, timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            raise ACPError(f"ACP request '{method}' timed out after {timeout_s:.1f}s.") from exc
        finally:
            self._pending.pop(req_id, None)

        if "error" in resp and resp["error"] is not None:
            err = resp["error"]
            if isinstance(err, dict):
                raise ACPError(
                    str(err.get("message", f"ACP error in '{method}'")),
                    code=err.get("code"),
                    data=err.get("data"),
                )
            raise ACPError(str(err))
        result = resp.get("result")
        return result if isinstance(result, dict) else {"value": result}

    async def notify(self, method: str, params: dict[str, Any]) -> None:
        if not self.running:
            return
        await self._write_message(
            {
                "jsonrpc": "2.0",
                "method": method,
                "params": params,
            }
        )

    async def close(self) -> None:
        self._closed = True
        proc = self._proc
        self._proc = None

        if proc is not None and proc.returncode is None:
            if proc.stdin is not None and not proc.stdin.is_closing():
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            try:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    await proc.wait()
            except ProcessLookupError:
                pass

        req_tasks = list(self._agent_request_tasks)
        self._agent_request_tasks.clear()
        for task in (*req_tasks, self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._reader_task = None
        self._stderr_task = None
        self._fail_pending("ACP client closed.")

    # ------------------------------------------------------------------
    # Internal JSON-RPC framing & dispatch
    # ------------------------------------------------------------------

    async def _write_message(self, payload: dict[str, Any]) -> None:
        line = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            proc = self._proc
            if proc is None or proc.stdin is None or proc.stdin.is_closing():
                raise ACPError("ACP agent stdin is closed.")
            try:
                proc.stdin.write(line)
                await proc.stdin.drain()
            except (OSError, BrokenPipeError, ConnectionResetError) as exc:
                raise ACPError(f"Failed writing to ACP agent stdin: {exc}") from exc

    async def _stdout_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while not self._closed:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                text = raw_line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                await self._dispatch_incoming(msg)
        except asyncio.CancelledError:
            return
        except (ValueError, OSError) as exc:
            self._fail_pending(f"ACP stdout loop error: {exc}")
        except Exception as exc:
            self._fail_pending(f"ACP stdout loop error: {exc}")
        finally:
            if not self._closed:
                tail = " | ".join(self.stderr_tail[-4:])
                detail = f" ({tail})" if tail else ""
                self._fail_pending(f"ACP agent process exited unexpectedly{detail}.")

    async def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            while not self._closed:
                raw_line = await proc.stderr.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip()
                if line:
                    self.stderr_tail.append(line)
                    if len(self.stderr_tail) > 50:
                        del self.stderr_tail[:25]
        except (asyncio.CancelledError, ValueError, OSError):
            return

    async def _dispatch_incoming(self, msg: dict[str, Any]) -> None:
        has_method = "method" in msg
        has_id = "id" in msg and msg["id"] is not None

        # Response to one of our outgoing requests
        if not has_method and has_id:
            req_id = msg["id"]
            if isinstance(req_id, int):
                fut = self._pending.pop(req_id, None)
                if fut is not None and not fut.done():
                    fut.set_result(msg)
            return

        method = str(msg.get("method", ""))
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        # Notification from agent (e.g. session/update)
        if not has_id:
            if method == "session/update" and self._on_update is not None:
                session_id = str(params.get("sessionId", ""))
                update = params.get("update")
                if isinstance(update, dict):
                    try:
                        res = self._on_update(session_id, update)
                        if inspect.isawaitable(res):
                            await res
                    except Exception as exc:
                        print(f"[blender-mcp-acp] on_update error: {exc}", file=sys.stderr)
            return

        # Incoming JSON-RPC request from agent to client (needs a response!)
        req_id = msg["id"]
        task = asyncio.create_task(self._handle_agent_request(req_id, method, params))
        self._agent_request_tasks.add(task)
        task.add_done_callback(self._agent_request_tasks.discard)

    async def _handle_agent_request(
        self,
        req_id: Any,
        method: str,
        params: dict[str, Any],
    ) -> None:
        try:
            if method == "session/request_permission":
                if self._on_permission is not None:
                    result = await self._on_permission(params)
                else:
                    result = {"outcome": {"outcome": "cancelled"}}
                await self._write_message({"jsonrpc": "2.0", "id": req_id, "result": result})
                return

            await self._write_message(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32601,
                        "message": f"Client method '{method}' is not implemented by blender-mcp-acp.",
                    },
                }
            )
        except Exception as exc:
            try:
                await self._write_message(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32000, "message": str(exc)},
                    }
                )
            except Exception as write_exc:
                print(f"[blender-mcp-acp] failed replying to '{method}': {write_exc}", file=sys.stderr)

    def _fail_pending(self, reason: str) -> None:
        pending = list(self._pending.values())
        self._pending.clear()
        for fut in pending:
            if not fut.done():
                fut.set_exception(ACPError(reason))
