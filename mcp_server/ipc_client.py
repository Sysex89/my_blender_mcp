from __future__ import annotations

import asyncio
import inspect
import json
import os
import shutil
import socket
import struct
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal
from urllib.parse import urlparse

from .config import ServerConfig
from .schemas.common import ErrorCode

HEADER_FMT = ">I"
HEADER_SIZE = 4
MAX_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB

IDEMPOTENT_OPS: frozenset[str] = frozenset(
    {
        "ping",
        "scene.inspect",
        "spatial.verify",
        "viewport.capture",
    }
)

CtxChangedCallback = Callable[[int, dict[str, Any]], Awaitable[None] | None]
ReconnectCallback = Callable[[], Awaitable[None] | None]


class IPCClientError(Exception):
    """Structured transport/protocol error mapped directly into ToolResponse.error."""

    def __init__(self, code: ErrorCode, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.code: ErrorCode = code
        self.message = message
        self.hint = hint


@dataclass(frozen=True)
class EndpointSpec:
    transport: Literal["unix", "tcp"]
    path: Path | None = None
    host: str | None = None
    port: int | None = None
    token: str | None = None
    pid: int | None = None


def _runtime_dir() -> Path:
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        return Path(xdg)
    uid = os.getuid() if hasattr(os, "getuid") else "user"
    return Path(tempfile.gettempdir()) / f"blender-mcp-{uid}"


def _pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return True
    if os.name != "posix":
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _encode_frame(payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(body) > MAX_FRAME_BYTES:
        raise IPCClientError(
            "ERR_LIMIT_EXCEEDED",
            f"Request frame ({len(body)} bytes) exceeds {MAX_FRAME_BYTES}-byte limit.",
        )
    return struct.pack(HEADER_FMT, len(body)) + body


async def _read_frame(reader: asyncio.StreamReader) -> dict[str, Any]:
    header = await reader.readexactly(HEADER_SIZE)
    (length,) = struct.unpack(HEADER_FMT, header)
    if length == 0 or length > MAX_FRAME_BYTES:
        raise IPCClientError("ERR_INTERNAL", f"Invalid IPC frame length: {length}")
    raw = await reader.readexactly(length)
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IPCClientError("ERR_INTERNAL", f"Invalid IPC JSON frame: {exc}") from exc
    if not isinstance(obj, dict):
        raise IPCClientError("ERR_INTERNAL", "IPC frame did not decode to a JSON object.")
    return obj


class BlenderIPCClient:
    """Async framed IPC client for Blender with auto-discovery, auth, push events, and reconnect."""

    def __init__(
        self,
        config: ServerConfig,
        *,
        on_ctx_changed: CtxChangedCallback | None = None,
        on_reconnect: ReconnectCallback | None = None,
        headless_runner_path: Path | None = None,
    ) -> None:
        self.cfg = config
        self._on_ctx_changed = on_ctx_changed
        self._on_reconnect = on_reconnect
        self._headless_runner_path = headless_runner_path or (
            Path(__file__).resolve().parent.parent / "blender_extension" / "headless_runner.py"
        )

        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._endpoint: EndpointSpec | None = None

        self._connect_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._reader_task: asyncio.Task[None] | None = None
        self._reconnect_task: asyncio.Task[None] | None = None
        self._closed = False

        self._req_counter = 0
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}

        # Headless auto-spawn state
        self._headless_proc: asyncio.subprocess.Process | None = None
        self._headless_dir: Path | None = None
        self._headless_discovery: Path | None = None
        self._headless_stderr_lines: deque[str] = deque(maxlen=32)
        self._headless_stderr_task: asyncio.Task[None] | None = None

        # Latest ambient state cache
        self.latest_rev: int = 0
        self.latest_ctx: dict[str, Any] | None = None
        self.blender_version: list[int] | None = None

    @property
    def resolved_ipc_endpoint(self) -> Path | None:
        if (
            self._headless_proc is not None
            and self._headless_proc.returncode is None
            and self._headless_discovery is not None
            and self._headless_discovery.exists()
        ):
            return self._headless_discovery
        return None

    @property
    def connected(self) -> bool:
        return self._writer is not None and not self._writer.is_closing()

    async def start(self) -> None:
        """Eagerly connects if Blender is reachable; otherwise enables background reconnect."""
        self._closed = False
        try:
            await self.ensure_connected()
        except IPCClientError:
            self._schedule_background_reconnect()

    async def close(self) -> None:
        self._closed = True
        if self._reconnect_task is not None:
            self._reconnect_task.cancel()
            try:
                await self._reconnect_task
            except asyncio.CancelledError:
                pass
            self._reconnect_task = None

        await self._teardown_connection(reason="Client closed")
        await self._stop_headless_blender()

    async def ensure_connected(self) -> None:
        if self.connected:
            return
        async with self._connect_lock:
            if self.connected:
                return
            if self._closed:
                raise IPCClientError("ERR_DISCONNECTED", "IPC client is closed.")
            await self._connect_locked()

    async def call(
        self,
        op: str,
        args: dict[str, Any],
        *,
        expected_rev: int | None = None,
        undo_label: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Sends one framed request and awaits its matching response envelope."""
        effective_timeout = timeout_s or (
            self.cfg.batch_timeout_s if op == "scene.batch" else self.cfg.op_timeout_s
        )
        max_attempts = 2 if op in IDEMPOTENT_OPS else 1

        last_err: IPCClientError | None = None
        for attempt in range(max_attempts):
            await self.ensure_connected()
            try:
                return await self._send_once(
                    op=op,
                    args=args,
                    expected_rev=expected_rev,
                    undo_label=undo_label,
                    timeout_s=effective_timeout,
                )
            except IPCClientError as exc:
                last_err = exc
                if exc.code == "ERR_DISCONNECTED" and attempt + 1 < max_attempts:
                    continue
                raise

        assert last_err is not None
        raise last_err

    async def _send_once(
        self,
        *,
        op: str,
        args: dict[str, Any],
        expected_rev: int | None,
        undo_label: str | None,
        timeout_s: float,
    ) -> dict[str, Any]:
        self._req_counter += 1
        req_id = f"req_{self._req_counter}"

        envelope: dict[str, Any] = {"id": req_id, "op": op, "args": args}
        if expected_rev is not None:
            envelope["expected_rev"] = expected_rev
        if undo_label is not None:
            envelope["undo_label"] = undo_label

        frame = _encode_frame(envelope)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()

        try:
            async with self._write_lock:
                writer = self._writer
                if writer is None or writer.is_closing():
                    raise IPCClientError("ERR_DISCONNECTED", "Not connected to Blender.")
                self._pending[req_id] = fut
                writer.write(frame)
                await asyncio.wait_for(writer.drain(), timeout=self.cfg.connect_timeout_s)
        except (OSError, asyncio.TimeoutError) as exc:
            self._pending.pop(req_id, None)
            await self._teardown_connection(reason=f"Write failed: {exc}")
            self._schedule_background_reconnect()
            raise IPCClientError(
                "ERR_DISCONNECTED",
                f"Failed writing '{op}' to Blender: {exc}",
            ) from exc

        try:
            resp = await asyncio.wait_for(fut, timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            raise IPCClientError(
                "ERR_TIMEOUT",
                f"Blender did not respond to '{op}' within {timeout_s:.1f}s.",
                hint="Check whether a modal operator or heavy render is blocking Blender's main thread.",
            ) from exc
        finally:
            self._pending.pop(req_id, None)

        self._update_cached_context(resp)
        return resp

    # ------------------------------------------------------------------
    # Discovery, Headless Spawn & Handshake
    # ------------------------------------------------------------------

    async def _connect_locked(self) -> None:
        endpoint = self._discover_endpoint()
        if endpoint is None and self.cfg.headless_blender_bin is not None:
            endpoint = await self._spawn_headless_blender()

        if endpoint is None:
            raise IPCClientError(
                "ERR_DISCONNECTED",
                f"No running Blender MCP instance found for endpoint '{self.cfg.ipc_endpoint}'.",
                hint="Enable the Blender MCP Core extension in Blender or configure headless_blender_bin.",
            )

        try:
            reader, writer = await self._open_transport(endpoint)
        except (OSError, asyncio.TimeoutError) as exc:
            # If discovery pointed at a dead GUI socket and headless fallback is configured, spawn now
            if self.cfg.ipc_endpoint == "auto" and self.cfg.headless_blender_bin is not None:
                endpoint = await self._spawn_headless_blender()
                try:
                    reader, writer = await self._open_transport(endpoint)
                except (OSError, asyncio.TimeoutError) as exc2:
                    raise IPCClientError(
                        "ERR_DISCONNECTED",
                        f"Could not connect to spawned headless Blender ({endpoint.transport}): {exc2}",
                    ) from exc2
            else:
                raise IPCClientError(
                    "ERR_DISCONNECTED",
                    f"Could not connect to Blender IPC endpoint ({endpoint.transport}): {exc}",
                ) from exc

        try:
            if endpoint.transport == "tcp":
                await self._authenticate_tcp(reader, writer, endpoint.token)
            await self._handshake_ping(reader, writer)
        except IPCClientError:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            raise
        except (
            OSError,
            asyncio.TimeoutError,
            asyncio.IncompleteReadError,
            json.JSONDecodeError,
            UnicodeDecodeError,
            ValueError,
        ) as exc:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            raise IPCClientError(
                "ERR_DISCONNECTED",
                f"Blender IPC handshake failed ({endpoint.transport}): {exc}",
            ) from exc
        except Exception:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            raise

        self._reader = reader
        self._writer = writer
        self._endpoint = endpoint
        self._reader_task = asyncio.create_task(self._reader_loop(), name="blender-mcp-reader")

        if self._on_reconnect is not None:
            await self._invoke_callback(self._on_reconnect)

    async def _open_transport(
        self,
        endpoint: EndpointSpec,
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        if endpoint.transport == "unix":
            if not hasattr(asyncio, "open_unix_connection"):
                raise IPCClientError("ERR_DISCONNECTED", "Unix domain sockets are unsupported on this platform.")
            assert endpoint.path is not None
            return await asyncio.wait_for(
                asyncio.open_unix_connection(str(endpoint.path)),
                timeout=self.cfg.connect_timeout_s,
            )

        assert endpoint.host is not None and endpoint.port is not None
        return await asyncio.wait_for(
            asyncio.open_connection(endpoint.host, endpoint.port),
            timeout=self.cfg.connect_timeout_s,
        )

    async def _authenticate_tcp(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        token: str | None,
    ) -> None:
        resolved_token = token or self._read_token_file()
        if not resolved_token:
            raise IPCClientError(
                "ERR_SANDBOX_DENIED",
                "TCP IPC endpoint requires a bearer token, but none was found in discovery or auth_token_file.",
            )
        auth_req = _encode_frame({"id": "auth_0", "op": "auth", "token": resolved_token})
        writer.write(auth_req)
        await asyncio.wait_for(writer.drain(), timeout=self.cfg.connect_timeout_s)

        resp = await asyncio.wait_for(_read_frame(reader), timeout=self.cfg.connect_timeout_s)
        if not resp.get("ok"):
            err = resp.get("error") or {}
            raise IPCClientError(
                "ERR_SANDBOX_DENIED",
                err.get("message", "Blender rejected TCP bearer token."),
            )

    async def _handshake_ping(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        ping_req = _encode_frame({"id": "ping_0", "op": "ping", "args": {}})
        writer.write(ping_req)
        await asyncio.wait_for(writer.drain(), timeout=self.cfg.connect_timeout_s)

        deadline = time.monotonic() + self.cfg.connect_timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise asyncio.TimeoutError("Timed out waiting for handshake ping response.")
            resp = await asyncio.wait_for(_read_frame(reader), timeout=remaining)
            if resp.get("event") == "ctx_changed":
                self._update_cached_context(resp)
                continue
            if resp.get("id") != "ping_0":
                continue
            break

        if not resp.get("ok"):
            raise IPCClientError("ERR_INTERNAL", f"Blender ping failed: {resp}")
        data = resp.get("data") or {}
        if isinstance(data.get("blender_version"), list):
            self.blender_version = data["blender_version"]
        self._update_cached_context(resp)

    def _read_token_file(self) -> str | None:
        if self.cfg.auth_token_file is None or not self.cfg.auth_token_file.exists():
            return None
        raw = self.cfg.auth_token_file.read_text(encoding="utf-8").strip()
        if raw.startswith("{"):
            try:
                parsed = json.loads(raw)
                return parsed.get("token")
            except json.JSONDecodeError:
                return None
        return raw or None

    def _discover_endpoint(self) -> EndpointSpec | None:
        ep = self.cfg.ipc_endpoint.strip()

        # If we already spawned a healthy headless Blender, keep targeting its isolated discovery file
        if (
            self._headless_proc is not None
            and self._headless_proc.returncode is None
            and self._headless_discovery is not None
            and self._headless_discovery.exists()
        ):
            parsed = self._parse_discovery_file(self._headless_discovery)
            if parsed is not None:
                return parsed

        if ep == "auto":
            return self._discover_from_runtime_dir()

        if ep.startswith("unix://"):
            return EndpointSpec(transport="unix", path=Path(ep.removeprefix("unix://")))

        if ep.startswith("tcp://"):
            u = urlparse(ep)
            if not u.hostname or not u.port:
                raise IPCClientError("ERR_VALIDATION", f"Invalid TCP ipc_endpoint: '{ep}'")
            return EndpointSpec(transport="tcp", host=u.hostname, port=u.port)

        p = Path(ep).expanduser()
        if p.suffix == ".json":
            return self._parse_discovery_file(p)
        return EndpointSpec(transport="unix", path=p)

    def _discover_from_runtime_dir(self) -> EndpointSpec | None:
        runtime = _runtime_dir()
        candidates: list[Path] = []
        primary = runtime / "blender-mcp.json"
        if primary.exists():
            candidates.append(primary)
        if runtime.exists():
            # Fall back to newest per-PID discovery file if primary pointer is stale
            def _safe_mtime(p: Path) -> float:
                try:
                    return p.stat().st_mtime
                except OSError:
                    return 0.0

            per_pid = sorted(
                (p for p in runtime.glob("blender-mcp-*.json") if p != primary),
                key=_safe_mtime,
                reverse=True,
            )
            candidates.extend(per_pid)

        for path in candidates:
            spec = self._parse_discovery_file(path)
            if spec is not None:
                return spec
        return None

    def _parse_discovery_file(self, path: Path) -> EndpointSpec | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None

        if not isinstance(data, dict):
            return None

        try:
            pid = data.get("pid")
            if not _pid_alive(pid):
                return None

            transport = data.get("transport")
            if transport == "unix":
                sock_path = Path(data["path"])
                if not sock_path.exists():
                    return None
                return EndpointSpec(transport="unix", path=sock_path, pid=pid)

            if transport == "tcp":
                return EndpointSpec(
                    transport="tcp",
                    host=data.get("host", "127.0.0.1"),
                    port=int(data["port"]),
                    token=data.get("token"),
                    pid=pid,
                )
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return None
        return None

    async def _drain_headless_stderr(self, stream: asyncio.StreamReader) -> None:
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                self._headless_stderr_lines.append(line.decode("utf-8", errors="replace").rstrip("\r\n"))
        except (asyncio.CancelledError, OSError):
            pass

    async def _spawn_headless_blender(self) -> EndpointSpec:
        await self._stop_headless_blender()

        blender_bin = self.cfg.headless_blender_bin
        assert blender_bin is not None
        if not blender_bin.exists():
            raise IPCClientError("ERR_NOT_FOUND", f"headless_blender_bin not found: '{blender_bin}'")
        if not self._headless_runner_path.exists():
            raise IPCClientError(
                "ERR_NOT_FOUND",
                f"headless_runner.py not found at '{self._headless_runner_path}'.",
            )

        work_dir = Path(tempfile.mkdtemp(prefix="blender_mcp_headless_"))
        try:
            os.chmod(work_dir, 0o700)
        except OSError:
            pass

        disc_file = work_dir / "endpoint.json"
        cmd = [str(blender_bin), "--background"]
        if self.cfg.headless_startup_blend is not None:
            cmd.append(str(self.cfg.headless_startup_blend))
        else:
            cmd.append("--factory-startup")

        cmd.extend(
            [
                "--python-exit-code",
                "1",
                "--python",
                str(self._headless_runner_path),
                "--",
                "--discovery-file",
                str(disc_file),
                "--no-global-discovery",
                "--parent-pid",
                str(os.getpid()),
                "--undo-guard",
                self.cfg.undo_guard,
            ]
        )

        if hasattr(socket, "AF_UNIX") and os.name == "posix":
            cmd.extend(["--socket", str(work_dir / "blender.sock")])
        else:
            cmd.extend(["--tcp", "--port", "0"])

        if self.cfg.workspace_roots:
            cmd.append("--workspace-roots")
            cmd.extend(str(r) for r in self.cfg.workspace_roots)

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        self._headless_proc = proc
        self._headless_dir = work_dir
        self._headless_discovery = disc_file
        self._headless_stderr_lines.clear()
        if proc.stderr is not None:
            self._headless_stderr_task = asyncio.create_task(
                self._drain_headless_stderr(proc.stderr),
                name="blender-mcp-headless-stderr",
            )

        deadline = time.monotonic() + max(self.cfg.connect_timeout_s, 10.0)
        while time.monotonic() < deadline:
            if proc.returncode is not None:
                if self._headless_stderr_task is not None:
                    try:
                        await asyncio.wait_for(self._headless_stderr_task, timeout=0.5)
                    except (asyncio.TimeoutError, asyncio.CancelledError):
                        pass
                stderr_tail = "\n".join(self._headless_stderr_lines)
                code = proc.returncode
                await self._stop_headless_blender()
                raise IPCClientError(
                    "ERR_DISCONNECTED",
                    f"Headless Blender exited early (code {code}): {stderr_tail}",
                )
            if disc_file.exists():
                spec = self._parse_discovery_file(disc_file)
                if spec is not None:
                    return spec
            await asyncio.sleep(0.05)

        await self._stop_headless_blender()
        raise IPCClientError(
            "ERR_TIMEOUT",
            "Timed out waiting for headless Blender IPC socket to initialize.",
        )

    async def _stop_headless_blender(self) -> None:
        proc = self._headless_proc
        self._headless_proc = None
        if proc is not None and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()

        stderr_task = self._headless_stderr_task
        self._headless_stderr_task = None
        if stderr_task is not None:
            stderr_task.cancel()
            try:
                await stderr_task
            except asyncio.CancelledError:
                pass

        if self._headless_dir is not None and self._headless_dir.exists():
            shutil.rmtree(self._headless_dir, ignore_errors=True)
        self._headless_dir = None
        self._headless_discovery = None

    # ------------------------------------------------------------------
    # Reader Loop, Push Events & Backoff Reconnect
    # ------------------------------------------------------------------

    async def _reader_loop(self) -> None:
        reader = self._reader
        assert reader is not None
        try:
            while not self._closed:
                msg = await _read_frame(reader)
                if msg.get("event") == "ctx_changed":
                    rev = int(msg.get("rev", self.latest_rev))
                    ctx = msg.get("ctx")
                    if isinstance(ctx, dict):
                        self.latest_rev = rev
                        self.latest_ctx = ctx
                        if self._on_ctx_changed is not None:
                            await self._invoke_callback(self._on_ctx_changed, rev, ctx)
                    continue

                req_id = msg.get("id")
                if isinstance(req_id, str):
                    fut = self._pending.pop(req_id, None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
        except asyncio.CancelledError:
            return
        except (asyncio.IncompleteReadError, OSError, IPCClientError) as exc:
            await self._teardown_connection(
                reason=f"Blender IPC connection lost: {exc}",
                from_reader=True,
            )
            if not self._closed:
                self._schedule_background_reconnect()

    async def _teardown_connection(self, *, reason: str, from_reader: bool = False) -> None:
        writer = self._writer
        self._writer = None
        self._reader = None

        reader_task = self._reader_task
        self._reader_task = None
        if reader_task is not None and not from_reader:
            reader_task.cancel()
            try:
                await reader_task
            except asyncio.CancelledError:
                pass

        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

        # Fail all in-flight callers cleanly instead of leaving them hung until timeout
        pending = list(self._pending.values())
        self._pending.clear()
        for fut in pending:
            if not fut.done():
                fut.set_exception(IPCClientError("ERR_DISCONNECTED", reason))

    def _schedule_background_reconnect(self) -> None:
        if self._closed:
            return
        if self._reconnect_task is not None and not self._reconnect_task.done():
            return
        self._reconnect_task = asyncio.create_task(
            self._reconnect_loop(),
            name="blender-mcp-reconnect",
        )

    async def _reconnect_loop(self) -> None:
        delay = 0.25
        while not self._closed and not self.connected:
            try:
                await asyncio.sleep(delay)
                await self.ensure_connected()
                return
            except asyncio.CancelledError:
                return
            except IPCClientError:
                delay = min(delay * 2.0, 5.0)

    def _update_cached_context(self, resp: dict[str, Any]) -> None:
        if isinstance(resp.get("rev"), int):
            self.latest_rev = resp["rev"]
        ctx = resp.get("ctx")
        if isinstance(ctx, dict) and not ctx.get("unchanged"):
            self.latest_ctx = ctx

    @staticmethod
    async def _invoke_callback(cb: Callable[..., Any], *args: Any) -> None:
        try:
            res = cb(*args)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            # Never let a subscriber error kill the IPC reader loop
            print(f"[blender-mcp] callback error: {exc}", file=sys.stderr)