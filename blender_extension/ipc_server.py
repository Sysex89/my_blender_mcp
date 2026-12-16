from __future__ import annotations

import hmac
import json
import os
import queue
import secrets
import selectors
import socket
import struct
import sys
import tempfile
import threading
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import bpy

from .context_watcher import ContextWatcher
from .errors import HandlerError
from .transaction import AgentUndoTransaction, set_undo_guard

HEADER_FMT = ">I"
HEADER_SIZE = 4
MAX_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB

PUMP_IDLE_INTERVAL_S = 0.05
PUMP_BUSY_INTERVAL_S = 0.005
MAX_REQUESTS_PER_TICK = 16

READ_ONLY_OPS: frozenset[str] = frozenset(
    {
        "ping",
        "scene.inspect",
        "spatial.verify",
        "viewport.capture",
    }
)

SELF_MANAGED_TX_OPS: frozenset[str] = frozenset(
    {
        "scene.batch",
        "history.undo",
    }
)


def _runtime_dir() -> Path:
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        p = Path(xdg)
    else:
        uid = os.getuid() if hasattr(os, "getuid") else "user"
        p = Path(tempfile.gettempdir()) / f"blender-mcp-{uid}"
    p.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(p, 0o700)
    except OSError:
        pass
    return p


def _encode_frame(payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(body) > MAX_FRAME_BYTES:
        raise ValueError(f"Response frame ({len(body)} bytes) exceeds {MAX_FRAME_BYTES}-byte limit.")
    return struct.pack(HEADER_FMT, len(body)) + body


@dataclass
class _ClientConn:
    sock: socket.socket
    authenticated: bool
    read_buf: bytearray = field(default_factory=bytearray)
    write_buf: bytearray = field(default_factory=bytearray)
    closed: bool = False
    close_after_write: bool = False


@dataclass
class _QueuedRequest:
    client: _ClientConn
    envelope: dict[str, Any]


class IPCServer:
    """Background framed socket server with a main-thread bpy.app.timers execution pump."""

    def __init__(
        self,
        *,
        dispatch_fn: Callable[[str, dict[str, Any]], dict[str, Any]],
        watcher: ContextWatcher,
        undo_guard: str = "agent_only",
    ) -> None:
        self._dispatch_fn = dispatch_fn
        self._watcher = watcher
        self._undo_guard = undo_guard
        set_undo_guard(undo_guard)

        self._listener: socket.socket | None = None
        self._selector: selectors.BaseSelector | None = None
        self._clients: dict[int, _ClientConn] = {}
        self._clients_lock = threading.Lock()
        self._endpoint_info: dict[str, Any] = {}
        self._auth_token: str | None = None

        self._sock_path: Path | None = None
        self._pid_disc_path: Path | None = None
        self._global_disc_path: Path | None = None

        self._req_queue: queue.Queue[_QueuedRequest] = queue.Queue()
        self._out_queue: queue.Queue[tuple[_ClientConn | None, bytes]] = queue.Queue()

        self._stop_event = threading.Event()
        self._io_thread: threading.Thread | None = None
        self._timer_cb = self._pump_main_thread
        self._timer_registered = False

    @property
    def endpoint_info(self) -> dict[str, Any]:
        return dict(self._endpoint_info)

    @property
    def discovery_path(self) -> Path | None:
        return self._pid_disc_path

    @property
    def active_client_count(self) -> int:
        with self._clients_lock:
            return len(self._clients)

    def start(self, *, register_timer: bool = True) -> dict[str, Any]:
        if self._io_thread is not None:
            return self.endpoint_info

        self._stop_event.clear()
        self._bind_listener()

        self._selector = selectors.DefaultSelector()
        assert self._listener is not None
        self._selector.register(self._listener, selectors.EVENT_READ, data=None)

        self._io_thread = threading.Thread(
            target=self._io_loop,
            name="blender-mcp-ipc",
            daemon=True,
        )
        self._io_thread.start()

        if register_timer and hasattr(bpy.app, "timers"):
            bpy.app.timers.register(
                self._timer_cb,
                first_interval=PUMP_IDLE_INTERVAL_S,
                persistent=True,
            )
            self._timer_registered = True

        return self.endpoint_info

    def stop(self) -> None:
        self._stop_event.set()

        if self._timer_registered and hasattr(bpy.app, "timers"):
            try:
                if bpy.app.timers.is_registered(self._timer_cb):
                    bpy.app.timers.unregister(self._timer_cb)
            except Exception:
                pass
            self._timer_registered = False

        if self._io_thread is not None:
            self._io_thread.join(timeout=2.0)
            self._io_thread = None

        if self._selector is not None:
            try:
                self._selector.close()
            except Exception:
                pass
            self._selector = None

        with self._clients_lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for c in clients:
            try:
                c.sock.close()
            except OSError:
                pass

        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
            self._listener = None

        self._cleanup_files()

    def pump_once(self) -> float | None:
        return self._pump_main_thread()

    def broadcast_ctx_changed(self, rev: int, ctx: dict[str, Any]) -> None:
        if self.active_client_count == 0:
            return
        try:
            frame = _encode_frame({"event": "ctx_changed", "rev": rev, "ctx": ctx})
        except Exception:
            return
        self._out_queue.put((None, frame))

    # ------------------------------------------------------------------
    # Listener binding & discovery files
    # ------------------------------------------------------------------

    def _bind_listener(self) -> None:
        runtime = _runtime_dir()
        force_tcp = os.environ.get("BLENDER_MCP_TCP") == "1"
        explicit_sock = os.environ.get("BLENDER_MCP_SOCKET")
        use_unix = (not force_tcp) and hasattr(socket, "AF_UNIX") and os.name == "posix"

        if use_unix:
            sock_path = Path(explicit_sock) if explicit_sock else (runtime / f"blender-mcp-{os.getpid()}.sock")
            sock_path.parent.mkdir(parents=True, exist_ok=True)
            if sock_path.exists():
                try:
                    sock_path.unlink()
                except OSError:
                    pass

            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock_path))
            try:
                os.chmod(sock_path, 0o600)
            except OSError:
                pass
            srv.listen(8)
            srv.setblocking(False)

            self._listener = srv
            self._sock_path = sock_path
            self._auth_token = None
            self._endpoint_info = {
                "transport": "unix",
                "path": str(sock_path),
                "pid": os.getpid(),
            }
        else:
            port_req = int(os.environ.get("BLENDER_MCP_PORT", "0") or "0")
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", port_req))
            srv.listen(8)
            srv.setblocking(False)
            bound_port = int(srv.getsockname()[1])

            token = secrets.token_hex(32)
            self._listener = srv
            self._sock_path = None
            self._auth_token = token
            self._endpoint_info = {
                "transport": "tcp",
                "host": "127.0.0.1",
                "port": bound_port,
                "token": token,
                "pid": os.getpid(),
            }

        if os.environ.get("BLENDER_MCP_NO_GLOBAL_DISCOVERY") != "1":
            self._pid_disc_path = runtime / f"blender-mcp-{os.getpid()}.json"
            self._global_disc_path = runtime / "blender-mcp.json"
            self._write_private_json(self._pid_disc_path, self._endpoint_info)
            self._write_private_json(self._global_disc_path, self._endpoint_info)

    @staticmethod
    def _write_private_json(path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
        raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, raw)
        finally:
            os.close(fd)
        os.replace(tmp, path)

    def _cleanup_files(self) -> None:
        if self._sock_path is not None and self._sock_path.exists():
            try:
                self._sock_path.unlink()
            except OSError:
                pass
        self._sock_path = None

        if self._pid_disc_path is not None and self._pid_disc_path.exists():
            try:
                self._pid_disc_path.unlink()
            except OSError:
                pass
        self._pid_disc_path = None

        if self._global_disc_path is not None and self._global_disc_path.exists():
            try:
                existing = json.loads(self._global_disc_path.read_text(encoding="utf-8"))
                if existing.get("pid") == os.getpid():
                    self._global_disc_path.unlink()
            except Exception:
                pass
        self._global_disc_path = None

    # ------------------------------------------------------------------
    # Background Socket I/O Thread
    # ------------------------------------------------------------------

    def _io_loop(self) -> None:
        sel = self._selector
        assert sel is not None
        while not self._stop_event.is_set():
            self._drain_outbound(sel)
            try:
                events = sel.select(timeout=0.02)
            except (OSError, ValueError):
                break

            for key, mask in events:
                if key.data is None:
                    try:
                        self._accept_clients(sel)
                    except Exception:
                        pass
                else:
                    client: _ClientConn = key.data
                    if mask & selectors.EVENT_READ:
                        try:
                            self._read_client(sel, client)
                        except Exception:
                            self._close_client(sel, client)
                    if not client.closed and (mask & selectors.EVENT_WRITE):
                        try:
                            self._write_client(sel, client)
                        except Exception:
                            self._close_client(sel, client)

    def _accept_clients(self, sel: selectors.BaseSelector) -> None:
        assert self._listener is not None
        while True:
            try:
                conn, _ = self._listener.accept()
            except BlockingIOError:
                break
            except OSError:
                break
            conn.setblocking(False)
            client = _ClientConn(sock=conn, authenticated=(self._auth_token is None))
            try:
                fd = conn.fileno()
                sel.register(conn, selectors.EVENT_READ, data=client)
            except (OSError, ValueError):
                try:
                    conn.close()
                except OSError:
                    pass
                continue
            with self._clients_lock:
                self._clients[fd] = client

    def _read_client(self, sel: selectors.BaseSelector, client: _ClientConn) -> None:
        try:
            chunk = client.sock.recv(65536)
        except BlockingIOError:
            return
        except OSError:
            self._close_client(sel, client)
            return

        if not chunk:
            self._close_client(sel, client)
            return

        client.read_buf.extend(chunk)
        while len(client.read_buf) >= HEADER_SIZE:
            (length,) = struct.unpack(HEADER_FMT, client.read_buf[:HEADER_SIZE])
            if length == 0 or length > MAX_FRAME_BYTES:
                self._close_client(sel, client)
                return
            if len(client.read_buf) < HEADER_SIZE + length:
                break

            raw_body = bytes(client.read_buf[HEADER_SIZE : HEADER_SIZE + length])
            del client.read_buf[: HEADER_SIZE + length]

            try:
                msg = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._close_client(sel, client)
                return

            if not isinstance(msg, dict):
                self._close_client(sel, client)
                return

            self._handle_incoming_message(sel, client, msg)
            if client.closed:
                return

    def _handle_incoming_message(
        self,
        sel: selectors.BaseSelector,
        client: _ClientConn,
        msg: dict[str, Any],
    ) -> None:
        req_id = msg.get("id")
        op = msg.get("op")

        if not client.authenticated:
            token = msg.get("token")
            if (
                op == "auth"
                and isinstance(token, str)
                and self._auth_token is not None
                and hmac.compare_digest(token, self._auth_token)
            ):
                client.authenticated = True
                try:
                    ok_frame = _encode_frame({"id": req_id, "ok": True, "rev": self._watcher.rev})
                except Exception:
                    ok_frame = _encode_frame({"id": None, "ok": True, "rev": self._watcher.rev})
                self._queue_client_frame(sel, client, ok_frame)
            else:
                safe_id = req_id if isinstance(req_id, (str, int, type(None))) and len(str(req_id)) <= 256 else None
                try:
                    err_frame = _encode_frame(
                        {
                            "id": safe_id,
                            "ok": False,
                            "rev": self._watcher.rev,
                            "error": {
                                "code": "ERR_SANDBOX_DENIED",
                                "message": "Invalid or missing TCP bearer token.",
                            },
                        }
                    )
                except Exception:
                    err_frame = _encode_frame(
                        {
                            "id": None,
                            "ok": False,
                            "rev": self._watcher.rev,
                            "error": {
                                "code": "ERR_SANDBOX_DENIED",
                                "message": "Invalid or missing TCP bearer token.",
                            },
                        }
                    )
                client.close_after_write = True
                self._queue_client_frame(sel, client, err_frame)
            return

        self._req_queue.put(_QueuedRequest(client=client, envelope=msg))

    def _drain_outbound(self, sel: selectors.BaseSelector) -> None:
        while True:
            try:
                target, frame = self._out_queue.get_nowait()
            except queue.Empty:
                break

            if target is None:
                with self._clients_lock:
                    targets = [c for c in self._clients.values() if c.authenticated and not c.closed]
                for c in targets:
                    self._queue_client_frame(sel, c, frame)
            else:
                if not target.closed:
                    self._queue_client_frame(sel, target, frame)

    def _queue_client_frame(
        self,
        sel: selectors.BaseSelector,
        client: _ClientConn,
        frame: bytes,
    ) -> None:
        if client.closed:
            return
        client.write_buf.extend(frame)
        try:
            sel.modify(client.sock, selectors.EVENT_READ | selectors.EVENT_WRITE, data=client)
        except (KeyError, ValueError, OSError):
            self._close_client(sel, client)

    def _write_client(self, sel: selectors.BaseSelector, client: _ClientConn) -> None:
        if not client.write_buf:
            if client.close_after_write:
                self._close_client(sel, client)
                return
            try:
                sel.modify(client.sock, selectors.EVENT_READ, data=client)
            except (KeyError, ValueError, OSError):
                self._close_client(sel, client)
            return

        try:
            sent = client.sock.send(client.write_buf)
        except BlockingIOError:
            return
        except OSError:
            self._close_client(sel, client)
            return

        if sent > 0:
            del client.write_buf[:sent]

        if not client.write_buf:
            if client.close_after_write:
                self._close_client(sel, client)
                return
            try:
                sel.modify(client.sock, selectors.EVENT_READ, data=client)
            except (KeyError, ValueError, OSError):
                self._close_client(sel, client)

    def _close_client(self, sel: selectors.BaseSelector, client: _ClientConn) -> None:
        if client.closed:
            return
        client.closed = True
        try:
            sel.unregister(client.sock)
        except Exception:
            pass
        fd = -1
        try:
            fd = client.sock.fileno()
        except OSError:
            pass
        with self._clients_lock:
            self._clients.pop(fd, None)
            # Fallback scan if fd was already closed
            for k, v in list(self._clients.items()):
                if v is client:
                    self._clients.pop(k, None)
        try:
            client.sock.close()
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Blender Main-Thread Timer Pump
    # ------------------------------------------------------------------

    def _safe_refresh(self, *, force_bump: bool = False) -> tuple[int, dict[str, Any]]:
        try:
            return self._watcher.refresh(notify=False, force_bump=force_bump)
        except Exception:
            return self._watcher.rev, {}

    def _pump_main_thread(self) -> float | None:
        if self._stop_event.is_set():
            return None

        processed = 0
        while processed < MAX_REQUESTS_PER_TICK:
            try:
                item = self._req_queue.get_nowait()
            except queue.Empty:
                break

            processed += 1
            if item.client.closed:
                continue

            try:
                resp = self._execute_on_main_thread(item.envelope)
            except Exception as exc:
                resp = {
                    "id": item.envelope.get("id"),
                    "ok": False,
                    "rev": self._watcher.rev,
                    "error": {
                        "code": "ERR_INTERNAL",
                        "message": f"Pump execution error: {exc}",
                    },
                }

            try:
                frame = _encode_frame(resp)
            except Exception as exc:
                raw_id = item.envelope.get("id")
                safe_id = raw_id if isinstance(raw_id, (str, int, type(None))) and len(str(raw_id)) <= 256 else None
                try:
                    frame = _encode_frame(
                        {
                            "id": safe_id,
                            "ok": False,
                            "rev": self._watcher.rev,
                            "error": {
                                "code": "ERR_INTERNAL",
                                "message": f"Failed to encode response: {exc}",
                            },
                        }
                    )
                except Exception:
                    frame = _encode_frame(
                        {
                            "id": None,
                            "ok": False,
                            "rev": self._watcher.rev,
                            "error": {
                                "code": "ERR_INTERNAL",
                                "message": "Failed to encode response.",
                            },
                        }
                    )
            self._out_queue.put((item.client, frame))

        try:
            self._watcher.poll_if_due()
        except Exception:
            pass
        return PUMP_BUSY_INTERVAL_S if not self._req_queue.empty() else PUMP_IDLE_INTERVAL_S

    def _execute_on_main_thread(self, envelope: dict[str, Any]) -> dict[str, Any]:
        req_id = envelope.get("id")
        op = envelope.get("op")
        raw_args = envelope.get("args")
        op_args: dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}

        if op == "ping":
            rev, ctx = self._safe_refresh()
            return {
                "id": req_id,
                "ok": True,
                "rev": rev,
                "data": {
                    "pong": True,
                    "blender_version": [int(v) for v in bpy.app.version],
                },
                "ctx": ctx,
            }

        if not isinstance(op, str) or not op:
            rev, ctx = self._safe_refresh()
            return {
                "id": req_id,
                "ok": False,
                "rev": rev,
                "error": {"code": "ERR_VALIDATION", "message": "Missing or invalid 'op' field."},
                "ctx": ctx,
            }

        # Refresh context before optimistic concurrency check
        current_rev, current_ctx = self._safe_refresh()
        expected_rev = envelope.get("expected_rev")
        if expected_rev is None:
            expected_rev = op_args.get("expected_rev")

        if expected_rev is not None:
            if isinstance(expected_rev, bool):
                return {
                    "id": req_id,
                    "ok": False,
                    "rev": current_rev,
                    "error": {
                        "code": "ERR_VALIDATION",
                        "message": "expected_rev must be an integer.",
                    },
                    "ctx": current_ctx,
                }
            try:
                parsed_expected_rev = int(expected_rev)
            except (TypeError, ValueError):
                return {
                    "id": req_id,
                    "ok": False,
                    "rev": current_rev,
                    "error": {
                        "code": "ERR_VALIDATION",
                        "message": f"Invalid expected_rev: {expected_rev!r}.",
                    },
                    "ctx": current_ctx,
                }
            if parsed_expected_rev != current_rev:
                return {
                    "id": req_id,
                    "ok": False,
                    "rev": current_rev,
                    "error": {
                        "code": "ERR_STALE_CONTEXT",
                        "message": f"Expected context rev {parsed_expected_rev}, but current rev is {current_rev}.",
                        "hint": "Inspect the attached ctx snapshot and retry with the updated expected_rev.",
                    },
                    "ctx": current_ctx,
                }

        undo_label = envelope.get("undo_label") or op_args.get("undo_label")
        if op == "scene.batch" and undo_label:
            op_args["_undo_label"] = undo_label
        if op == "history.undo":
            _POLICY_RANK = {"any": 0, "agent_only": 1, "disabled": 2}
            req_guard = op_args.get("_undo_guard")
            srv_guard = self._undo_guard if self._undo_guard in _POLICY_RANK else "agent_only"
            if isinstance(req_guard, str) and req_guard in _POLICY_RANK:
                effective_guard = req_guard if _POLICY_RANK[req_guard] >= _POLICY_RANK[srv_guard] else srv_guard
            else:
                effective_guard = srv_guard
            op_args["_undo_guard"] = effective_guard

        is_mutating = op not in READ_ONLY_OPS
        if op == "history.undo" and op_args.get("action", "inspect_stack") == "inspect_stack":
            is_mutating = False
        elif op == "io.transfer" and op_args.get("direction") == "export":
            is_mutating = False

        committed_undo: str | None = None

        try:
            if is_mutating and op not in SELF_MANAGED_TX_OPS:
                tx_label = str(undo_label or op)
                with AgentUndoTransaction(label=tx_label, rollback_on_error=True) as tx:
                    result = self._dispatch_fn(op, op_args)
                committed_undo = tx.label
            else:
                result = self._dispatch_fn(op, op_args)
                if op == "scene.batch":
                    raw_lbl = str(undo_label or "Batch").strip()
                    committed_undo = raw_lbl if raw_lbl.startswith("Agent: ") else f"Agent: {raw_lbl}"

            rev, ctx = self._safe_refresh(force_bump=is_mutating)
            return {
                "id": req_id,
                "ok": True,
                "rev": rev,
                "undo": committed_undo,
                "data": result,
                "ctx": ctx,
            }

        except HandlerError as exc:
            rev, ctx = self._safe_refresh()
            return {
                "id": req_id,
                "ok": False,
                "rev": rev,
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "step": getattr(exc, "step", None),
                    "rolled_back": bool(getattr(exc, "rolled_back", False)),
                    "hint": exc.hint,
                    "details": exc.details,
                },
                "ctx": ctx,
            }
        except Exception as exc:
            tb_tail = traceback.format_exc().splitlines()[-6:]
            print(f"[blender-mcp] unhandled exception in '{op}': {exc}", file=sys.stderr)
            rev, ctx = self._safe_refresh()
            return {
                "id": req_id,
                "ok": False,
                "rev": rev,
                "error": {
                    "code": "ERR_INTERNAL",
                    "message": f"Unhandled Blender error in '{op}': {exc}",
                    "rolled_back": bool(getattr(exc, "rolled_back", False)),
                    "details": {"traceback": tb_tail},
                },
                "ctx": ctx,
            }
