from __future__ import annotations

import asyncio
import hmac
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlparse

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from .client import ACPError
from .session import BlenderACPSessionManager

SIDECAR_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Blender ACP Sidecar</title>
<style>
  :root {
    --bg: #1d1d1d;
    --panel: #282828;
    --panel-alt: #303030;
    --border: #3d3d3d;
    --text: #e6e6e6;
    --muted: #9e9e9e;
    --blue: #4772b3;
    --blue-hi: #5a87cc;
    --orange: #e87d0d;
    --green: #4caf50;
    --red: #d9534f;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 13px; }
  body { display: flex; flex-direction: column; }

  header {
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 8px 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .top-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .brand { font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--red); display: inline-block; }
  .dot.ok { background: var(--green); }
  .actions { display: flex; gap: 6px; }
  button {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 4px 9px;
    font-size: 12px;
    cursor: pointer;
  }
  button:hover { border-color: #666; }
  button.primary { background: var(--blue); border-color: var(--blue); color: #fff; }
  button.primary:hover { background: var(--blue-hi); }
  button.danger { background: var(--red); border-color: var(--red); color: #fff; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }

  .ctx-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
  }
  .pill {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 2px 8px;
  }
  .pill strong { color: var(--text); font-weight: 600; }

  #timeline {
    flex: 1;
    overflow-y: auto;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .msg {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
    white-space: pre-wrap;
    word-break: break-word;
    line-height: 1.45;
  }
  .msg.user { background: #233044; border-color: #354c6e; align-self: flex-end; max-width: 92%; }
  .msg.assistant { align-self: stretch; }
  .msg.error { border-color: var(--red); color: #ffb3b0; }
  .msg.system { color: var(--muted); font-size: 12px; border-style: dashed; }
  .msg-label { font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 4px; }

  details.card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
  }
  details.card summary { cursor: pointer; font-family: var(--mono); font-size: 12px; color: var(--muted); }
  details.card.tool summary { color: #9fc5ff; }
  details.card.thought summary { color: #c7b8ff; }
  pre.code {
    margin: 6px 0 0 0;
    padding: 6px;
    background: var(--bg);
    border-radius: 4px;
    overflow-x: auto;
    font-family: var(--mono);
    font-size: 11px;
    color: #d6d6d6;
  }
  img.vp-thumb {
    max-width: 100%;
    border-radius: 4px;
    margin-top: 6px;
    border: 1px solid var(--border);
  }
  .turn-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 11px;
    color: var(--muted);
    padding: 2px 4px;
  }

  #perm-bar {
    display: none;
    background: #332718;
    border-top: 2px solid var(--orange);
    padding: 10px 12px;
    gap: 8px;
    flex-direction: column;
  }
  #perm-bar.visible { display: flex; }
  .perm-title { font-weight: 600; color: #ffcf96; }
  .perm-desc { font-family: var(--mono); font-size: 11px; color: var(--text); white-space: pre-wrap; }
  .perm-btns { display: flex; flex-wrap: wrap; gap: 6px; }

  footer {
    background: var(--panel);
    border-top: 1px solid var(--border);
    padding: 8px 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .opts-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; font-size: 12px; color: var(--muted); }
  .opts-row label { display: inline-flex; align-items: center; gap: 4px; cursor: pointer; }
  .input-row { display: flex; gap: 6px; }
  textarea {
    flex: 1;
    min-height: 44px;
    max-height: 160px;
    resize: vertical;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 8px;
    font-family: var(--sans);
    font-size: 13px;
  }
  textarea:focus { outline: none; border-color: var(--blue); }
</style>
</head>
<body>
  <header>
    <div class="top-row">
      <div class="brand">
        <span id="blender-dot" class="dot" title="Blender IPC"></span>
        <span>Blender ACP Sidecar</span>
        <span id="agent-badge" class="pill">agent: starting...</span>
      </div>
      <div class="actions">
        <button id="btn-undo" title="Undo last agent turn in Blender">Undo</button>
        <button id="btn-new" title="Start a fresh ACP session">New</button>
      </div>
    </div>
    <div id="ctx-bar" class="ctx-bar">
      <span class="pill">Waiting for Blender context...</span>
    </div>
  </header>

  <main id="timeline"></main>

  <section id="perm-bar">
    <div class="perm-title" id="perm-title">Permission Requested</div>
    <div class="perm-desc" id="perm-desc"></div>
    <div class="perm-btns" id="perm-btns"></div>
  </section>

  <footer>
    <div class="opts-row">
      <div>
        <label><input type="checkbox" id="chk-ctx" checked /> Attach Context</label>
        <label style="margin-left:10px;"><input type="checkbox" id="chk-vp" /> Attach Viewport</label>
      </div>
      <span id="status-text">Connecting...</span>
    </div>
    <div class="input-row">
      <textarea id="prompt-input" placeholder="Ask agy to model, inspect, verify, or shade in Blender... (Ctrl+Enter to send)"></textarea>
      <button id="btn-send" class="primary">Send</button>
      <button id="btn-cancel" class="danger" style="display:none;">Cancel</button>
    </div>
  </footer>

<script>
(() => {
  const params = new URLSearchParams(window.location.search);
  const token = params.get("token") || "";
  const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${wsProto}//${window.location.host}/ws?token=${encodeURIComponent(token)}`;

  const timeline = document.getElementById("timeline");
  const ctxBar = document.getElementById("ctx-bar");
  const blenderDot = document.getElementById("blender-dot");
  const agentBadge = document.getElementById("agent-badge");
  const statusText = document.getElementById("status-text");
  const promptInput = document.getElementById("prompt-input");
  const btnSend = document.getElementById("btn-send");
  const btnCancel = document.getElementById("btn-cancel");
  const btnUndo = document.getElementById("btn-undo");
  const btnNew = document.getElementById("btn-new");
  const chkCtx = document.getElementById("chk-ctx");
  const chkVp = document.getElementById("chk-vp");
  const permBar = document.getElementById("perm-bar");
  const permTitle = document.getElementById("perm-title");
  const permDesc = document.getElementById("perm-desc");
  const permBtns = document.getElementById("perm-btns");

  let ws = null;
  let currentAssistantEl = null;
  let currentThoughtEl = null;
  let isTurnActive = false;
  let lastBlenderVersion = null;
  const toolCards = new Map();
  const permQueue = [];

  function scrollBottom() {
    timeline.scrollTop = timeline.scrollHeight;
  }

  function setTurnActive(active) {
    isTurnActive = !!active;
    btnSend.style.display = active ? "none" : "inline-block";
    btnCancel.style.display = active ? "inline-block" : "none";
    statusText.textContent = active ? "Agent working..." : "Ready";
  }

  function renderCtx(connected, rev, ctx, version) {
    if (Array.isArray(version)) lastBlenderVersion = version;
    const shownVersion = Array.isArray(version) ? version : lastBlenderVersion;
    blenderDot.classList.toggle("ok", !!connected);
    ctxBar.innerHTML = "";
    const addPill = (label, val) => {
      const s = document.createElement("span");
      s.className = "pill";
      s.textContent = `${label}: `;
      const st = document.createElement("strong");
      st.textContent = String(val);
      s.appendChild(st);
      ctxBar.appendChild(s);
    };
    if (!connected) {
      addPill("Blender", "disconnected");
      return;
    }
    if (Array.isArray(shownVersion)) addPill("Blender", shownVersion.join("."));
    addPill("rev", rev ?? 0);
    if (ctx) {
      if (ctx.mode) addPill("mode", ctx.mode);
      if (ctx.active && ctx.active.name) {
        addPill("active", `${ctx.active.name} (${ctx.active.type})`);
      }
      if (typeof ctx.selected_total === "number") addPill("sel", ctx.selected_total);
      if (typeof ctx.frame === "number") addPill("frame", ctx.frame);
    }
  }

  function createSafeImage(mimeType, dataB64) {
    if (typeof dataB64 !== "string" || !/^[A-Za-z0-9+/=]+$/.test(dataB64)) return null;
    const safeMime = (typeof mimeType === "string" && /^image\/(webp|png|jpeg|gif)$/i.test(mimeType))
      ? mimeType
      : "image/webp";
    const img = document.createElement("img");
    img.className = "vp-thumb";
    img.src = `data:${safeMime};base64,${dataB64}`;
    return img;
  }

  function appendMessage(kind, text, viewportPreview = null) {
    currentAssistantEl = null;
    currentThoughtEl = null;
    const div = document.createElement("div");
    div.className = `msg ${kind}`;
    const labelEl = document.createElement("div");
    labelEl.className = "msg-label";
    labelEl.textContent = String(kind);
    const bodyEl = document.createElement("div");
    bodyEl.textContent = String(text ?? "");
    div.appendChild(labelEl);
    div.appendChild(bodyEl);
    if (viewportPreview && viewportPreview.data_b64) {
      const img = createSafeImage(viewportPreview.mime_type, viewportPreview.data_b64);
      if (img) div.appendChild(img);
    }
    timeline.appendChild(div);
    scrollBottom();
    return div;
  }

  function appendAssistantChunk(text) {
    currentThoughtEl = null;
    if (!currentAssistantEl) {
      const div = document.createElement("div");
      div.className = "msg assistant";
      div.innerHTML = `<div class="msg-label">assistant</div><div class="body"></div>`;
      timeline.appendChild(div);
      currentAssistantEl = div.querySelector(".body");
    }
    currentAssistantEl.textContent += text;
    scrollBottom();
  }

  function appendThoughtChunk(text) {
    currentAssistantEl = null;
    if (!currentThoughtEl) {
      const det = document.createElement("details");
      det.className = "card thought";
      det.innerHTML = `<summary>Thinking...</summary><pre class="code"></pre>`;
      timeline.appendChild(det);
      currentThoughtEl = det.querySelector("pre");
    }
    currentThoughtEl.textContent += text;
    scrollBottom();
  }

  function handleAcpUpdate(update) {
    const kind = update.sessionUpdate || "";
    if (kind === "agent_message_chunk") {
      const text = update.content && update.content.text ? update.content.text : "";
      if (text) appendAssistantChunk(text);
      return;
    }
    if (kind === "agent_thought_chunk") {
      const text = update.content && update.content.text ? update.content.text : "";
      if (text) appendThoughtChunk(text);
      return;
    }
    if (kind === "tool_call" || kind === "tool_call_update") {
      currentAssistantEl = null;
      currentThoughtEl = null;
      const id = update.toolCallId || `tc_${Date.now()}`;
      let card = toolCards.get(id);
      if (!card) {
        card = document.createElement("details");
        card.className = "card tool";
        card.innerHTML = `<summary></summary><div class="tc-body"></div>`;
        timeline.appendChild(card);
        toolCards.set(id, card);
      }
      const title = update.title || update.name || card.dataset.title || id;
      card.dataset.title = title;
      const status = update.status || (kind === "tool_call" ? "running" : "updated");
      card.querySelector("summary").textContent = `[${status}] ${title}`;
      const body = card.querySelector(".tc-body");
      const raw = update.rawOutput ?? update.rawInput ?? update.content;
      if (raw !== undefined) {
        body.innerHTML = "";
        // Render any inline image blocks (e.g. viewport.capture)
        if (Array.isArray(update.content)) {
          for (const block of update.content) {
            if (!block) continue;
            const inner = block.content || block;
            if (inner && inner.type === "image" && inner.data) {
              const img = createSafeImage(inner.mimeType || "image/webp", inner.data);
              if (img) body.appendChild(img);
            }
          }
        }
        const pre = document.createElement("pre");
        pre.className = "code";
        pre.textContent = typeof raw === "string" ? raw : JSON.stringify(raw, null, 2);
        body.appendChild(pre);
      }
      scrollBottom();
      return;
    }
    if (kind === "plan" && Array.isArray(update.entries)) {
      const lines = update.entries.map(e => `[${e.status || "pending"}] ${e.content || ""}`).join("\n");
      appendMessage("system", `Plan:\n${lines}`);
    }
  }

  function renderTurnFooter(ev) {
    currentAssistantEl = null;
    currentThoughtEl = null;
    const row = document.createElement("div");
    row.className = "turn-footer";
    const span = document.createElement("span");
    span.textContent = `Turn complete (${ev.stop_reason || "end_turn"}) • rev ${ev.blender_rev ?? 0}`;
    row.appendChild(span);
    if (ev.undo_steps_added && ev.undo_steps_added > 0) {
      const b = document.createElement("button");
      b.textContent = `Undo Turn (${ev.undo_steps_added})`;
      b.onclick = () => sendWs({ type: "undo", steps: ev.undo_steps_added });
      row.appendChild(b);
    }
    timeline.appendChild(row);
    scrollBottom();
  }

  function renderPermBar() {
    if (permQueue.length === 0) {
      permBar.classList.remove("visible");
      return;
    }
    const p = permQueue[0];
    permBar.classList.add("visible");
    const tc = p.toolCall || {};
    permTitle.textContent = p.title || tc.title || "Agent Permission Request";
    permDesc.textContent = p.description || (tc.rawInput ? JSON.stringify(tc.rawInput, null, 2) : "");
    permBtns.innerHTML = "";
    const opts = Array.isArray(p.options) && p.options.length ? p.options : [
      { optionId: "allow_once", name: "Allow Once", kind: "allow_once" },
      { optionId: "reject_once", name: "Reject", kind: "reject_once" }
    ];
    for (const opt of opts) {
      const b = document.createElement("button");
      b.textContent = opt.name || opt.optionId;
      if ((opt.kind || "").startsWith("allow")) b.className = "primary";
      if ((opt.kind || "").startsWith("reject")) b.className = "danger";
      b.onclick = () => {
        sendWs({ type: "permission_response", perm_id: p.perm_id, option_id: opt.optionId });
        permQueue.shift();
        renderPermBar();
      };
      permBtns.appendChild(b);
    }
  }

  function sendWs(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }

  function connect() {
    ws = new WebSocket(wsUrl);
    ws.onopen = () => { statusText.textContent = "Connected"; };
    ws.onclose = () => {
      statusText.textContent = "Disconnected — retrying...";
      setTimeout(connect, 1500);
    };
    ws.onmessage = (evt) => {
      const ev = JSON.parse(evt.data);
      if (ev.type === "state_snapshot") {
        timeline.innerHTML = "";
        toolCards.clear();
        currentAssistantEl = null;
        currentThoughtEl = null;
        const name = (ev.agent_info && ev.agent_info.name) || (ev.agent_cmd && ev.agent_cmd[0]) || "acp";
        agentBadge.textContent = `agent: ${name}`;
        renderCtx(ev.blender_connected, ev.blender_rev, ev.blender_ctx, ev.blender_version);
        setTurnActive(!!ev.turn_active);
        for (const item of (ev.timeline || [])) {
          if (item.kind === "user") {
            appendMessage("user", item.text, item.viewport_attached || null);
          } else if (item.kind === "acp_update") {
            handleAcpUpdate(item.update || {});
          } else if (item.kind === "turn_meta") {
            renderTurnFooter(item);
          } else if (item.kind === "error") {
            appendMessage("error", item.message || "Error");
          }
        }
        permQueue.length = 0;
        for (const p of (ev.pending_permissions || [])) permQueue.push(p);
        renderPermBar();
      } else if (ev.type === "blender_ctx") {
        renderCtx(ev.blender_connected, ev.blender_rev, ev.blender_ctx, ev.blender_version);
      } else if (ev.type === "timeline_item") {
        const item = ev.item;
        if (item.kind === "user") {
          appendMessage("user", item.text, item.viewport_attached || null);
        } else if (item.kind === "error") {
          setTurnActive(false);
          appendMessage("error", item.message || "Error");
        }
      } else if (ev.type === "acp_update") {
        handleAcpUpdate(ev.update || {});
      } else if (ev.type === "turn_started") {
        setTurnActive(true);
      } else if (ev.type === "turn_completed") {
        setTurnActive(false);
        renderTurnFooter(ev);
      } else if (ev.type === "turn_cancelled") {
        setTurnActive(false);
        appendMessage("system", "Turn cancelled.");
      } else if (ev.type === "permission_request") {
        permQueue.push(ev);
        renderPermBar();
      } else if (ev.type === "permission_resolved") {
        const idx = permQueue.findIndex(p => p.perm_id === ev.perm_id);
        if (idx !== -1) {
          permQueue.splice(idx, 1);
          renderPermBar();
        }
      } else if (ev.type === "blender_undo") {
        renderCtx(true, ev.blender_rev, ev.blender_ctx, ev.blender_version);
        appendMessage(ev.ok ? "system" : "error", ev.ok ? `Undid ${ev.steps} step(s) in Blender.` : `Undo failed: ${ev.error && ev.error.message}`);
      } else if (ev.type === "error") {
        setTurnActive(false);
        appendMessage("error", ev.message || "Unknown error");
      }
    };
  }

  function submitPrompt() {
    if (isTurnActive) return;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const text = promptInput.value.trim();
    if (!text) return;
    promptInput.value = "";
    sendWs({
      type: "prompt",
      text,
      include_context: chkCtx.checked,
      include_viewport: chkVp.checked,
    });
  }

  btnSend.onclick = submitPrompt;
  btnCancel.onclick = () => sendWs({ type: "cancel" });
  btnUndo.onclick = () => sendWs({ type: "undo", steps: 1 });
  btnNew.onclick = () => sendWs({ type: "new_session" });
  promptInput.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      submitPrompt();
    }
  });

  connect();
})();
</script>
</body>
</html>
"""


def create_sidecar_app(
    manager: BlenderACPSessionManager,
    *,
    auth_token: str | None = None,
    manage_lifespan: bool = True,
    allow_unauthenticated: bool = False,
) -> tuple[Starlette, str]:
    """Creates the Starlette ASGI app serving the Blender ACP Sidecar UI & WebSocket."""
    if auth_token is not None:
        if auth_token == "" and not allow_unauthenticated:
            raise ValueError("auth_token must not be empty unless allow_unauthenticated=True.")
        token = auth_token
    else:
        token = "" if allow_unauthenticated else secrets.token_urlsafe(24)

    def _authorized(provided: str | None) -> bool:
        if not token:
            return bool(allow_unauthenticated)
        if not provided:
            return False
        return hmac.compare_digest(provided, token)

    def _extract_token(request: Request | WebSocket) -> str | None:
        auth_hdr = request.headers.get("authorization")
        if auth_hdr and auth_hdr.lower().startswith("bearer "):
            bearer = auth_hdr[7:].strip()
            if bearer:
                return bearer
        return request.query_params.get("token") or request.headers.get("x-bridge-token")

    def _origin_allowed(websocket: WebSocket) -> bool:
        origin = websocket.headers.get("origin")
        if not origin:
            return True
        parsed = urlparse(origin)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        origin_host = parsed.hostname.lower()
        req_host_hdr = (websocket.headers.get("host") or "").strip().lower()
        req_host = req_host_hdr.split(":", 1)[0] if not req_host_hdr.startswith("[") else req_host_hdr.split("]", 1)[0].lstrip("[")
        return origin_host == req_host or origin_host in ("127.0.0.1", "localhost", "::1")

    @asynccontextmanager
    async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
        if manage_lifespan:
            try:
                await manager.start()
            except Exception:
                await manager.close()
                raise
        try:
            yield
        finally:
            if manage_lifespan:
                await manager.close()

    async def _index(request: Request) -> Response:
        if not _authorized(_extract_token(request)):
            return PlainTextResponse("Unauthorized: missing or invalid sidecar token.", status_code=401)
        return HTMLResponse(SIDECAR_HTML)

    async def _health(request: Request) -> JSONResponse:
        if not _authorized(_extract_token(request)):
            return JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)
        snap = manager.snapshot_state()
        return JSONResponse(
            {
                "ok": True,
                "agent_running": snap["agent_running"],
                "session_id": snap["session_id"],
                "blender_connected": snap["blender_connected"],
                "blender_rev": snap["blender_rev"],
            }
        )

    async def _ws_endpoint(websocket: WebSocket) -> None:
        if not _authorized(_extract_token(websocket)):
            await websocket.close(code=4401)
            return
        if not _origin_allowed(websocket):
            await websocket.close(code=4403)
            return

        await websocket.accept()
        send_lock = asyncio.Lock()

        async def _sink(event: dict[str, Any]) -> None:
            async with send_lock:
                await websocket.send_json(event)

        async def _safe_send_error(message: str) -> None:
            try:
                await _sink({"type": "error", "message": message})
            except Exception:
                pass

        manager.subscribe(_sink)
        prompt_tasks: set[asyncio.Task[Any]] = set()

        try:
            await _sink(manager.snapshot_state())
            while True:
                try:
                    msg = await websocket.receive_json()
                except WebSocketDisconnect:
                    raise
                except Exception:
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = msg.get("type")

                if mtype == "prompt":
                    text = str(msg.get("text") or "")
                    include_ctx = bool(msg.get("include_context", True))
                    include_vp = bool(msg.get("include_viewport", False))

                    async def _run_prompt(
                        p_text: str = text,
                        p_ctx: bool = include_ctx,
                        p_vp: bool = include_vp,
                    ) -> None:
                        try:
                            await manager.send_prompt(
                                p_text,
                                include_context=p_ctx,
                                include_viewport=p_vp,
                            )
                        except ACPError:
                            # send_prompt already broadcast a timeline_item error to all tabs
                            pass
                        except Exception as exc:
                            await _safe_send_error(str(exc))

                    task = asyncio.create_task(_run_prompt())
                    prompt_tasks.add(task)
                    task.add_done_callback(prompt_tasks.discard)

                elif mtype == "permission_response":
                    perm_id = str(msg.get("perm_id") or "")
                    option_id = msg.get("option_id")
                    await manager.resolve_permission(
                        perm_id,
                        str(option_id) if option_id is not None else None,
                    )

                elif mtype == "cancel":
                    try:
                        await manager.cancel_turn()
                    except Exception as exc:
                        await _safe_send_error(str(exc))

                elif mtype == "undo":
                    try:
                        steps = int(msg.get("steps", 1))
                    except (TypeError, ValueError):
                        await _safe_send_error("Invalid undo step count.")
                        continue
                    try:
                        await manager.undo_steps(steps)
                    except Exception as exc:
                        await _safe_send_error(str(exc))

                elif mtype == "new_session":
                    try:
                        await manager.new_session()
                    except Exception as exc:
                        await _safe_send_error(str(exc))

        except WebSocketDisconnect:
            pass
        finally:
            manager.unsubscribe(_sink)

    app = Starlette(
        routes=[
            Route("/", _index),
            Route("/health", _health),
            WebSocketRoute("/ws", _ws_endpoint),
        ],
        lifespan=_lifespan,
    )
    return app, token
