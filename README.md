# Blender MCP

This is a personal experiment in giving an agent typed tools for Blender. Expect rough edges.

A two-part Model Context Protocol (MCP) integration for **Blender 4.2+ / 5.x**:

1. **`mcp_server/`** — Async MCP server with Pydantic v2 schemas, Draft-07 schema flattening, compact response serialization, skill playbooks, and framed IPC client (with automatic headless Blender spawning).
2. **`blender_extension/`** — Zero-pip-dependency Blender Extension with a background socket server, main-thread `bpy.app.timers` pump, debounced context watcher, single-turn undo/rollback transactions, and 15 domain handlers.

## Repository Layout

- `mcp_server/` — MCP entrypoint (`server.py`), tool registry (`registry.py`), Pydantic contracts (`schemas/`), IPC client (`ipc_client.py`), compact serializer (`compact.py`), schema flattener (`schema_flatten.py`), and Markdown workflow playbooks (`skills/`).
- `blender_extension/` — Extension entrypoint (`__init__.py`), manifest (`blender_manifest.toml`), IPC server (`ipc_server.py`), ambient context watcher (`context_watcher.py`), undo transactions (`transaction.py`), version compatibility layer (`compat.py`), headless launcher (`headless_runner.py`), and domain handlers (`handlers/`).
- `tests/` — Unit tests.
- `docs/` — Architecture notes, payload examples, and [AUDIT.md](docs/AUDIT.md).

## Installation

```bash
uv venv
uv pip install -e ".[dev]"
```

Run the MCP server over stdio:

```bash
blender-mcp --compact
```

Or over Streamable HTTP (2026 MCP spec, with optional `--stateless-http`):

```bash
blender-mcp --transport streamable-http --http-host 127.0.0.1 --http-port 8765
```

Or auto-spawn headless Blender on demand when no GUI instance is running:

```bash
blender-mcp --headless-blender-bin /path/to/blender --workspace-root /path/to/workspace
```

## ACP Sidecar UI (Host `agy` or Any ACP Agent Alongside Blender)

Launch the local ACP sidecar web UI (auto-injects `blender-mcp` into `session/new.mcpServers`, streams live Blender ambient context, renders tool calls / viewport snapshots / permission prompts, and supports per-turn Blender undo):

```bash
blender-mcp-acp --agent-cmd "agy acp --stdio"
```

You can also open it directly from Blender's 3D Viewport N-panel (`MCP` tab → **Open ACP Sidecar (agy)**).

## Running Tests

```bash
pytest -v
```

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
