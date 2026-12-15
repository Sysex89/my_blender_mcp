# 1. Public client count & manual pump entry point on IPCServer
@property
def active_client_count(self) -> int:
    return len(self._clients)

def pump_once(self) -> float | None:
    return self._pump_main_thread()

# 2. Optional timer registration in IPCServer.start(self, *, register_timer: bool = True)
if register_timer:
    bpy.app.timers.register(
        self._pump_main_thread,
        first_interval=PUMP_IDLE_INTERVAL_S,
        persistent=True,
    )

# 3. Respect BLENDER_MCP_NO_GLOBAL_DISCOVERY & atomic writes in _bind_listener()
if os.environ.get("BLENDER_MCP_NO_GLOBAL_DISCOVERY") != "1":
    self._write_private_json(runtime / "blender-mcp.json", self._endpoint_info)

# Replace _write_private_json body with atomic temp + os.replace so ipc_client never reads partial JSON:
@staticmethod
def _write_private_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, raw)
    finally:
        os.close(fd)
    os.replace(tmp, path)