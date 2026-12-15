class AgentUndoTransaction:
    def __init__(self, label: str):
        self.label = f"Agent: {label}"

    def __enter__(self):
        # 1. Normalize mode before recording mutations to avoid Edit/Memfile splits.
        #    Prefer bmesh on mesh data in Object Mode; only stay in Edit Mode
        #    if the entire batch operates via bmesh.from_edit_mesh().
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set("EXEC_DEFAULT", False, mode="OBJECT")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            # Commit entire turn as one user-facing Ctrl+Z entry.
            bpy.ops.ed.undo_push(message=self.label)
            return False

        # Mid-flight failure: snapshot the partial dirty state as the new tip,
        # then immediately step back one entry to the exact pre-batch state.
        bpy.ops.ed.undo_push(message="__agent_rollback_tmp")
        bpy.ops.ed.undo()
        return False  # Propagate structured error to IPC response