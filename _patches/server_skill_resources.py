from mcp.types import AnyUrl, Resource, ResourceTemplate

SKILLS_INDEX_URI = AnyUrl("blender://skills/index")


def list_skill_resources(
    registry: SkillRegistry,
    cfg: ServerConfig,
    ipc_client: BlenderIPCClient,
) -> list[Resource]:
    resources = [
        Resource(
            uri=SKILLS_INDEX_URI,
            name="Blender Workflow Skills Index",
            description="Context-filtered index of procedural modeling, node, and UV playbooks.",
            mimeType="application/json",
        )
    ]
    for doc, _ in registry.list_eligible(
        cfg,
        blender_version=ipc_client.blender_version,
        active_ctx=ipc_client.latest_ctx,
    ):
        resources.append(
            Resource(
                uri=AnyUrl(doc.uri),
                name=doc.meta.id,
                description=doc.meta.summary,
                mimeType="text/markdown",
            )
        )
    return resources


def read_skill_resource(
    uri: str,
    registry: SkillRegistry,
    cfg: ServerConfig,
    ipc_client: BlenderIPCClient,
) -> tuple[str, str]:
    """Returns (content, mime_type)."""
    if uri == "blender://skills/index":
        text = registry.render_index(
            cfg,
            blender_version=ipc_client.blender_version,
            active_ctx=ipc_client.latest_ctx,
        )
        return text, "application/json"

    prefix = "blender://skills/"
    if uri.startswith(prefix):
        skill_id = uri.removeprefix(prefix)
        doc = registry.get(skill_id, cfg, blender_version=ipc_client.blender_version)
        if doc is None:
            raise KeyError(f"Skill '{skill_id}' not found or disabled by current server policy.")
        return doc.body, "text/markdown"

    raise KeyError(f"Unsupported skill URI: '{uri}'")