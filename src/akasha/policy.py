from uuid import UUID

from akasha.enums import Purpose, SurfaceContext, Visibility
from akasha.models import CompiledBlock, Memory
from akasha.schemas import ContextEnvelope, MemoryCreate

PRIVATE_SAFE_CONTEXTS = {SurfaceContext.DISCORD_DM, SurfaceContext.PRIVATE_CLI}


def is_private_safe(context: ContextEnvelope) -> bool:
    return context.surface_context in PRIVATE_SAFE_CONTEXTS


def can_write_memory(context: ContextEnvelope, memory: MemoryCreate) -> tuple[bool, str | None]:
    if memory.visibility == Visibility.PRIVATE_TO_PERSON:
        if memory.owner_person_id is None:
            return False, "private memories require an owner_person_id"
        if context.actor_person_id != memory.owner_person_id:
            return False, "actor can only write private memories for themselves"
        if not is_private_safe(context):
            return False, "private memories can only be written from private-safe contexts"

    if memory.visibility == Visibility.VISIBLE_TO_FAMILY:
        if memory.family_id is None:
            return False, "family-visible memories require family_id"
        if context.family_id != memory.family_id:
            return False, "family-visible memories require matching context family_id"

    if memory.visibility == Visibility.VISIBLE_IN_CHANNEL:
        if not memory.context_id:
            return False, "channel-visible memories require context_id"
        if memory.platform is None:
            return False, "channel-visible memories require platform"
        if memory.platform != context.platform:
            return False, "channel-visible memory platform must match context platform"

    if memory.visibility == Visibility.PROJECT_SCOPED and not memory.project_ref:
        return False, "project-scoped memories require project_ref"

    if memory.visibility == Visibility.VISIBLE_TO_AGENT_ONLY:
        if context.surface_context not in {SurfaceContext.PRIVATE_CLI, SurfaceContext.REPO_CLI}:
            return False, "agent-only memories require a private CLI or repo CLI context"

    if memory.visibility == Visibility.OPERATIONAL:
        if context.purpose not in {Purpose.OPS, Purpose.CODING}:
            return False, "operational memories require ops or coding purpose"
        if context.surface_context not in {SurfaceContext.PRIVATE_CLI, SurfaceContext.REPO_CLI}:
            return False, "operational memories require private CLI or repo CLI context"

    return True, None


def can_read_memory(context: ContextEnvelope, memory: Memory) -> bool:
    return _can_read_scope(
        context,
        visibility=memory.visibility,
        owner_person_id=memory.owner_person_id,
        family_id=memory.family_id,
        platform=memory.platform,
        context_id=memory.context_id,
        project_ref=memory.project_ref,
    )


def can_read_block(context: ContextEnvelope, block: CompiledBlock) -> bool:
    if block.invalidated_at is not None:
        return False
    return _can_read_scope(
        context,
        visibility=block.block_scope,
        owner_person_id=block.owner_person_id,
        family_id=block.family_id,
        platform=block.platform,
        context_id=block.context_id,
        project_ref=block.project_ref,
    )


def _can_read_scope(
    context: ContextEnvelope,
    visibility: Visibility,
    owner_person_id: UUID | None,
    family_id: UUID | None,
    platform: str | None,
    context_id: str | None,
    project_ref: str | None,
) -> bool:
    if visibility == Visibility.PRIVATE_TO_PERSON:
        return (
            is_private_safe(context)
            and owner_person_id is not None
            and context.actor_person_id == owner_person_id
        )

    if visibility == Visibility.VISIBLE_TO_FAMILY:
        return context.surface_context in {
            SurfaceContext.DISCORD_DM,
            SurfaceContext.FAMILY_CHANNEL,
            SurfaceContext.PRIVATE_CLI,
        } and family_id is not None and context.family_id == family_id

    if visibility == Visibility.VISIBLE_IN_CHANNEL:
        return bool(
            context.context_id
            and context.context_id == context_id
            and platform is not None
            and context.platform == platform
        )

    if visibility == Visibility.PROJECT_SCOPED:
        return bool(
            context.surface_context in {SurfaceContext.REPO_CLI, SurfaceContext.PRIVATE_CLI}
            and context.repo_path
            and context.repo_path == project_ref
        )

    if visibility == Visibility.VISIBLE_TO_AGENT_ONLY:
        return context.surface_context in {
            SurfaceContext.PRIVATE_CLI,
            SurfaceContext.REPO_CLI,
        } and (owner_person_id is None or context.actor_person_id == owner_person_id)

    if visibility == Visibility.OPERATIONAL:
        return context.surface_context in {SurfaceContext.PRIVATE_CLI, SurfaceContext.REPO_CLI}

    return False


def can_forget_memory(context: ContextEnvelope, memory: Memory) -> bool:
    if memory.visibility == Visibility.PRIVATE_TO_PERSON:
        return (
            is_private_safe(context)
            and memory.owner_person_id is not None
            and context.actor_person_id == memory.owner_person_id
        )
    if memory.visibility == Visibility.VISIBLE_TO_FAMILY:
        return (
            context.surface_context in {
                SurfaceContext.DISCORD_DM,
                SurfaceContext.FAMILY_CHANNEL,
                SurfaceContext.PRIVATE_CLI,
            }
            and context.actor_person_id is not None
            and memory.family_id is not None
            and context.family_id == memory.family_id
        )
    if memory.visibility == Visibility.VISIBLE_IN_CHANNEL:
        return (
            context.actor_person_id is not None
            and context.context_id
            and context.context_id == memory.context_id
            and memory.platform is not None
            and context.platform == memory.platform
        )
    if memory.visibility == Visibility.PROJECT_SCOPED:
        return (
            context.surface_context in {SurfaceContext.REPO_CLI, SurfaceContext.PRIVATE_CLI}
            and context.repo_path
            and context.repo_path == memory.project_ref
            and memory.project_ref is not None
        )
    if memory.visibility in {Visibility.VISIBLE_TO_AGENT_ONLY, Visibility.OPERATIONAL}:
        return context.surface_context in {
            SurfaceContext.PRIVATE_CLI,
            SurfaceContext.REPO_CLI,
        } and (memory.owner_person_id is None or context.actor_person_id == memory.owner_person_id)
    return False