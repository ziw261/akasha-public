from datetime import UTC, datetime, timedelta
from uuid import uuid4

from akasha.enums import (
    CallerAgent,
    MemoryType,
    Persona,
    Platform,
    Purpose,
    SourceKind,
    SurfaceContext,
    Visibility,
)
from akasha.models import CompiledBlock, Memory
from akasha.policy import can_forget_memory, can_read_block, can_read_memory, can_write_memory
from akasha.schemas import ContextEnvelope, MemoryCreate
from akasha.service import _rank_by_lexical_query, is_memory_current


def _context(
    actor_person_id=None,
    surface_context=SurfaceContext.DISCORD_DM,
    context_id="dm-1",
    repo_path=None,
    family_id=None,
    platform=Platform.DISCORD,
) -> ContextEnvelope:
    return ContextEnvelope(
        caller_agent=CallerAgent.HERMES,
        persona=Persona.NANAMI,
        platform=platform,
        actor_person_id=actor_person_id,
        family_id=family_id,
        surface_context=surface_context,
        context_id=context_id,
        purpose=Purpose.CHAT,
        repo_path=repo_path,
    )


def _memory(
    owner_person_id,
    visibility,
    family_id=None,
    context_id=None,
    project_ref=None,
    platform=None,
) -> Memory:
    return Memory(
        owner_person_id=owner_person_id,
        family_id=family_id,
        platform=platform,
        memory_type=MemoryType.PREFERENCE,
        visibility=visibility,
        source=SourceKind.ASSERTED,
        content="prefers concise replies",
        context_id=context_id,
        project_ref=project_ref,
    )


def test_private_memory_read_allowed_only_for_owner_in_private_context():
    owner = uuid4()
    memory = _memory(owner, Visibility.PRIVATE_TO_PERSON)

    assert can_read_memory(_context(owner, SurfaceContext.DISCORD_DM), memory)
    assert can_read_memory(_context(owner, SurfaceContext.PRIVATE_CLI), memory)
    assert not can_read_memory(_context(owner, SurfaceContext.FAMILY_CHANNEL), memory)
    assert not can_read_memory(_context(uuid4(), SurfaceContext.DISCORD_DM), memory)


def test_private_memory_write_denied_from_family_channel():
    owner = uuid4()
    payload = MemoryCreate(
        owner_person_id=owner,
        memory_type=MemoryType.PREFERENCE,
        content="private fact",
        visibility=Visibility.PRIVATE_TO_PERSON,
    )

    allowed, reason = can_write_memory(_context(owner, SurfaceContext.FAMILY_CHANNEL), payload)

    assert not allowed
    assert reason == "private memories can only be written from private-safe contexts"


def test_channel_memory_requires_matching_channel():
    memory = _memory(
        None,
        Visibility.VISIBLE_IN_CHANNEL,
        context_id="family-1",
        platform=Platform.DISCORD,
    )

    assert can_read_memory(_context(None, SurfaceContext.FAMILY_CHANNEL, "family-1"), memory)
    assert not can_read_memory(_context(None, SurfaceContext.FAMILY_CHANNEL, "family-2"), memory)
    assert not can_read_memory(
        _context(
            None,
            SurfaceContext.FAMILY_CHANNEL,
            "family-1",
            platform=Platform.WEIXIN,
        ),
        memory,
    )


def test_family_memory_requires_matching_family_id():
    family = uuid4()
    other_family = uuid4()
    memory = _memory(None, Visibility.VISIBLE_TO_FAMILY, family_id=family)

    assert can_read_memory(
        _context(
            None,
            SurfaceContext.FAMILY_CHANNEL,
            "family-channel",
            family_id=family,
        ),
        memory,
    )
    assert not can_read_memory(
        _context(
            None,
            SurfaceContext.FAMILY_CHANNEL,
            "other-channel",
            family_id=other_family,
        ),
        memory,
    )
    assert not can_read_memory(
        _context(None, SurfaceContext.DISCORD_DM, "dm-1"),
        memory,
    )


def test_project_memory_requires_matching_repo_context():
    memory = _memory(None, Visibility.PROJECT_SCOPED, project_ref="/repo/akasha")

    assert can_read_memory(
        _context(None, SurfaceContext.REPO_CLI, context_id="cli-1", repo_path="/repo/akasha"),
        memory,
    )
    assert not can_read_memory(
        _context(None, SurfaceContext.REPO_CLI, context_id="cli-1", repo_path="/repo/other"),
        memory,
    )
    assert not can_read_memory(
        _context(
            None,
            SurfaceContext.FAMILY_CHANNEL,
            context_id="family-1",
            repo_path="/repo/akasha",
        ),
        memory,
    )


def test_private_compiled_block_follows_same_private_context_rule():
    owner = uuid4()
    block = CompiledBlock(
        block_scope=Visibility.PRIVATE_TO_PERSON,
        owner_person_id=owner,
        content="private preference block",
        token_estimate=3,
    )

    assert can_read_block(_context(owner, SurfaceContext.PRIVATE_CLI), block)
    assert not can_read_block(_context(owner, SurfaceContext.FAMILY_CHANNEL), block)
    assert not can_read_block(_context(uuid4(), SurfaceContext.PRIVATE_CLI), block)


def test_channel_compiled_block_requires_platform_and_channel_match():
    block = CompiledBlock(
        block_scope=Visibility.VISIBLE_IN_CHANNEL,
        platform=Platform.DISCORD,
        context_id="shared-id",
        content="channel block",
        token_estimate=2,
    )
    missing_platform = CompiledBlock(
        block_scope=Visibility.VISIBLE_IN_CHANNEL,
        context_id="shared-id",
        content="legacy unsafe block",
        token_estimate=3,
    )

    assert can_read_block(_context(None, SurfaceContext.FAMILY_CHANNEL, "shared-id"), block)
    assert not can_read_block(
        _context(None, SurfaceContext.FAMILY_CHANNEL, "shared-id", platform=Platform.WEIXIN),
        block,
    )
    assert not can_read_block(
        _context(None, SurfaceContext.FAMILY_CHANNEL, "shared-id"),
        missing_platform,
    )


def test_agent_only_forget_preserves_owner_check():
    owner = uuid4()
    other = uuid4()
    memory = _memory(owner, Visibility.VISIBLE_TO_AGENT_ONLY)

    assert can_forget_memory(_context(owner, SurfaceContext.PRIVATE_CLI), memory)
    assert not can_forget_memory(_context(other, SurfaceContext.PRIVATE_CLI), memory)
    assert not can_forget_memory(_context(owner, SurfaceContext.FAMILY_CHANNEL), memory)


def test_family_forget_requires_readable_family_surface():
    family = uuid4()
    memory = _memory(None, Visibility.VISIBLE_TO_FAMILY, family_id=family)

    assert can_forget_memory(
        _context(uuid4(), SurfaceContext.FAMILY_CHANNEL, family_id=family),
        memory,
    )
    assert not can_forget_memory(
        _context(uuid4(), SurfaceContext.GROUP_CHAT, family_id=family),
        memory,
    )


def test_memory_temporal_validity_filters_expired_and_future_memories():
    now = datetime.now(UTC)
    current = _memory(None, Visibility.OPERATIONAL)
    expired = _memory(None, Visibility.OPERATIONAL)
    future = _memory(None, Visibility.OPERATIONAL)
    ended = _memory(None, Visibility.OPERATIONAL)

    expired.expires_at = now - timedelta(seconds=1)
    future.valid_from = now + timedelta(seconds=1)
    ended.valid_until = now

    assert is_memory_current(current, now)
    assert not is_memory_current(expired, now)
    assert not is_memory_current(future, now)
    assert not is_memory_current(ended, now)


def test_lexical_query_ranks_exact_phrase_then_token_matches():
    exact = _memory(None, Visibility.OPERATIONAL)
    exact.content = "Sam prefers quiet ramen shops near home"
    exact.importance = 1
    exact.created_at = datetime(2026, 1, 3, tzinfo=UTC)

    token_match = _memory(None, Visibility.OPERATIONAL)
    token_match.content = "Quiet places with excellent ramen are useful backups"
    token_match.importance = 10
    token_match.created_at = datetime(2026, 1, 2, tzinfo=UTC)

    miss = _memory(None, Visibility.OPERATIONAL)
    miss.content = "Coffee notes belong elsewhere"
    miss.importance = 100
    miss.created_at = datetime(2026, 1, 4, tzinfo=UTC)

    ranked = _rank_by_lexical_query([token_match, miss, exact], "quiet ramen shops")

    assert ranked == [exact, token_match]


def test_lexical_query_uses_whole_tokens_and_handles_blank_query():
    subword_only = _memory(None, Visibility.OPERATIONAL)
    subword_only.content = "A started category note should not match"
    subword_only.created_at = datetime(2026, 1, 3, tzinfo=UTC)

    phrase_subword_only = _memory(None, Visibility.OPERATIONAL)
    phrase_subword_only.content = "A smart classroom note should not match"
    phrase_subword_only.created_at = datetime(2026, 1, 4, tzinfo=UTC)

    direct = _memory(None, Visibility.OPERATIONAL)
    direct.content = "Art notes belong here"
    direct.created_at = datetime(2026, 1, 2, tzinfo=UTC)

    assert _rank_by_lexical_query([subword_only, direct], "art") == [direct]
    assert _rank_by_lexical_query([phrase_subword_only], "art class") == []
    assert _rank_by_lexical_query([direct], "   ") == []


def test_lexical_query_prefers_importance_before_repetition_count():
    important = _memory(None, Visibility.OPERATIONAL)
    important.content = "Ramen backup"
    important.importance = 10
    important.created_at = datetime(2026, 1, 2, tzinfo=UTC)

    repetitive = _memory(None, Visibility.OPERATIONAL)
    repetitive.content = "Ramen ramen ramen backup"
    repetitive.importance = 1
    repetitive.created_at = datetime(2026, 1, 3, tzinfo=UTC)

    assert _rank_by_lexical_query([repetitive, important], "ramen backup") == [
        important,
        repetitive,
    ]


def test_lexical_exact_phrase_ignores_stopwords_symmetrically():
    exact = _memory(None, Visibility.OPERATIONAL)
    exact.content = "The cat in hat note"
    exact.importance = 1
    exact.created_at = datetime(2026, 1, 2, tzinfo=UTC)

    token_match = _memory(None, Visibility.OPERATIONAL)
    token_match.content = "Cat likes a bright hat"
    token_match.importance = 10
    token_match.created_at = datetime(2026, 1, 3, tzinfo=UTC)

    assert _rank_by_lexical_query([token_match, exact], "cat in hat") == [
        exact,
        token_match,
    ]


def test_channel_forget_requires_nonnull_platform():
    """can_forget_memory must reject VISIBLE_IN_CHANNEL memories with platform=None."""
    memory = _memory(None, Visibility.VISIBLE_IN_CHANNEL, context_id="chan-1", platform=None)
    ctx = _context(None, SurfaceContext.FAMILY_CHANNEL, "chan-1")
    assert not can_forget_memory(ctx, memory)


def test_channel_forget_requires_truthy_context_id():
    """can_forget_memory must reject when context.context_id is falsy (None/empty)."""
    memory = _memory(
        None, Visibility.VISIBLE_IN_CHANNEL, context_id=None, platform=Platform.DISCORD,
    )
    ctx = _context(None, SurfaceContext.FAMILY_CHANNEL, None)
    assert not can_forget_memory(ctx, memory)


def test_channel_forget_requires_matching_context_id():
    """can_forget_memory must reject when context.context_id != memory.context_id."""
    memory = _memory(
        None, Visibility.VISIBLE_IN_CHANNEL, context_id="chan-a", platform=Platform.DISCORD,
    )
    ctx = _context(None, SurfaceContext.FAMILY_CHANNEL, "chan-b")
    assert not can_forget_memory(ctx, memory)


def test_channel_forget_allowed_with_proper_scope():
    """can_forget_memory still allows a properly-scoped channel memory with actor."""
    actor = uuid4()
    memory = _memory(
        None, Visibility.VISIBLE_IN_CHANNEL, context_id="chan-1", platform=Platform.DISCORD,
    )
    ctx = _context(actor, SurfaceContext.FAMILY_CHANNEL, "chan-1")
    assert can_forget_memory(ctx, memory)


def test_project_forget_requires_truthy_repo_path():
    """can_forget_memory must reject PROJECT_SCOPED when context.repo_path is None."""
    memory = _memory(None, Visibility.PROJECT_SCOPED, project_ref="/repo/akasha")
    ctx = _context(None, SurfaceContext.REPO_CLI, context_id="cli-1", repo_path=None)
    assert not can_forget_memory(ctx, memory)


def test_project_forget_requires_nonnull_project_ref():
    """can_forget_memory must reject PROJECT_SCOPED when memory.project_ref is None."""
    memory = _memory(None, Visibility.PROJECT_SCOPED, project_ref=None)
    ctx = _context(None, SurfaceContext.REPO_CLI, context_id="cli-1", repo_path="/repo/akasha")
    assert not can_forget_memory(ctx, memory)


def test_project_forget_allowed_with_proper_scope():
    """can_forget_memory still allows a properly-scoped project memory."""
    memory = _memory(None, Visibility.PROJECT_SCOPED, project_ref="/repo/akasha")
    ctx = _context(None, SurfaceContext.REPO_CLI, context_id="cli-1", repo_path="/repo/akasha")
    assert can_forget_memory(ctx, memory)


def test_channel_write_requires_platform():
    """can_write_memory must reject VISIBLE_IN_CHANNEL memories with platform=None."""
    payload = MemoryCreate(
        memory_type=MemoryType.PREFERENCE,
        content="channel fact",
        visibility=Visibility.VISIBLE_IN_CHANNEL,
        context_id="chan-1",
        platform=None,
    )
    ctx = _context(None, SurfaceContext.FAMILY_CHANNEL, "chan-1")
    allowed, reason = can_write_memory(ctx, payload)
    assert not allowed
    assert reason == "channel-visible memories require platform"