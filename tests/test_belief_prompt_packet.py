"""Tests for belief inclusion in get_prompt_packet — gated, DISABLED-BY-DEFAULT,
privacy-critical.

get_prompt_packet now returns (blocks, memories, beliefs). Beliefs are only
populated when beliefs_surfacing_enabled=True, and only within eligibility scope.
"""
import os

import pytest
from sqlalchemy import create_engine, select, text

from akasha.db import make_session_factory, session_scope
from akasha.enums import (
    CallerAgent,
    MemoryStatus,
    MemoryType,
    Persona,
    Polarity,
    Purpose,
    SourceKind,
    SurfaceContext,
    Visibility,
)
from akasha.models import (
    Family,
    Memory,
    Person,
    SentimentBelief,
)
from akasha.schemas import (
    BeliefCandidateCreateRequest,
    BeliefCandidateDecisionRequest,
    ContextEnvelope,
    PromptPacketRequest,
)
from akasha.service import (
    approve_belief_candidate,
    create_belief_candidate,
    get_prompt_packet,
)
from akasha.settings import Settings

# ── skipif marker for DB-backed tests only ──
_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)

# ── helpers ─────────────────────────────────────────────────────────────────


def _make_context(
    surface_context=SurfaceContext.PRIVATE_CLI,
    actor_person_id=None,
    family_id=None,
    platform="cli",
    context_id=None,
    repo_path=None,
    purpose=Purpose.CHAT,
):
    return ContextEnvelope(
        caller_agent=CallerAgent.CODEX,
        persona=Persona.CODEX_WORKER,
        platform=platform,
        platform_user_id=None,
        actor_person_id=actor_person_id,
        family_id=family_id,
        surface_context=surface_context,
        context_id=context_id,
        purpose=purpose,
        repo_path=repo_path,
    )


def _make_settings(**overrides):
    base = {"database_url": os.environ["AKASHA_TEST_DATABASE_URL"]}
    base.update(overrides)
    return Settings(**base)


def _seed_family(session) -> Family:
    family = Family(display_name="Belief Prompt Packet Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id) -> Person:
    person = Person(display_name="Belief Prompt Packet Test Person", family_id=family_id)
    session.add(person)
    session.flush()
    return person


def _seed_memory(
    session,
    owner_person_id=None,
    family_id=None,
    visibility=Visibility.PRIVATE_TO_PERSON,
    status=MemoryStatus.ACTIVE,
    platform="cli",
    context_id=None,
    project_ref=None,
    content=None,
):
    memory = Memory(
        owner_person_id=owner_person_id,
        family_id=family_id,
        platform=platform,
        memory_type=MemoryType.SEMANTIC_FACT,
        status=status,
        visibility=visibility,
        source=SourceKind.ASSERTED,
        context_id=context_id,
        project_ref=project_ref,
        content=content or "test memory for belief prompt packet DB tests",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
    )
    session.add(memory)
    session.flush()
    return memory


def _approve_private_belief(session, owner, family_id, object="genmaicha", aspect="taste"):
    """Seed helper: create a candidate and approve it, returning the SentimentBelief."""
    memory = _seed_memory(
        session,
        owner_person_id=owner.id,
        family_id=family_id,
        visibility=Visibility.PRIVATE_TO_PERSON,
    )
    ctx = _make_context(
        surface_context=SurfaceContext.PRIVATE_CLI,
        actor_person_id=owner.id,
        family_id=family_id,
    )
    payload = BeliefCandidateCreateRequest(
        context=ctx,
        subject_person_id=owner.id,
        object=object,
        aspect=aspect,
        source_memory_id=memory.id,
        polarity=Polarity.POSITIVE,
        weight=1.0,
        summary="likes it",
        reason="",
    )
    candidate = create_belief_candidate(session, payload)
    session.flush()
    decision = BeliefCandidateDecisionRequest(context=ctx, reason="good")
    belief = approve_belief_candidate(session, candidate.id, decision)
    session.flush()
    return belief, memory


def _approve_family_belief(session, owner, family_id, object="genmaicha", aspect="taste"):
    """Seed helper: create a family-visible belief via a family-visible memory."""
    memory = _seed_memory(
        session,
        owner_person_id=owner.id,
        family_id=family_id,
        visibility=Visibility.VISIBLE_TO_FAMILY,
    )
    ctx = _make_context(
        surface_context=SurfaceContext.FAMILY_CHANNEL,
        actor_person_id=owner.id,
        family_id=family_id,
    )
    payload = BeliefCandidateCreateRequest(
        context=ctx,
        subject_person_id=owner.id,
        object=object,
        aspect=aspect,
        source_memory_id=memory.id,
        polarity=Polarity.POSITIVE,
        weight=1.0,
        summary="family likes it",
        reason="",
    )
    candidate = create_belief_candidate(session, payload)
    session.flush()
    decision = BeliefCandidateDecisionRequest(context=ctx, reason="good")
    belief = approve_belief_candidate(session, candidate.id, decision)
    session.flush()
    return belief, memory


def _build_packet(session, context, settings, **kwargs):
    """Build a PromptPacketRequest and call get_prompt_packet."""
    request = PromptPacketRequest(
        context=context,
        query="test",
        memory_limit=10,
        block_limit=0,
        token_budget=3000,
        **kwargs,
    )
    return get_prompt_packet(session, request, settings=settings)


# ── DB harness ──────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _truncate_belief_tables():
    url = os.environ.get("AKASHA_TEST_DATABASE_URL")
    if not url:
        yield
        return
    eng = create_engine(url)
    with eng.begin() as conn:
        conn.execute(text(
            "TRUNCATE sentiment_belief_candidate, sentiment_belief_evidence,"
            " sentiment_belief RESTART IDENTITY CASCADE"
        ))
    eng.dispose()
    yield


# ── TESTS ───────────────────────────────────────────────────────────────────


@_DB_SKIP
def test_flag_off_packet_has_no_beliefs():
    """With beliefs_surfacing_enabled=False, get_prompt_packet beliefs=[] even
    when an eligible belief row exists."""
    settings = _make_settings(beliefs_surfacing_enabled=False)
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        belief, _ = _approve_private_belief(session, owner, family.id)

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        blocks, memories, packet_beliefs = _build_packet(session, ctx, settings)
        assert packet_beliefs == []

        # Belief still exists in the table (non-vacuous).
        row_count = session.scalar(select(SentimentBelief.id).where(
            SentimentBelief.id == belief.id
        ))
        assert row_count is not None
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_owner_private_packet_includes_belief():
    """Flag ON; owner PRIVATE_CLI context with an eligible PRIVATE belief →
    get_prompt_packet beliefs contains it."""
    settings = _make_settings(beliefs_surfacing_enabled=True)
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        belief, _ = _approve_private_belief(session, owner, family.id)

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        blocks, memories, packet_beliefs = _build_packet(session, ctx, settings)
        assert len(packet_beliefs) == 1
        assert packet_beliefs[0].id == belief.id
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_family_packet_excludes_private_belief_even_with_related_memory():
    """Flag ON; owner has a PRIVATE belief about object X; in a FAMILY context
    where a related FAMILY memory about X IS returned in packet.memories,
    packet.beliefs == [] — the private belief is existence-suppressed and the
    related memory does NOT drag it in."""
    settings = _make_settings(beliefs_surfacing_enabled=True)
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)

        # Create a PRIVATE belief about genmaicha.
        belief, private_mem = _approve_private_belief(session, owner, family.id,
                                                       object="genmaicha")

        # Create a FAMILY-visible memory also about genmaicha.
        family_mem = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.VISIBLE_TO_FAMILY,
            content="test genmaicha is a great tea for the whole family",
        )
        session.flush()

        # Family context — the family memory should appear, the private belief should not.
        other = _seed_person(session, family.id)
        ctx_family = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=other.id,
            family_id=family.id,
        )
        blocks, memories, packet_beliefs = _build_packet(session, ctx_family, settings)
        assert packet_beliefs == []

        # NON-VACUOUS: the family memory IS in packet memories.
        assert any(m.id == family_mem.id for m in memories), (
            "family memory must appear in packet memories"
        )
        # The private belief row still exists in the DB.
        row_count = session.scalar(select(SentimentBelief.id).where(
            SentimentBelief.id == belief.id
        ))
        assert row_count is not None
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_belief_presence_does_not_change_memory_selection():
    """Belief presence never reorders/displaces memories in the packet.
    Build the packet once with NO eligible belief and once WITH an eligible
    belief present (flag ON both times for parity) → packet.memories ids and
    order are IDENTICAL."""
    settings = _make_settings(beliefs_surfacing_enabled=True)
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)

        # Seed two memories.
        mem1 = _seed_memory(
            session, owner_person_id=owner.id, family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON, content="test first memory about x",
        )
        _seed_memory(
            session, owner_person_id=owner.id, family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON, content="test second memory about y",
        )
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )

        # Packet WITHOUT any belief (flag ON but no belief created yet).
        blocks1, mems1, beliefs1 = _build_packet(session, ctx, settings)
        before_ids = [m.id for m in mems1]
        assert beliefs1 == []  # no belief created yet
        # Non-vacuous: memory selection actually returned memories, so the
        # identical-comparison below is meaningful (not [] == []).
        assert len(before_ids) > 0, "memory selection must be non-empty for this test"

        # Create and approve a belief.
        payload = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=owner.id,
            object="genmaicha",
            aspect="taste",
            source_memory_id=mem1.id,
            polarity=Polarity.POSITIVE,
            weight=1.0,
            summary="likes it",
            reason="",
        )
        candidate = create_belief_candidate(session, payload)
        session.flush()
        decision = BeliefCandidateDecisionRequest(context=ctx, reason="good")
        approve_belief_candidate(session, candidate.id, decision)
        session.flush()

        # Packet WITH belief now present.
        blocks2, mems2, beliefs2 = _build_packet(session, ctx, settings)
        after_ids = [m.id for m in mems2]

        assert len(beliefs2) == 1
        assert before_ids == after_ids, (
            "memory selection/order must be identical regardless of belief presence"
        )
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_family_visible_belief_appears_for_family():
    """Flag ON; a family-visible belief (approved from a family memory) →
    appears in packet.beliefs in the family context; absent in an unrelated
    channel/family context."""
    settings = _make_settings(beliefs_surfacing_enabled=True)
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family_a = _seed_family(session)
        owner_a = _seed_person(session, family_a.id)
        belief, _ = _approve_family_belief(session, owner_a, family_a.id)

        # Same-family context → belief appears in packet.
        ctx_a = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=owner_a.id,
            family_id=family_a.id,
        )
        blocks_a, mems_a, beliefs_a = _build_packet(session, ctx_a, settings)
        assert len(beliefs_a) == 1
        assert beliefs_a[0].id == belief.id

        # Different family context → belief absent.
        family_b = _seed_family(session)
        owner_b = _seed_person(session, family_b.id)
        ctx_b = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=owner_b.id,
            family_id=family_b.id,
        )
        blocks_b, mems_b, beliefs_b = _build_packet(session, ctx_b, settings)
        assert beliefs_b == []
    factory.kw["bind"].dispose()
