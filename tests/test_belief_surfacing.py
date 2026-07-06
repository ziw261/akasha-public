"""Tests for belief SURFACING READ — gated, DISABLED-BY-DEFAULT, privacy-critical.

Phase 4 (A)-3 SLICE v1c: list_beliefs returns beliefs ONLY when the flag is on,
ONLY within eligibility scope, with defense-in-depth per-row re-check.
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
    SearchRequest,
)
from akasha.service import (
    approve_belief_candidate,
    create_belief_candidate,
    list_beliefs,
    search_memories,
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
    family = Family(display_name="Belief Surfacing Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id) -> Person:
    person = Person(display_name="Belief Surfacing Test Person", family_id=family_id)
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
        content="test memory for belief surfacing DB tests",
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


# ── SURFACING TESTS (real DB, non-vacuous) ─────────────────────────────────


@_DB_SKIP
def test_owner_sees_own_private_belief():
    """Owner approves a private belief; list_beliefs in PRIVATE_CLI returns it."""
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
        results = list_beliefs(session, ctx, settings=settings)
        assert len(results) == 1
        assert results[0].id == belief.id
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_private_belief_absent_in_family_context():
    """The SAME private belief is absent when queried from FAMILY_CHANNEL context."""
    settings = _make_settings(beliefs_surfacing_enabled=True)
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        belief, _ = _approve_private_belief(session, owner, family.id)

        # Non-owner in family context — belief should NOT surface.
        other = _seed_person(session, family.id)
        ctx_family = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=other.id,
            family_id=family.id,
        )
        results = list_beliefs(session, ctx_family, settings=settings)
        assert results == []

        # Verify the belief row still exists in the table (non-vacuous).
        row_count = session.scalar(select(SentimentBelief.id).where(
            SentimentBelief.id == belief.id
        ))
        assert row_count is not None
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_flag_off_returns_empty():
    """With beliefs_surfacing_enabled=False, list_beliefs returns [] even for owner."""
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
        results = list_beliefs(session, ctx, settings=settings)
        assert results == []

        # Belief still exists in the table.
        row_count = session.scalar(select(SentimentBelief.id).where(
            SentimentBelief.id == belief.id
        ))
        assert row_count is not None
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_family_belief_surfaces_under_same_gate_as_memory():
    """Family-visible belief surfaces in matching family context; absent in unrelated."""
    settings = _make_settings(beliefs_surfacing_enabled=True)
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family_a = _seed_family(session)
        owner_a = _seed_person(session, family_a.id)
        belief, _ = _approve_family_belief(session, owner_a, family_a.id)

        # Same-family context → belief surfaces.
        ctx_a = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=owner_a.id,
            family_id=family_a.id,
        )
        results_a = list_beliefs(session, ctx_a, settings=settings)
        assert len(results_a) == 1
        assert results_a[0].id == belief.id

        # Different family context → belief absent.
        family_b = _seed_family(session)
        owner_b = _seed_person(session, family_b.id)
        ctx_b = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=owner_b.id,
            family_id=family_b.id,
        )
        results_b = list_beliefs(session, ctx_b, settings=settings)
        assert results_b == []
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_no_cross_scope_fallback():
    """Private belief about object X is NOT returned in family context for object=X."""
    settings = _make_settings(beliefs_surfacing_enabled=True)
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        belief, _ = _approve_private_belief(session, owner, family.id, object="genmaicha")

        # Family context querying by same object → still empty.
        other = _seed_person(session, family.id)
        ctx_family = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=other.id,
            family_id=family.id,
        )
        results = list_beliefs(
            session, ctx_family, settings=settings,
            object="genmaicha",
        )
        assert results == []

        # Owner private context with object filter → returns belief.
        ctx_owner = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        results_owner = list_beliefs(
            session, ctx_owner, settings=settings,
            object="genmaicha",
        )
        assert len(results_owner) == 1
        assert results_owner[0].id == belief.id
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_list_beliefs_does_not_change_memory_recall():
    """Creating a belief does NOT alter memory search results/order."""
    settings = _make_settings(beliefs_surfacing_enabled=True)
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)

        # Write a memory.
        mem = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )

        # Search before belief creation.
        search_before = search_memories(
            session,
            SearchRequest(context=ctx, query="test", limit=10),
        )
        before_ids = [m.id for m in search_before]

        # Create and approve a belief from the same memory.
        payload = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=owner.id,
            object="genmaicha",
            aspect="taste",
            source_memory_id=mem.id,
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

        # Search after belief creation — same results and order.
        search_after = search_memories(
            session,
            SearchRequest(context=ctx, query="test", limit=10),
        )
        after_ids = [m.id for m in search_after]
        assert before_ids == after_ids
    factory.kw["bind"].dispose()
