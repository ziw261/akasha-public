"""Tests for belief-evidence invalidation on source memory forget/scope-change.

Phase 4 (A)-3 SLICE v1b — PRIVACY-CRITICAL, additive.
Invalidation is SYNCHRONOUS inside forget_memory (correctness invariant).
Cross-surface non-leak: beliefs/candidates do NOT surface into recall.
"""
import os

import pytest
from sqlalchemy import create_engine, select, text

from akasha.db import make_session_factory, session_scope
from akasha.enums import (
    BeliefState,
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
    SentimentBeliefCandidate,
    SentimentBeliefEvidence,
)
from akasha.schemas import (
    BeliefCandidateDecisionRequest,
    ContextEnvelope,
)
from akasha.service import (
    PolicyError,
    approve_belief_candidate,
    forget_memory,
    invalidate_belief_evidence_for_memory,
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


def _make_memory(
    visibility=Visibility.PRIVATE_TO_PERSON,
    owner_person_id=None,
    family_id=None,
    platform="cli",
    context_id=None,
    project_ref=None,
    status="active",
):
    return Memory(
        owner_person_id=owner_person_id,
        family_id=family_id,
        platform=platform,
        memory_type="semantic_fact",
        status=status,
        visibility=visibility,
        source=SourceKind.ASSERTED,
        context_id=context_id,
        project_ref=project_ref,
        content="test memory for belief invalidation",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
    )


# ── DB harness ──────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _truncate_all():
    url = os.environ.get("AKASHA_TEST_DATABASE_URL")
    if not url:
        yield
        return
    eng = create_engine(url)
    with eng.begin() as conn:
        conn.execute(text(
            "TRUNCATE sentiment_belief_candidate, sentiment_belief_evidence,"
            " sentiment_belief, memories, persons, families RESTART IDENTITY CASCADE"
        ))
    eng.dispose()
    yield


def _make_settings():
    return Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])


def _seed_family(session) -> Family:
    family = Family(display_name="Belief Invalidation Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id) -> Person:
    person = Person(display_name="Belief Invalidation Test Person", family_id=family_id)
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
        content="test memory for belief invalidation DB tests",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
    )
    session.add(memory)
    session.flush()
    return memory


def _seed_candidate(
    session, source_memory_id, subject_person_id,
    polarity=Polarity.POSITIVE,
    visibility=Visibility.PRIVATE_TO_PERSON,
    owner_person_id=None,
    family_id=None,
):
    cand = SentimentBeliefCandidate(
        subject_person_id=subject_person_id,
        object="genmaicha",
        aspect="taste",
        source_memory_id=source_memory_id,
        polarity=polarity,
        weight=1.0,
        visibility=visibility,
        owner_person_id=owner_person_id or subject_person_id,
        family_id=family_id,
        platform="cli",
        summary="likes it",
        reason="",
        status="pending",
    )
    session.add(cand)
    session.flush()
    return cand


def _create_belief_via_approve(session, family, person, memory) -> SentimentBelief:
    """Convenience: create candidate + approve → belief with evidence."""
    cand = _seed_candidate(session, memory.id, person.id)
    context = _make_context(
        surface_context=SurfaceContext.PRIVATE_CLI,
        actor_person_id=person.id,
        family_id=family.id,
    )
    payload = BeliefCandidateDecisionRequest(
        context=context,
        reason="approved",
    )
    belief = approve_belief_candidate(session, cand.id, payload)
    session.flush()
    return belief


def _count_evidence(session) -> int:
    return len(list(session.scalars(select(SentimentBeliefEvidence.id))))


def _count_beliefs(session) -> int:
    return len(list(session.scalars(select(SentimentBelief.id))))


def _count_memories(session) -> int:
    return len(list(session.scalars(select(Memory.id))))


# ── tests ───────────────────────────────────────────────────────────────────


@_DB_SKIP
def test_forget_removes_evidence_and_recomputes():
    """Forget a memory → its belief evidence is removed, belief recomputed to BELOW_THRESHOLD."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        person = _seed_person(session, family.id)
        memory = _seed_memory(session, owner_person_id=person.id)

        # Create a belief from this memory.
        belief = _create_belief_via_approve(session, family, person, memory)
        assert _count_evidence(session) == 1
        assert belief.weight > 0
        assert belief.state == BeliefState.ACTIVE

        # Forget the memory via the service (the real path).
        context = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
            family_id=family.id,
        )
        forget_memory(session, context, memory.id, reason="test forget")

        # Verify: evidence gone, belief recomputed.
        assert _count_evidence(session) == 0
        # Reload belief after session commit/flush.
        session.flush()
        session.expire(belief)
        session.refresh(belief)
        assert belief.weight == 0.0
        assert belief.state == BeliefState.BELOW_THRESHOLD
        # Confidence should be uniform prior.
        assert abs(belief.conf_pos - 1/3) < 0.001
        assert abs(belief.conf_neg - 1/3) < 0.001
        assert abs(belief.conf_neu - 1/3) < 0.001
        # Belief still exists.
        assert _count_beliefs(session) == 1


@_DB_SKIP
def test_forget_partial_evidence():
    """A belief with TWO evidence rows from TWO memories: forget ONE → only that evidence removed,
    belief recomputed from remaining evidence."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        person = _seed_person(session, family.id)

        # Seed two memories, same scope.
        mem1 = _seed_memory(session, owner_person_id=person.id)
        mem2 = _seed_memory(session, owner_person_id=person.id)

        # Create candidate for mem1, approve → belief.
        cand1 = _seed_candidate(session, mem1.id, person.id)
        context = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
            family_id=family.id,
        )
        payload = BeliefCandidateDecisionRequest(context=context, reason="approved")
        belief = approve_belief_candidate(session, cand1.id, payload)

        # Create candidate for mem2, approve → same belief (same scope).
        cand2 = _seed_candidate(session, mem2.id, person.id)
        belief = approve_belief_candidate(session, cand2.id, payload)

        assert _count_evidence(session) == 2
        assert belief.weight > 0

        # Forget ONE memory.
        forget_memory(session, context, mem1.id, reason="test partial forget")

        session.flush()
        session.expire(belief)
        session.refresh(belief)

        # One evidence row remains.
        assert _count_evidence(session) == 1
        # Weight reflects one evidence row (not zero).
        assert belief.weight > 0
        # Belief still exists.
        assert _count_beliefs(session) == 1


@_DB_SKIP
def test_invalidate_scope_mismatch_removes_evidence():
    """White-box: evidence whose source memory scope differs from belief scope is removed."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        person = _seed_person(session, family.id)

        # Create a memory + belief via the normal path (scopes match).
        memory = _seed_memory(session, owner_person_id=person.id)
        belief = _create_belief_via_approve(session, family, person, memory)

        assert _count_evidence(session) == 1

        # Mutate the memory's visibility in DB to simulate a scope change.
        memory.visibility = Visibility.VISIBLE_TO_FAMILY
        memory.family_id = family.id
        memory.owner_person_id = None
        session.flush()

        # Now call invalidate_belief_evidence_for_memory directly.
        affected = invalidate_belief_evidence_for_memory(session, memory)
        session.flush()
        session.expire(belief)
        session.refresh(belief)

        # The evidence was removed (scope mismatch).
        assert _count_evidence(session) == 0
        assert len(affected) == 1  # belief was affected
        # Belief recomputed to BELOW_THRESHOLD.
        assert belief.weight == 0.0
        assert belief.state == BeliefState.BELOW_THRESHOLD
        # Belief still exists.
        assert _count_beliefs(session) == 1


@_DB_SKIP
def test_forget_no_belief_evidence_noop():
    """Forget a memory with no belief evidence → no error, beliefs untouched."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        person = _seed_person(session, family.id)
        memory = _seed_memory(session, owner_person_id=person.id)

        # No belief evidence for this memory.
        assert _count_evidence(session) == 0
        initial_belief_count = _count_beliefs(session)

        context = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
            family_id=family.id,
        )
        forget_memory(session, context, memory.id, reason="test noop")

        # No errors, no changes to beliefs.
        assert _count_evidence(session) == 0
        assert _count_beliefs(session) == initial_belief_count


@_DB_SKIP
def test_invalidate_standalone_noop_on_no_evidence():
    """Calling invalidate_belief_evidence_for_memory on a memory with no evidence is a no-op."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        person = _seed_person(session, family.id)
        memory = _seed_memory(session, owner_person_id=person.id)

        # No belief evidence.
        assert _count_evidence(session) == 0

        # Call invalidate_belief_evidence_for_memory directly (standalone).
        affected = invalidate_belief_evidence_for_memory(session, memory)
        session.flush()

        assert affected == []
        assert _count_evidence(session) == 0


# ── Cross-surface non-leak tests ────────────────────────────────────────────

# These verify that beliefs/candidates do NOT surface into recall (v1 invariant).
# After creating a family-scoped belief, search/surface/packet return only Memory objects.


def _search_memories(session, settings, context, query="test"):
    """Minimal search wrapper — reuses the service's search path."""
    from akasha.schemas import SearchRequest
    from akasha.service import search_memories
    payload = SearchRequest(
        context=context,
        query=query,
        limit=50,
    )
    return search_memories(session, payload)


def _surface_salient(session, settings, context, limit=50):
    from akasha.schemas import SalienceSurfaceRequest
    from akasha.service import surface_salient_memories
    payload = SalienceSurfaceRequest(
        context=context,
        limit=limit,
    )
    return surface_salient_memories(session, payload)


def _build_prompt_packet(session, settings, context):
    from akasha.schemas import PromptPacketRequest
    from akasha.service import get_prompt_packet
    payload = PromptPacketRequest(
        context=context,
        memory_limit=20,
        token_budget=12000,
    )
    return get_prompt_packet(session, payload, settings=settings)


@_DB_SKIP
def test_non_leak_search_family_context():
    """Family-scoped belief does NOT appear in search results in family context."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        person = _seed_person(session, family.id)

        # Create a family-scoped memory whose content matches the search query.
        memory = _seed_memory(
            session,
            owner_person_id=person.id,
            family_id=family.id,
            visibility=Visibility.VISIBLE_TO_FAMILY,
        )
        # Override content so lexical search for "genmaicha" returns it.
        memory.content = "genmaicha is wonderful"
        session.flush()

        # Create a family-scoped belief (candidate approved).
        cand = _seed_candidate(
            session, memory.id, person.id,
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family.id,
        )
        context = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=person.id,
            family_id=family.id,
        )
        payload = BeliefCandidateDecisionRequest(context=context, reason="approved")
        approve_belief_candidate(session, cand.id, payload)
        session.flush()

        # Search in family context — results should contain Memory, not SentimentBelief.
        results = _search_memories(session, settings, context, query="genmaicha")
        # Non-vacuous: the seeded memory IS in results, and no belief object leaks.
        assert len(results) > 0, "search should return at least the seeded memory"
        assert any(r.id == memory.id for r in results), (
            "seeded memory must appear in search results"
        )
        for r in results:
            assert isinstance(r, Memory), (
                f"Expected Memory, got {type(r).__name__}"
            )
        # The belief exists but is not in search results.
        assert _count_beliefs(session) == 1


@_DB_SKIP
def test_non_leak_surface_salient_family_context():
    """Family-scoped belief does NOT leak into salient memories."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        person = _seed_person(session, family.id)

        memory = _seed_memory(
            session,
            owner_person_id=person.id,
            family_id=family.id,
            visibility=Visibility.VISIBLE_TO_FAMILY,
        )
        cand = _seed_candidate(
            session, memory.id, person.id,
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family.id,
        )
        context = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=person.id,
            family_id=family.id,
        )
        payload = BeliefCandidateDecisionRequest(context=context, reason="approved")
        approve_belief_candidate(session, cand.id, payload)
        session.flush()

        salient = _surface_salient(session, settings, context)
        # Non-vacuous: the seeded memory IS surfaced, and no belief leaks.
        assert len(salient) > 0, "surface should return at least the seeded memory"
        assert any(r.id == memory.id for r in salient), (
            "seeded memory must appear in surface results"
        )
        for r in salient:
            assert isinstance(r, Memory), (
                f"Expected Memory, got {type(r).__name__}"
            )
        assert _count_beliefs(session) == 1


@_DB_SKIP
def test_non_leak_prompt_packet_family_context():
    """Family-scoped belief does NOT leak into compiled prompt packet."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        person = _seed_person(session, family.id)

        memory = _seed_memory(
            session,
            owner_person_id=person.id,
            family_id=family.id,
            visibility=Visibility.VISIBLE_TO_FAMILY,
        )
        cand = _seed_candidate(
            session, memory.id, person.id,
            visibility=Visibility.VISIBLE_TO_FAMILY,
            family_id=family.id,
        )
        context = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=person.id,
            family_id=family.id,
        )
        payload = BeliefCandidateDecisionRequest(context=context, reason="approved")
        approve_belief_candidate(session, cand.id, payload)
        session.flush()

        blocks, memories, _beliefs = _build_prompt_packet(session, settings, context)
        # Packet returns (blocks, memories) — check no belief data leaked.
        # Non-vacuous: the seeded memory IS in packet memories.
        assert len(memories) > 0, "prompt packet should include the seeded memory"
        assert any(m.id == memory.id for m in memories), (
            "seeded memory must appear in prompt packet memories"
        )
        for block in blocks:
            assert not isinstance(block, SentimentBelief), (
                f"Belief leaked into prompt packet: {type(block).__name__}"
            )
        for mem in memories:
            assert isinstance(mem, Memory), (
                f"Expected Memory in packet memories, got {type(mem).__name__}"
            )
        assert _count_beliefs(session) == 1


@_DB_SKIP
def test_approve_denied_after_source_forgotten():
    """Create candidate → forget source memory → approve → PolicyError + no evidence/belief."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        person = _seed_person(session, family.id)
        memory = _seed_memory(session, owner_person_id=person.id)
        cand = _seed_candidate(session, memory.id, person.id)
        assert _count_evidence(session) == 0
        assert _count_beliefs(session) == 0

        # Forget the source memory first.
        context = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
            family_id=family.id,
        )
        forget_memory(session, context, memory.id, reason="test forget before approve")

        # Now try to approve — must raise PolicyError.
        payload = BeliefCandidateDecisionRequest(context=context, reason="approved")
        with pytest.raises(PolicyError, match="source memory no longer eligible"):
            approve_belief_candidate(session, cand.id, payload)

        # No evidence or belief was created.
        assert _count_evidence(session) == 0
        assert _count_beliefs(session) == 0
