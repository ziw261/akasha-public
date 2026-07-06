"""Tests for interpersonal beliefs with sensitivity tiering — PRIVACY-CRITICAL.

Phase 4 (A) interpersonal: object_type in {PERSON, PERSON_PROXY} → HIGH sensitivity.
- Created ONLY from a PRIVATE_TO_PERSON source (naturally private-to-holder).
- ALWAYS requires manual approval (never auto, regardless of policy).
- UNCERTAIN is always skipped/rejected (never stored as thing).
- THING beliefs are unchanged (auto-approve under auto policy still works).

Codex floor: 10 items. Each test is real-DB with @_DB_SKIP harness.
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
    BeliefCandidateCreateRequest,
    BeliefCandidateDecisionRequest,
    ContextEnvelope,
)
from akasha.service import (
    PolicyError,
    approve_belief_candidate,
    assert_belief,
    create_belief_candidate,
    extract_beliefs_from_memory,
    list_beliefs,
)
from akasha.settings import Settings

# ── skipif marker ──
_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)


# ── helpers ──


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


def _seed_family(session) -> Family:
    family = Family(display_name="Interpersonal Belief Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id) -> Person:
    person = Person(display_name="Interpersonal Belief Test Person", family_id=family_id)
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
    content="test memory for interpersonal belief tests",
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
        content=content,
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
    )
    session.add(memory)
    session.flush()
    return memory


def _count_candidates(session) -> int:
    return len(list(session.scalars(select(SentimentBeliefCandidate.id))))


def _count_beliefs(session) -> int:
    return len(list(session.scalars(select(SentimentBelief.id))))


def _count_evidence(session) -> int:
    return len(list(session.scalars(select(SentimentBeliefEvidence.id))))


def _make_settings(policy: str = "auto"):
    return Settings(
        database_url=os.environ["AKASHA_TEST_DATABASE_URL"],
        belief_approval_policy=policy,
        beliefs_surfacing_enabled=True,
    )


# ── DB harness ──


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
            " sentiment_belief, memory_audit_log RESTART IDENTITY CASCADE"
        ))
    eng.dispose()
    yield


# ── mock extractor (mirrors test_belief_extract.py pattern) ──


def _mock_extractor(content: str) -> list[dict]:
    """Deterministic mock: parse content lines into extracted sentiments.

    Format per line: object|object_type|aspect|polarity
    """
    results = []
    for line in content.strip().splitlines():
        parts = line.split("|")
        if len(parts) >= 4:
            results.append({
                "object": parts[0],
                "object_type": parts[1],
                "aspect": parts[2] if parts[2] != "None" else None,
                "polarity": parts[3],
            })
    return results


def mock_extractor_fn(content: str):
    """Deterministic mock callable matching SentimentExtractor protocol."""
    from akasha.belief_extract import ExtractedSentiment
    parsed = _mock_extractor(content)
    return [ExtractedSentiment(**item) for item in parsed]


# ── TEST 1: extractor skips interpersonal from a NON-private memory ──


@_DB_SKIP
def test_extractor_skips_interpersonal_non_private():
    """Extractor: interpersonal (PERSON) object from a FAMILY memory → SKIPPED."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.VISIBLE_TO_FAMILY,
            content="Bob|person|trustworthiness|positive",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )

        # No candidate created — interpersonal from non-private is skipped.
        assert len(results) == 0
        assert _count_candidates(session) == 0
    factory.kw["bind"].dispose()


# ── TEST 2: assert rejects interpersonal citing a NON-private memory ──


@_DB_SKIP
def test_assert_rejects_interpersonal_non_private():
    """Assert: create_belief_candidate with object_type=person citing a NON-private
    memory → PolicyError."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.VISIBLE_TO_FAMILY,
        )
        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=owner.id,
            object="Bob",
            aspect="trustworthiness",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="trusts Bob",
            reason="observed trustworthy behavior",
            object_type="person",
        )

        with pytest.raises(PolicyError, match="interpersonal beliefs require a private source"):
            create_belief_candidate(session, payload)

        # No candidate created.
        assert _count_candidates(session) == 0
    factory.kw["bind"].dispose()


# ── TEST 3: interpersonal from PRIVATE memory under auto → pending (NOT auto-approved) ──


@_DB_SKIP
def test_interpersonal_from_private_stays_pending_under_auto():
    """Interpersonal candidate from a PRIVATE memory under policy=auto → pending,
    NOT auto-approved, no belief created."""
    settings = _make_settings(policy="auto")
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=owner.id,
            object="Bob",
            aspect="trustworthiness",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="trusts Bob",
            reason="observed trustworthy behavior",
            object_type="person",
        )

        candidate = assert_belief(session, payload, settings=settings)

        # Candidate exists but is PENDING (not auto-approved).
        assert candidate.status == "pending"
        assert _count_candidates(session) == 1
        # No belief created.
        assert _count_beliefs(session) == 0
    factory.kw["bind"].dispose()


# ── TEST 4: extractor system path: interpersonal from PRIVATE under auto → pending ──


@_DB_SKIP
def test_extractor_interpersonal_private_stays_pending():
    """Extractor system path: interpersonal from a PRIVATE memory under auto →
    pending, NOT auto-approved."""
    settings = _make_settings(policy="auto")
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
            content="Bob|person|trustworthiness|positive",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )

        # Candidate created but PENDING.
        assert len(results) == 1
        assert results[0].status == "pending"
        assert results[0].object_type == "person"
        assert _count_candidates(session) == 1
        # No belief created.
        assert _count_beliefs(session) == 0
    factory.kw["bind"].dispose()


# ── TEST 5: MANUAL approve → belief exists, object_type=="person", visible to holder ──


@_DB_SKIP
def test_interpersonal_manual_approve_creates_belief_visible_to_holder():
    """After MANUAL approve of interpersonal candidate (owner, private context) →
    belief exists at private scope, object_type=='person', visible via list_beliefs."""
    settings = _make_settings(policy="auto")
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=owner.id,
            object="Bob",
            aspect="trustworthiness",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="trusts Bob",
            reason="observed trustworthy behavior",
            object_type="person",
        )

        candidate = assert_belief(session, payload, settings=settings)
        assert candidate.status == "pending"

        # MANUAL approve.
        belief = approve_belief_candidate(
            session, candidate.id,
            BeliefCandidateDecisionRequest(context=ctx, reason="manual approve"),
        )

        # Belief exists with object_type.
        assert belief is not None
        assert belief.object_type == "person"
        assert belief.object == "Bob"
        assert belief.visibility == Visibility.PRIVATE_TO_PERSON
        assert _count_beliefs(session) == 1

        # Visible to the holder via list_beliefs in private context.
        beliefs = list_beliefs(
            session, ctx,
            settings=settings,
            object="Bob",
        )
        assert len(beliefs) == 1
        assert beliefs[0].object_type == "person"
    factory.kw["bind"].dispose()


# ── TEST 6: interpersonal belief INVISIBLE in family/channel context ──


@_DB_SKIP
def test_interpersonal_belief_invisible_in_family_context():
    """Interpersonal belief is INVISIBLE via list_beliefs in a family context
    (different actor)."""
    settings = _make_settings(policy="auto")
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        # Another family member who cannot see private beliefs.
        other = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        ctx_owner = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx_owner,
            subject_person_id=owner.id,
            object="Bob",
            aspect="trustworthiness",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="trusts Bob",
            reason="observed trustworthy behavior",
            object_type="person",
        )

        candidate = assert_belief(session, payload, settings=settings)
        approve_belief_candidate(
            session, candidate.id,
            BeliefCandidateDecisionRequest(context=ctx_owner, reason="manual approve"),
        )

        # Family context — different actor.
        ctx_family = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=other.id,
            family_id=family.id,
        )
        beliefs = list_beliefs(
            session, ctx_family,
            settings=settings,
            object="Bob",
        )
        assert len(beliefs) == 0
    factory.kw["bind"].dispose()


# ── TEST 7: invisible to "object-person" actor context ──


@_DB_SKIP
def test_interpersonal_belief_invisible_to_object_person():
    """Invisible to an 'object-person' actor context — a different person (the 'Bob')
    querying list_beliefs(object='Bob') in their own context returns [] (wrong scope)."""
    settings = _make_settings(policy="auto")
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        # Bob — a different person, not the owner.
        bob = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        ctx_owner = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx_owner,
            subject_person_id=owner.id,
            object="Bob",
            aspect="trustworthiness",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="trusts Bob",
            reason="observed trustworthy behavior",
            object_type="person",
        )

        candidate = assert_belief(session, payload, settings=settings)
        approve_belief_candidate(
            session, candidate.id,
            BeliefCandidateDecisionRequest(context=ctx_owner, reason="manual approve"),
        )

        # Bob's private context — not the owner, should see nothing.
        ctx_bob = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=bob.id,
            family_id=family.id,
        )
        beliefs = list_beliefs(
            session, ctx_bob,
            settings=settings,
            object="Bob",
        )
        assert len(beliefs) == 0
    factory.kw["bind"].dispose()


# ── TEST 8: approval re-validates under lock — forgotten source → PolicyError ──


@_DB_SKIP
def test_interpersonal_approve_revalidates_forgotten_source():
    """If the private source memory is forgotten before manual approve → approve
    raises (existing row-locked re-validation; no interpersonal belief created)."""
    settings = _make_settings(policy="auto")
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=owner.id,
            object="Bob",
            aspect="trustworthiness",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="trusts Bob",
            reason="observed trustworthy behavior",
            object_type="person",
        )

        candidate = assert_belief(session, payload, settings=settings)
        assert candidate.status == "pending"

        # Forget the source memory (simulate by setting status to DELETED).
        memory.status = MemoryStatus.DELETED
        session.flush()

        # Manual approve should fail.
        with pytest.raises(PolicyError, match="source memory no longer eligible"):
            approve_belief_candidate(
                session, candidate.id,
                BeliefCandidateDecisionRequest(context=ctx, reason="manual approve"),
            )

        # No belief created.
        assert _count_beliefs(session) == 0
        # Candidate remains pending.
        reloaded = session.get(SentimentBeliefCandidate, candidate.id)
        assert reloaded.status == "pending"
    factory.kw["bind"].dispose()


# ── TEST 9: PERSON_PROXY behaves identically to PERSON ──


@_DB_SKIP
def test_person_proxy_skipped_from_non_private():
    """PERSON_PROXY from a NON-private memory → SKIPPED by extractor."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.VISIBLE_TO_FAMILY,
            content="AcmeCorp|person_proxy|reliability|positive",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )

        # Skipped — no candidate from non-private.
        assert len(results) == 0
        assert _count_candidates(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_person_proxy_from_private_stays_pending():
    """PERSON_PROXY from a PRIVATE memory under auto → pending (manual only)."""
    settings = _make_settings(policy="auto")
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
            content="AcmeCorp|person_proxy|reliability|positive",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )

        # Candidate created but PENDING.
        assert len(results) == 1
        assert results[0].status == "pending"
        assert results[0].object_type == "person_proxy"
        assert _count_candidates(session) == 1
        assert _count_beliefs(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_person_proxy_assert_from_non_private_rejected():
    """Assert: person_proxy object_type citing NON-private memory → PolicyError."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.VISIBLE_TO_FAMILY,
        )
        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=owner.id,
            object="AcmeCorp",
            aspect="reliability",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="reliable vendor",
            reason="observed reliability",
            object_type="person_proxy",
        )

        with pytest.raises(PolicyError, match="interpersonal beliefs require a private source"):
            create_belief_candidate(session, payload)

        assert _count_candidates(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_person_proxy_manual_approve_creates_belief():
    """PERSON_PROXY manually approved → belief exists with object_type=='person_proxy'."""
    settings = _make_settings(policy="auto")
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=owner.id,
            object="AcmeCorp",
            aspect="reliability",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="reliable vendor",
            reason="observed reliability",
            object_type="person_proxy",
        )

        candidate = assert_belief(session, payload, settings=settings)
        assert candidate.status == "pending"

        belief = approve_belief_candidate(
            session, candidate.id,
            BeliefCandidateDecisionRequest(context=ctx, reason="manual approve"),
        )

        assert belief.object_type == "person_proxy"
        assert _count_beliefs(session) == 1
    factory.kw["bind"].dispose()


# ── TEST 10: UNCERTAIN object_type → skipped/rejected ──


@_DB_SKIP
def test_uncertain_skipped_by_extractor():
    """UNCERTAIN object_type → skipped by the extractor (never stored)."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
            content="something|uncertain|None|positive",
        )
        session.flush()

        results = extract_beliefs_from_memory(
            session, memory,
            settings=settings,
            extractor=mock_extractor_fn,
        )

        # UNCERTAIN skipped — no candidate.
        assert len(results) == 0
        assert _count_candidates(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_uncertain_rejected_by_assert():
    """UNCERTAIN object_type → rejected by assert (PolicyError)."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=owner.id,
            object="something",
            aspect=None,
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="",
            reason="",
            object_type="uncertain",
        )

        with pytest.raises(PolicyError, match="object_type not allowed for a belief"):
            create_belief_candidate(session, payload)

        assert _count_candidates(session) == 0
    factory.kw["bind"].dispose()


# ── PLUS: THING beliefs unchanged (auto-approve under auto policy still works) ──


@_DB_SKIP
def test_thing_belief_still_auto_approved_under_auto():
    """THING beliefs are unchanged — auto-approve under auto policy still works."""
    settings = _make_settings(policy="auto")
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=owner.id,
            object="genmaicha",
            aspect="taste",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="likes it",
            reason="",
            object_type="thing",
        )

        candidate = assert_belief(session, payload, settings=settings)

        # Candidate approved, belief exists.
        assert candidate.status == "approved"
        assert _count_beliefs(session) >= 1
        belief = session.get(SentimentBelief, candidate.approved_belief_id)
        assert belief is not None
        assert belief.object_type == "thing"
    factory.kw["bind"].dispose()


# ── migration ordering test (0009 exists) ──


def test_interpersonal_migration_ordering():
    """Migration 0009 exists and ordering is contiguous."""
    from akasha.migrator import migration_paths

    names = sorted(path.name for path in migration_paths())
    assert "0009_belief_object_type.sql" in names
    numbers = [int(name.split("_", 1)[0]) for name in names]
    assert numbers == list(range(1, len(numbers) + 1))
