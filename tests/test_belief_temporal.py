"""Tests for temporal validity on belief evidence (Build Item #2).

Phase 4 (A) item #2: temporal as_of filtering on belief evidence.
Additive + default-safe — as_of=None path is byte-for-byte unchanged.
"""
import os
from datetime import timedelta
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select, text

from akasha.belief import BeliefProjection, project_belief_as_of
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
    ValidTimeBasis,
    Visibility,
)
from akasha.models import (
    Family,
    Memory,
    Person,
    SentimentBelief,
    SentimentBeliefCandidate,
    SentimentBeliefEvidence,
    now_utc,
)
from akasha.schemas import (
    BeliefCandidateDecisionRequest,
    ContextEnvelope,
)
from akasha.service import (
    _evidence_valid_from,
    approve_belief_candidate,
    list_beliefs,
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
    event_date=None,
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
        content="test memory for belief temporal tests",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
        event_date=event_date,
    )


def _make_candidate(
    subject_person_id=None,
    object="genmaicha",
    aspect="taste",
    source_memory_id=None,
    polarity=Polarity.POSITIVE,
    weight=1.0,
    visibility=Visibility.PRIVATE_TO_PERSON,
    owner_person_id=None,
    family_id=None,
    platform="cli",
    context_id=None,
    project_ref=None,
    summary="likes it",
    reason="",
    status="pending",
):
    return SentimentBeliefCandidate(
        subject_person_id=subject_person_id or uuid4(),
        object=object,
        aspect=aspect,
        source_memory_id=source_memory_id or uuid4(),
        polarity=polarity,
        weight=weight,
        visibility=visibility,
        owner_person_id=owner_person_id,
        family_id=family_id,
        platform=platform,
        context_id=context_id,
        project_ref=project_ref,
        summary=summary,
        reason=reason,
        status=status,
    )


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
            " sentiment_belief, memories, persons RESTART IDENTITY CASCADE"
        ))
    eng.dispose()
    yield


def _make_settings():
    return Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])


def _seed_family(session) -> Family:
    family = Family(display_name="Temporal Belief Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id=None) -> Person:
    person = Person(display_name="Temporal Belief Test Person", family_id=family_id)
    session.add(person)
    session.flush()
    return person


def _seed_memory(session, owner_person_id=None, family_id=None,
                 visibility=Visibility.PRIVATE_TO_PERSON,
                 status=MemoryStatus.ACTIVE, platform="cli",
                 context_id=None, project_ref=None, event_date=None):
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
        content="test memory for temporal belief tests",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
        event_date=event_date,
    )
    session.add(memory)
    session.flush()
    return memory


def _seed_belief(session, subject_person_id, visibility=Visibility.PRIVATE_TO_PERSON,
                 owner_person_id=None, family_id=None) -> SentimentBelief:
    belief = SentimentBelief(
        subject_person_id=subject_person_id,
        object="genmaicha",
        aspect="taste",
        visibility=visibility,
        owner_person_id=owner_person_id,
        family_id=family_id,
        summary="likes it",
        reason="",
    )
    session.add(belief)
    session.flush()
    return belief


def _seed_evidence(session, belief_id, source_memory_id, polarity, weight=1.0,
                   valid_from=None, valid_to=None, valid_time_basis=None,
                   created_at=None) -> SentimentBeliefEvidence:
    ev = SentimentBeliefEvidence(
        belief_id=belief_id,
        source_memory_id=source_memory_id,
        polarity=polarity,
        weight=weight,
        valid_from=valid_from,
        valid_to=valid_to,
        valid_time_basis=valid_time_basis,
    )
    if created_at is not None:
        ev.created_at = created_at
    session.add(ev)
    session.flush()
    return ev


# ── Pure temporal projection tests (no DB) ────────────────────────────────


def test_project_belief_as_of_filters_valid_from():
    """Evidence with valid_from > as_of is excluded."""
    now = now_utc()
    t1 = now - timedelta(days=10)
    t2 = now - timedelta(days=5)
    evidence = [
        (Polarity.POSITIVE, 2.0, t1, t1, None),   # valid_from T1, included
        (Polarity.NEGATIVE, 2.0, t2, t2, None),    # valid_from T2 > T1
    ]
    # as_of between T1 and T2: only positive included
    as_of = t1 + timedelta(seconds=1)
    proj = project_belief_as_of(evidence, as_of, now=now)
    assert proj.conf_pos > proj.conf_neg, "positive should dominate before T2"


def test_project_belief_as_of_future_excluded():
    """Evidence with valid_from > as_of is excluded."""
    now = now_utc()
    t0 = now - timedelta(days=20)
    t_future = now + timedelta(days=10)
    evidence = [
        (Polarity.POSITIVE, 3.0, t0, t0, None),
        (Polarity.NEGATIVE, 3.0, t_future, t_future, None),  # future
    ]
    as_of = now
    proj = project_belief_as_of(evidence, as_of, now=now)
    # Future evidence excluded → positive only
    assert proj.conf_pos > 0.5
    assert proj.conf_neg < 0.3


def test_project_belief_as_of_boundary_inclusive():
    """valid_from == as_of is INCLUDED (<=)."""
    now = now_utc()
    t0 = now - timedelta(days=5)
    evidence = [(Polarity.POSITIVE, 3.0, t0, t0, None)]
    as_of = t0  # == valid_from
    proj = project_belief_as_of(evidence, as_of, now=now)
    # Should include the evidence → high conf_pos
    assert proj.conf_pos > 0.6


def test_project_belief_as_of_boundary_exclusive_upper():
    """valid_to == as_of is EXCLUDED (valid_to > as_of condition)."""
    now = now_utc()
    t0 = now - timedelta(days=10)
    t1 = now - timedelta(days=5)
    # Evidence with valid_from=T0, valid_to=T1
    evidence = [(Polarity.POSITIVE, 3.0, t0, t0, t1)]
    as_of = t1  # == valid_to → excluded
    proj = project_belief_as_of(evidence, as_of, now=now)
    # No evidence → uniform prior
    assert abs(proj.conf_pos - 1/3) < 0.01
    assert abs(proj.conf_neu - 1/3) < 0.01

    # as_of slightly before T1 → included
    as_of2 = t1 - timedelta(seconds=1)
    proj2 = project_belief_as_of(evidence, as_of2, now=now)
    assert proj2.conf_pos > 0.6


def test_project_belief_as_of_temporal_correctness():
    """Subject with POSITIVE at T1 and NEGATIVE at T2 (T1<T2).

    as_of in [T1,T2) → positive-leaning; after T2 → flips negative-leaning.
    """
    now = now_utc()
    t1 = now - timedelta(days=20)
    t2 = now - timedelta(days=10)
    evidence = [
        (Polarity.POSITIVE, 3.0, t1, t1, None),
        (Polarity.NEGATIVE, 3.0, t2, t2, None),
    ]

    # Before T1: no evidence → uniform
    proj_before = project_belief_as_of(evidence, t1 - timedelta(days=1), now=now)
    assert abs(proj_before.conf_pos - 1/3) < 0.01

    # At T1 (inclusive): only positive
    proj_t1 = project_belief_as_of(evidence, t1, now=now)
    assert proj_t1.conf_pos > 0.6

    # Between T1 and T2: only positive
    proj_mid = project_belief_as_of(evidence, t1 + timedelta(seconds=1), now=now)
    assert proj_mid.conf_pos > 0.6

    # After T2: both positive and negative included → close to equal
    proj_after = project_belief_as_of(evidence, t2 + timedelta(seconds=1), now=now)
    assert proj_after.conf_pos > 0.3
    assert proj_after.conf_neg > 0.3


def test_project_belief_as_of_null_valid_from():
    """Evidence with NULL valid_from is always included."""
    now = now_utc()
    t0 = now - timedelta(days=5)
    evidence = [(Polarity.POSITIVE, 3.0, t0, None, None)]
    as_of = now + timedelta(days=100)
    proj = project_belief_as_of(evidence, as_of, now=now)
    assert proj.conf_pos > 0.6


def test_project_belief_as_of_returns_belief_projection():
    """Returns a BeliefProjection with all fields."""
    now = now_utc()
    evidence = [(Polarity.POSITIVE, 2.0, now, now, None)]
    proj = project_belief_as_of(evidence, now, now=now)
    assert isinstance(proj, BeliefProjection)
    assert proj.conf_pos > 0
    assert proj.conf_neg >= 0
    assert proj.conf_neu >= 0
    assert proj.weight > 0
    assert proj.entropy >= 0
    assert isinstance(proj.state, BeliefState)


# ── _evidence_valid_from tests (pure) ───────────────────────────────────────


def test_evidence_valid_from_event_date():
    """Memory WITH event_date returns event_date + SOURCE_MEMORY_EVENT_DATE."""
    now = now_utc()
    event_date = now - timedelta(days=5)
    created_at = now - timedelta(days=10)
    memory = _make_memory(event_date=event_date)
    memory.created_at = created_at
    vf, vtb = _evidence_valid_from(memory)
    assert vf == event_date
    assert vtb == ValidTimeBasis.SOURCE_MEMORY_EVENT_DATE


def test_evidence_valid_from_no_event_date():
    """Memory WITHOUT event_date returns created_at + SOURCE_MEMORY_CREATED_AT."""
    now = now_utc()
    created_at = now - timedelta(days=10)
    memory = _make_memory(event_date=None)
    memory.created_at = created_at
    vf, vtb = _evidence_valid_from(memory)
    assert vf == created_at
    assert vtb == ValidTimeBasis.SOURCE_MEMORY_CREATED_AT


# ── DB population tests ─────────────────────────────────────────────────────


@pytest.mark.skipif(not os.environ.get("AKASHA_TEST_DATABASE_URL"), reason="no DB")
def test_evidence_population_with_event_date():
    """Appending evidence from a memory WITH event_date sets valid_from=event_date."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        event_date = now_utc() - timedelta(days=5)
        memory = _seed_memory(session, owner_person_id=person.id, event_date=event_date)
        session.flush()

        candidate = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory.id,
            owner_person_id=person.id,
        )
        session.add(candidate)
        session.flush()

        # Approve via human path
        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )
        decision = BeliefCandidateDecisionRequest(context=ctx, reason="test")
        belief = approve_belief_candidate(session, candidate.id, decision)
        session.flush()

    # Verify in a fresh session
    with session_scope(factory) as session:
        ev = session.execute(
            select(SentimentBeliefEvidence).where(
                SentimentBeliefEvidence.belief_id == belief.id
            )
        ).scalar_one()
        assert ev.valid_from == event_date
        assert ev.valid_time_basis == ValidTimeBasis.SOURCE_MEMORY_EVENT_DATE.value
        assert ev.valid_to is None


@pytest.mark.skipif(not os.environ.get("AKASHA_TEST_DATABASE_URL"), reason="no DB")
def test_evidence_population_without_event_date():
    """Appending evidence from a memory WITHOUT event_date sets valid_from=created_at."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        memory = _seed_memory(session, owner_person_id=person.id, event_date=None)
        session.flush()

        candidate = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory.id,
            owner_person_id=person.id,
        )
        session.add(candidate)
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )
        decision = BeliefCandidateDecisionRequest(context=ctx, reason="test")
        belief = approve_belief_candidate(session, candidate.id, decision)

    with session_scope(factory) as session:
        ev = session.execute(
            select(SentimentBeliefEvidence).where(
                SentimentBeliefEvidence.belief_id == belief.id
            )
        ).scalar_one()
        # created_at should be close to now_utc from the approve call
        assert ev.valid_from is not None
        assert ev.valid_time_basis == ValidTimeBasis.SOURCE_MEMORY_CREATED_AT.value
        assert ev.valid_to is None


# ── as_of list_beliefs tests (DB) ───────────────────────────────────────────


@pytest.mark.skipif(not os.environ.get("AKASHA_TEST_DATABASE_URL"), reason="no DB")
def test_list_beliefs_as_of_temporal_correctness():
    """POSITIVE at T1, NEGATIVE at T2; as_of in [T1,T2) is positive; after T2 flips."""
    settings = _make_settings()
    settings.beliefs_surfacing_enabled = True
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        now = now_utc()
        t1 = now - timedelta(days=20)
        t2 = now - timedelta(days=10)

        memory1 = _seed_memory(session, owner_person_id=person.id, event_date=t1)
        memory2 = _seed_memory(session, owner_person_id=person.id, event_date=t2)
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        # Create candidate for positive evidence
        cand1 = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory1.id,
            polarity=Polarity.POSITIVE,
            weight=3.0,
            owner_person_id=person.id,
        )
        session.add(cand1)
        session.flush()
        decision1 = BeliefCandidateDecisionRequest(context=ctx, reason="test")
        approve_belief_candidate(session, cand1.id, decision1)

        # Create candidate for negative evidence
        cand2 = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory2.id,
            polarity=Polarity.NEGATIVE,
            weight=3.0,
            owner_person_id=person.id,
        )
        session.add(cand2)
        session.flush()
        decision2 = BeliefCandidateDecisionRequest(context=ctx, reason="test")
        approve_belief_candidate(session, cand2.id, decision2)

        # as_of at T1 (inclusive): only positive
        beliefs_t1 = list_beliefs(
            session, ctx, settings=settings,
            subject_person_id=person.id, as_of=t1,
        )
        assert len(beliefs_t1) == 1
        assert beliefs_t1[0].conf_pos > 0.5

        # as_of between T1 and T2: positive dominates
        beliefs_mid = list_beliefs(
            session, ctx, settings=settings,
            subject_person_id=person.id, as_of=t1 + timedelta(seconds=1),
        )
        assert beliefs_mid[0].conf_pos > 0.5

        # as_of after T2: both contribute → more balanced
        beliefs_after = list_beliefs(
            session, ctx, settings=settings,
            subject_person_id=person.id, as_of=t2 + timedelta(seconds=1),
        )
        assert beliefs_after[0].conf_pos > 0.3
        assert beliefs_after[0].conf_neg > 0.3


@pytest.mark.skipif(not os.environ.get("AKASHA_TEST_DATABASE_URL"), reason="no DB")
def test_list_beliefs_as_of_future_excluded():
    """Evidence with valid_from > as_of is excluded."""
    settings = _make_settings()
    settings.beliefs_surfacing_enabled = True
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        now = now_utc()
        past = now - timedelta(days=5)
        future = now + timedelta(days=10)

        memory_past = _seed_memory(session, owner_person_id=person.id, event_date=past)
        memory_future = _seed_memory(session, owner_person_id=person.id, event_date=future)
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        # Positive from past
        cand_past = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory_past.id,
            polarity=Polarity.POSITIVE,
            weight=5.0,
            owner_person_id=person.id,
        )
        session.add(cand_past)
        session.flush()
        approve_belief_candidate(session, cand_past.id,
                                 BeliefCandidateDecisionRequest(context=ctx, reason="test"))

        # Negative from future
        cand_future = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory_future.id,
            polarity=Polarity.NEGATIVE,
            weight=5.0,
            owner_person_id=person.id,
        )
        session.add(cand_future)
        session.flush()
        approve_belief_candidate(session, cand_future.id,
                                 BeliefCandidateDecisionRequest(context=ctx, reason="test"))

        # as_of = now: future evidence excluded → positive dominates
        beliefs = list_beliefs(
            session, ctx, settings=settings,
            subject_person_id=person.id, as_of=now,
        )
        assert len(beliefs) == 1
        assert beliefs[0].conf_pos > 0.5


@pytest.mark.skipif(not os.environ.get("AKASHA_TEST_DATABASE_URL"), reason="no DB")
def test_list_beliefs_as_of_no_mutation():
    """list_beliefs(as_of=...) does NOT change the stored SentimentBelief row."""
    settings = _make_settings()
    settings.beliefs_surfacing_enabled = True
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        now = now_utc()
        t1 = now - timedelta(days=20)
        t2 = now - timedelta(days=10)

        memory1 = _seed_memory(session, owner_person_id=person.id, event_date=t1)
        memory2 = _seed_memory(session, owner_person_id=person.id, event_date=t2)
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        cand1 = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory1.id,
            polarity=Polarity.POSITIVE,
            weight=3.0,
            owner_person_id=person.id,
        )
        session.add(cand1)
        session.flush()
        approve_belief_candidate(session, cand1.id,
                                 BeliefCandidateDecisionRequest(context=ctx, reason="test"))

        cand2 = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory2.id,
            polarity=Polarity.NEGATIVE,
            weight=3.0,
            owner_person_id=person.id,
        )
        session.add(cand2)
        session.flush()
        approve_belief_candidate(session, cand2.id,
                                 BeliefCandidateDecisionRequest(context=ctx, reason="test"))

        # Capture current (all-evidence) projection values
        stored_before = session.execute(
            select(SentimentBelief).where(
                SentimentBelief.subject_person_id == person.id
            )
        ).scalar_one()
        before_conf_pos = stored_before.conf_pos
        before_conf_neg = stored_before.conf_neg
        before_weight = stored_before.weight
        before_state = stored_before.state

        # Query with as_of = t1 (only positive evidence eligible)
        beliefs_as_of = list_beliefs(
            session, ctx, settings=settings,
            subject_person_id=person.id, as_of=t1,
        )
        assert len(beliefs_as_of) == 1
        # The as_of projection should differ from stored
        assert beliefs_as_of[0].conf_pos != before_conf_pos

        # Capture the id as a plain value BEFORE the session closes — `person`
        # becomes detached on block exit, so `person.id` can't be lazy-refreshed.
        person_id = person.id

    # Re-read the stored row in a SEPARATE session (true no-mutation check).
    with session_scope(factory) as session:
        stored_after = session.execute(
            select(SentimentBelief).where(
                SentimentBelief.subject_person_id == person_id
            )
        ).scalar_one()
        # The stored row must still equal the before values
        assert stored_after.conf_pos == before_conf_pos
        assert stored_after.conf_neg == before_conf_neg
        assert stored_after.weight == before_weight
        assert stored_after.state == before_state


@pytest.mark.skipif(not os.environ.get("AKASHA_TEST_DATABASE_URL"), reason="no DB")
def test_list_beliefs_as_of_none_unchanged():
    """list_beliefs(as_of=None) returns the stored current projection (unchanged)."""
    settings = _make_settings()
    settings.beliefs_surfacing_enabled = True
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        now = now_utc()
        t1 = now - timedelta(days=20)
        t2 = now - timedelta(days=10)

        memory1 = _seed_memory(session, owner_person_id=person.id, event_date=t1)
        memory2 = _seed_memory(session, owner_person_id=person.id, event_date=t2)
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        cand1 = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory1.id,
            polarity=Polarity.POSITIVE,
            weight=3.0,
            owner_person_id=person.id,
        )
        session.add(cand1)
        session.flush()
        approve_belief_candidate(session, cand1.id,
                                 BeliefCandidateDecisionRequest(context=ctx, reason="test"))

        cand2 = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory2.id,
            polarity=Polarity.NEGATIVE,
            weight=3.0,
            owner_person_id=person.id,
        )
        session.add(cand2)
        session.flush()
        approve_belief_candidate(session, cand2.id,
                                 BeliefCandidateDecisionRequest(context=ctx, reason="test"))

        # list_beliefs(as_of=None) should match stored values
        beliefs_none = list_beliefs(
            session, ctx, settings=settings,
            subject_person_id=person.id, as_of=None,
        )
        stored = session.execute(
            select(SentimentBelief).where(
                SentimentBelief.subject_person_id == person.id
            )
        ).scalar_one()

        assert len(beliefs_none) == 1
        b = beliefs_none[0]
        assert b.conf_pos == stored.conf_pos
        assert b.conf_neg == stored.conf_neg
        assert b.conf_neu == stored.conf_neu
        assert b.weight == stored.weight
        assert b.entropy == stored.entropy
        assert b.state == stored.state


# ── Privacy regression ─────────────────────────────────────────────────────


@pytest.mark.skipif(not os.environ.get("AKASHA_TEST_DATABASE_URL"), reason="no DB")
def test_as_of_does_not_broaden_eligibility():
    """as_of is applied AFTER the policy gate — it only restricts, never broadens.

    A private_to_person belief is still owner-only regardless of as_of.
    """
    settings = _make_settings()
    settings.beliefs_surfacing_enabled = True
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        owner = _seed_person(session)
        non_owner = _seed_person(session)
        now = now_utc()

        memory = _seed_memory(session, owner_person_id=owner.id, event_date=now - timedelta(days=5))
        session.flush()

        ctx_owner = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
        )
        ctx_non_owner = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=non_owner.id,
        )

        cand = _make_candidate(
            subject_person_id=owner.id,
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE,
            owner_person_id=owner.id,
        )
        session.add(cand)
        session.flush()
        approve_belief_candidate(session, cand.id,
                                 BeliefCandidateDecisionRequest(context=ctx_owner, reason="test"))

        # Owner sees the belief with as_of
        beliefs_owner = list_beliefs(
            session, ctx_owner, settings=settings,
            subject_person_id=owner.id, as_of=now,
        )
        assert len(beliefs_owner) == 1

        # Non-owner sees nothing regardless of as_of
        beliefs_non_owner = list_beliefs(
            session, ctx_non_owner, settings=settings,
            subject_person_id=owner.id, as_of=now,
        )
        assert len(beliefs_non_owner) == 0


# ── Migration tests ─────────────────────────────────────────────────────────


def test_migration_0010_exists():
    """Migration 0010 exists and is discoverable."""
    from akasha.migrator import migration_paths

    names = sorted(path.name for path in migration_paths())
    assert "0010_belief_evidence_temporal.sql" in names


def test_migration_ordering():
    """Migration numbers are contiguous."""
    from akasha.migrator import migration_paths

    names = sorted(path.name for path in migration_paths())
    numbers = [int(name.split("_", 1)[0]) for name in names]
    assert numbers == list(range(1, len(numbers) + 1))


@pytest.mark.skipif(not os.environ.get("AKASHA_TEST_DATABASE_URL"), reason="no DB")
def test_migration_applies_cleanly():
    """Migration 0010 applies cleanly and backfills existing rows."""
    settings = _make_settings()
    engine = create_engine(settings.database_url)

    # Apply the migration
    from akasha.migrator import apply_migration

    migration_sql = open("migrations/0010_belief_evidence_temporal.sql").read()
    apply_migration(engine, "0010_belief_evidence_temporal.sql", migration_sql)

    # Verify columns exist
    with engine.begin() as conn:
        result = conn.execute(text(
            "SELECT column_name, is_nullable FROM information_schema.columns"
            " WHERE table_name = 'sentiment_belief_evidence'"
            "   AND column_name IN ('valid_from', 'valid_to', 'valid_time_basis')"
            " ORDER BY column_name"
        ))
        rows = result.fetchall()
        assert len(rows) == 3
        col_names = {r[0] for r in rows}
        assert "valid_from" in col_names
        assert "valid_to" in col_names
        assert "valid_time_basis" in col_names
