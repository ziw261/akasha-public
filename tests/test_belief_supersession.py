"""Tests for belief-evidence supersession closure (Build Item #2b).

Memory-level supersession closes (not removes) belief evidence derived from the
superseded memory: valid_to is set so the half-open interval gets its end, and
the stored current projection recomputes over open-now evidence only.
"""
import os
from datetime import timedelta
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select, text

from akasha.db import make_session_factory, session_scope
from akasha.enums import (
    AuditAction,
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
    Memory,
    MemoryAuditLog,
    Person,
    SentimentBelief,
    SentimentBeliefCandidate,
    SentimentBeliefEvidence,
    now_utc,
)
from akasha.schemas import (
    BeliefCandidateDecisionRequest,
    ContextEnvelope,
    MemoryConflictCreate,
    MemoryConflictResolve,
    MemoryCreate,
)
from akasha.service import (
    PolicyError,
    approve_belief_candidate,
    close_belief_evidence_for_superseded_memory,
    create_memory_conflict,
    forget_memory,
    list_beliefs,
    remember_memory,
    resolve_memory_conflict,
)
from akasha.settings import Settings

# ── skipif marker for DB-backed tests only ──
_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)


# ── helpers (copied pattern from test_belief_temporal.py) ─────────────────────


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
        content="test memory for belief supersession tests",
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


# ── DB harness ───────────────────────────────────────────────────────────────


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
            " sentiment_belief, memory_conflicts, memory_audit_log, memories, persons"
            " RESTART IDENTITY CASCADE"
        ))
    eng.dispose()
    yield


def _make_settings():
    return Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])


def _seed_person(session, family_id=None) -> Person:
    person = Person(display_name="Supersession Test Person", family_id=family_id)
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
        content="test memory for supersession tests",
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


# ── Tests ────────────────────────────────────────────────────────────────────


@_DB_SKIP
def test_supersede_via_remember_closes_evidence():
    """remember_memory(supersedes_id=A) closes A's open evidence at new memory's
    valid_from and recomputes beliefs; stored current projection no longer
    includes A's evidence."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        now = now_utc()
        t1 = now - timedelta(days=20)
        t2 = now - timedelta(days=10)

        # Memory A with event_date=T1
        memory_a = _seed_memory(session, owner_person_id=person.id, event_date=t1)
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        # Create positive candidate from A and approve → belief with pos evidence
        cand = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory_a.id,
            polarity=Polarity.POSITIVE,
            weight=3.0,
            owner_person_id=person.id,
        )
        session.add(cand)
        session.flush()
        belief = approve_belief_candidate(
            session, cand.id,
            BeliefCandidateDecisionRequest(context=ctx, reason="test"),
        )
        session.flush()

        # Capture belief before supersession
        before_conf_pos = belief.conf_pos
        before_weight = belief.weight

        # Now remember_memory with supersedes_id=memory_a.id, event_date=T2
        payload = MemoryCreate(
            context=ctx,
            owner_person_id=person.id,
            content="superseding memory",
            memory_type=MemoryType.SEMANTIC_FACT,
            source=SourceKind.ASSERTED,
            visibility=Visibility.PRIVATE_TO_PERSON,
            confidence=1.0,
            importance=0.5,
            sensitivity=1,
            supersedes_id=memory_a.id,
            event_date=t2,
        )
        remember_memory(session, ctx, payload,
                        hindsight_config=None)
        session.flush()

        # Assert: memory_a's evidence has valid_to == t2 (memory_b's valid_from)
        ev = session.execute(
            select(SentimentBeliefEvidence).where(
                SentimentBeliefEvidence.source_memory_id == memory_a.id,
            )
        ).scalar_one()
        assert ev.valid_to is not None
        assert ev.valid_to == t2

        # Assert: belief was recomputed and no longer includes A's evidence
        # (weight dropped, conf_pos decreased)
        # Reload the belief
        session.refresh(belief)
        assert belief.weight < before_weight
        assert belief.conf_pos < before_conf_pos

        # Assert: audit row exists
        audit = session.execute(
            select(MemoryAuditLog).where(
                MemoryAuditLog.action == AuditAction.BELIEF_EVIDENCE_CLOSED.value,
                MemoryAuditLog.memory_id == memory_a.id,
            )
        ).scalar_one_or_none()
        assert audit is not None
        assert audit.metadata_json is not None
        assert "belief_ids" in audit.metadata_json
        assert "evidence_count" in audit.metadata_json


@_DB_SKIP
def test_supersession_temporal_flip_end_to_end():
    """Belief with POSITIVE from A (valid_from=T1); B supersedes A at T2 with
    NEGATIVE evidence → stored current belief neg-leaning;
    list_beliefs(as_of in [T1,T2)) pos-leaning; as_of>=T2 neg-leaning."""
    settings = _make_settings()
    settings.beliefs_surfacing_enabled = True
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        now = now_utc()
        t1 = now - timedelta(days=20)
        t2 = now - timedelta(days=10)

        # Memory A (pos) at T1
        memory_a = _seed_memory(session, owner_person_id=person.id, event_date=t1)
        # Memory B (neg) at T2
        memory_b = _seed_memory(session, owner_person_id=person.id, event_date=t2)
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        # Positive candidate from A → approve
        cand_a = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory_a.id,
            polarity=Polarity.POSITIVE,
            weight=3.0,
            owner_person_id=person.id,
        )
        session.add(cand_a)
        session.flush()
        approve_belief_candidate(session, cand_a.id,
                                 BeliefCandidateDecisionRequest(context=ctx, reason="test"))

        # Supersede A with B via remember_memory
        payload = MemoryCreate(
            context=ctx,
            owner_person_id=person.id,
            content="superseding memory",
            memory_type=MemoryType.SEMANTIC_FACT,
            source=SourceKind.ASSERTED,
            visibility=Visibility.PRIVATE_TO_PERSON,
            confidence=1.0,
            importance=0.5,
            sensitivity=1,
            supersedes_id=memory_a.id,
            event_date=t2,
        )
        remember_memory(session, ctx, payload,
                        hindsight_config=None)

        # Negative candidate from B → approve
        cand_b = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory_b.id,
            polarity=Polarity.NEGATIVE,
            weight=3.0,
            owner_person_id=person.id,
        )
        session.add(cand_b)
        session.flush()
        approve_belief_candidate(session, cand_b.id,
                                 BeliefCandidateDecisionRequest(context=ctx, reason="test"))

        # Capture person_id before session closes
        person_id = person.id

    # Fresh session for reads
    with session_scope(factory) as session:
        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person_id,
        )

        # Stored current projection should be neg-leaning (A's evidence closed,
        # only B's evidence contributes)
        stored = session.execute(
            select(SentimentBelief).where(
                SentimentBelief.subject_person_id == person_id,
            )
        ).scalar_one()
        assert stored.conf_neg > stored.conf_pos, (
            f"expected neg-leaning got pos={stored.conf_pos:.3f} neg={stored.conf_neg:.3f}"
        )

        # as_of between T1 and T2: only A's evidence → pos-leaning
        beliefs_mid = list_beliefs(
            session, ctx, settings=settings,
            subject_person_id=person_id, as_of=t1 + timedelta(seconds=1),
        )
        assert len(beliefs_mid) == 1
        assert beliefs_mid[0].conf_pos > beliefs_mid[0].conf_neg

        # as_of >= T2: both A (now closed) and B → B's neg dominates
        # but A's evidence was valid until T2 (valid_to=T2), so it still
        # contributes at as_of=T2 boundary. At as_of > T2, A's evidence is
        # excluded (valid_to > as_of check).
        beliefs_after = list_beliefs(
            session, ctx, settings=settings,
            subject_person_id=person_id, as_of=t2 + timedelta(seconds=1),
        )
        assert len(beliefs_after) == 1
        assert beliefs_after[0].conf_neg > beliefs_after[0].conf_pos


@_DB_SKIP
def test_closure_idempotent():
    """Run closure twice; second run returns [] and valid_to unchanged."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        now = now_utc()
        t1 = now - timedelta(days=20)

        memory_a = _seed_memory(session, owner_person_id=person.id, event_date=t1)
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        cand = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory_a.id,
            polarity=Polarity.POSITIVE,
            weight=3.0,
            owner_person_id=person.id,
        )
        session.add(cand)
        session.flush()
        approve_belief_candidate(session, cand.id,
                                 BeliefCandidateDecisionRequest(context=ctx, reason="test"))

        closed_at = now_utc()
        first_ids = close_belief_evidence_for_superseded_memory(
            session, memory_a, closed_at=closed_at,
        )
        assert len(first_ids) > 0

        # Second call should return [] (no open evidence left)
        second_ids = close_belief_evidence_for_superseded_memory(
            session, memory_a, closed_at=closed_at,
        )
        assert second_ids == []

        # valid_to should be unchanged
        ev = session.execute(
            select(SentimentBeliefEvidence).where(
                SentimentBeliefEvidence.source_memory_id == memory_a.id,
            )
        ).scalar_one()
        assert ev.valid_to == closed_at


@_DB_SKIP
def test_inverted_interval_clamp():
    """A's evidence valid_from=T5; close with closed_at=T3<T5 → valid_to==T5
    (empty interval) and evidence excluded from current projection AND as_of."""
    settings = _make_settings()
    settings.beliefs_surfacing_enabled = True
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        now = now_utc()
        t3 = now - timedelta(days=30)  # closed_at
        t5 = now - timedelta(days=10)  # valid_from (T5 > T3)

        memory_a = _seed_memory(session, owner_person_id=person.id, event_date=t5)
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        cand = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory_a.id,
            polarity=Polarity.POSITIVE,
            weight=5.0,
            owner_person_id=person.id,
        )
        session.add(cand)
        session.flush()
        approve_belief_candidate(session, cand.id,
                                 BeliefCandidateDecisionRequest(context=ctx, reason="test"))

        # Close with closed_at=T3 < T5 (inverted)
        close_belief_evidence_for_superseded_memory(
            session, memory_a, closed_at=t3,
        )

        # Verify clamp: valid_to == valid_from (T5)
        ev = session.execute(
            select(SentimentBeliefEvidence).where(
                SentimentBeliefEvidence.source_memory_id == memory_a.id,
            )
        ).scalar_one()
        assert ev.valid_to == t5, f"expected clamp to {t5}, got {ev.valid_to}"
        assert ev.valid_from == t5

        # Evidence excluded from current projection (weight dropped)
        stored = session.execute(
            select(SentimentBelief).where(
                SentimentBelief.subject_person_id == person.id,
            )
        ).scalar_one()
        assert stored.weight < 5.0  # evidence excluded → weight < min_weight

        # Also excluded from as_of at any time (empty interval)
        person_id = person.id

    with session_scope(factory) as session:
        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person_id,
        )
        # as_of at T5 (valid_from == as_of → included by <=, but valid_to == T5 → excluded by >)
        beliefs = list_beliefs(
            session, ctx, settings=settings,
            subject_person_id=person_id, as_of=t5,
        )
        # valid_to == T5 and as_of == T5 → excluded (valid_to > as_of is false)
        # So evidence is excluded → uniform prior
        if beliefs:
            assert beliefs[0].conf_pos < 0.5  # uniform or no evidence


@_DB_SKIP
def test_reconcile_invalidate_removes_evidence():
    """Reconcile 'invalidate' calls existing invalidate_belief_evidence_for_memory
    after target.status=INVALIDATED; evidence rows are REMOVED (not closed)."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        now = now_utc()

        memory_a = _seed_memory(
            session, owner_person_id=person.id, event_date=now - timedelta(days=5)
        )
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        cand = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory_a.id,
            polarity=Polarity.POSITIVE,
            weight=3.0,
            owner_person_id=person.id,
        )
        session.add(cand)
        session.flush()
        approve_belief_candidate(session, cand.id,
                                 BeliefCandidateDecisionRequest(context=ctx, reason="test"))

        # Create a conflict with memory_a as target
        memory_b = _seed_memory(session, owner_person_id=person.id)
        session.flush()
        conflict = create_memory_conflict(session, MemoryConflictCreate(
            context=ctx, memory_id=memory_a.id,
            conflicts_with_memory_id=memory_b.id, reason="test conflict",
        ))

        # Resolve with invalidate action
        resolve_memory_conflict(session, conflict.id, MemoryConflictResolve(
            context=ctx, status="resolved",
            resolution_action="invalidate",
            target_memory_id=memory_a.id,
            reason="test invalidate",
        ))

        # Evidence rows should be REMOVED (not closed)
        ev_count = session.execute(
            select(SentimentBeliefEvidence).where(
                SentimentBeliefEvidence.source_memory_id == memory_a.id,
            )
        ).all()
        assert len(ev_count) == 0

        # Belief should be recomputed (weight dropped)
        stored = session.execute(
            select(SentimentBelief).where(
                SentimentBelief.subject_person_id == person.id,
            )
        ).scalar_one()
        assert stored.weight < 3.0  # no evidence → weight dropped


@_DB_SKIP
def test_reconcile_deprecate_closes_at_now():
    """Reconcile 'deprecate' closes belief evidence at now."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        now = now_utc()
        t1 = now - timedelta(days=10)

        memory_a = _seed_memory(session, owner_person_id=person.id, event_date=t1)
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        cand = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory_a.id,
            polarity=Polarity.POSITIVE,
            weight=3.0,
            owner_person_id=person.id,
        )
        session.add(cand)
        session.flush()
        approve_belief_candidate(session, cand.id,
                                 BeliefCandidateDecisionRequest(context=ctx, reason="test"))

        # Capture evidence valid_to before resolve (should be None)
        ev_before = session.execute(
            select(SentimentBeliefEvidence).where(
                SentimentBeliefEvidence.source_memory_id == memory_a.id,
            )
        ).scalar_one()
        assert ev_before.valid_to is None

        memory_b = _seed_memory(session, owner_person_id=person.id)
        session.flush()
        conflict = create_memory_conflict(session, MemoryConflictCreate(
            context=ctx, memory_id=memory_a.id,
            conflicts_with_memory_id=memory_b.id, reason="test conflict",
        ))

        resolve_memory_conflict(session, conflict.id, MemoryConflictResolve(
            context=ctx, status="resolved",
            resolution_action="deprecate",
            target_memory_id=memory_a.id,
            reason="test deprecate",
        ))

        # Evidence should be CLOSED at now (valid_to is set to ~now)
        ev_after = session.execute(
            select(SentimentBeliefEvidence).where(
                SentimentBeliefEvidence.source_memory_id == memory_a.id,
            )
        ).scalar_one()
        assert ev_after.valid_to is not None
        assert ev_after.valid_to > t1  # closed at now, not at t1


@_DB_SKIP
def test_reconcile_supersede_closes():
    """Reconcile 'supersede' closes belief evidence at replacement's valid_from."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        now = now_utc()
        t1 = now - timedelta(days=20)
        t2 = now - timedelta(days=10)

        memory_a = _seed_memory(session, owner_person_id=person.id, event_date=t1)
        memory_b = _seed_memory(session, owner_person_id=person.id, event_date=t2)
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        cand = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory_a.id,
            polarity=Polarity.POSITIVE,
            weight=3.0,
            owner_person_id=person.id,
        )
        session.add(cand)
        session.flush()
        approve_belief_candidate(session, cand.id,
                                 BeliefCandidateDecisionRequest(context=ctx, reason="test"))

        conflict = create_memory_conflict(session, MemoryConflictCreate(
            context=ctx, memory_id=memory_a.id,
            conflicts_with_memory_id=memory_b.id, reason="test conflict",
        ))

        resolve_memory_conflict(session, conflict.id, MemoryConflictResolve(
            context=ctx, status="resolved",
            resolution_action="supersede",
            target_memory_id=memory_a.id,
            replacement_memory_id=memory_b.id,
            reason="test supersede",
        ))

        # Evidence should be CLOSED at replacement's valid_from (t2)
        ev = session.execute(
            select(SentimentBeliefEvidence).where(
                SentimentBeliefEvidence.source_memory_id == memory_a.id,
            )
        ).scalar_one()
        assert ev.valid_to is not None
        assert ev.valid_to == t2


@_DB_SKIP
def test_open_filter_excludes_future_valid_from():
    """Evidence with valid_from in the FUTURE does not contribute to the stored
    current projection at approve-time recompute."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        now = now_utc()
        past = now - timedelta(days=5)
        future = now + timedelta(days=10)

        # Memory with event_date in the past
        memory_past = _seed_memory(session, owner_person_id=person.id, event_date=past)
        # Memory with event_date in the future
        memory_future = _seed_memory(session, owner_person_id=person.id, event_date=future)
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        # Approve positive candidate from past memory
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

        # Approve negative candidate from future memory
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

        # Stored current projection should only include past evidence (positive)
        # because future evidence has valid_from > now → excluded by _open_evidence_tuples
        stored = session.execute(
            select(SentimentBelief).where(
                SentimentBelief.subject_person_id == person.id,
            )
        ).scalar_one()
        assert stored.conf_pos > stored.conf_neg, (
            f"expected pos > neg got pos={stored.conf_pos:.3f} neg={stored.conf_neg:.3f}"
        )


@_DB_SKIP
def test_forget_still_removes():
    """forget_memory still removes evidence rows (not closed)."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        now = now_utc()

        memory_a = _seed_memory(
            session, owner_person_id=person.id, event_date=now - timedelta(days=5)
        )
        session.flush()

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        cand = _make_candidate(
            subject_person_id=person.id,
            source_memory_id=memory_a.id,
            polarity=Polarity.POSITIVE,
            weight=3.0,
            owner_person_id=person.id,
        )
        session.add(cand)
        session.flush()
        approve_belief_candidate(session, cand.id,
                                 BeliefCandidateDecisionRequest(context=ctx, reason="test"))

        # Evidence exists before forget
        ev_count_before = session.execute(
            select(SentimentBeliefEvidence).where(
                SentimentBeliefEvidence.source_memory_id == memory_a.id,
            )
        ).all()
        assert len(ev_count_before) == 1

        # Forget the memory
        forget_memory(session, ctx, memory_a.id, reason="test forget")

        # Evidence rows should be REMOVED (deleted), not closed
        ev_count_after = session.execute(
            select(SentimentBeliefEvidence).where(
                SentimentBeliefEvidence.source_memory_id == memory_a.id,
            )
        ).all()
        assert len(ev_count_after) == 0


@_DB_SKIP
def test_privacy_closure_does_not_widen():
    """After closure, a private-derived belief remains owner-only."""
    settings = _make_settings()
    settings.beliefs_surfacing_enabled = True
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        owner = _seed_person(session)
        non_owner = _seed_person(session)
        now = now_utc()

        memory_a = _seed_memory(session, owner_person_id=owner.id,
                                event_date=now - timedelta(days=5))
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
            source_memory_id=memory_a.id,
            polarity=Polarity.POSITIVE,
            weight=3.0,
            owner_person_id=owner.id,
        )
        session.add(cand)
        session.flush()
        approve_belief_candidate(session, cand.id,
                                 BeliefCandidateDecisionRequest(context=ctx_owner, reason="test"))

        # Supersede via remember
        payload = MemoryCreate(
            context=ctx_owner,
            owner_person_id=owner.id,
            content="superseding memory",
            memory_type=MemoryType.SEMANTIC_FACT,
            source=SourceKind.ASSERTED,
            visibility=Visibility.PRIVATE_TO_PERSON,
            confidence=1.0,
            importance=0.5,
            sensitivity=1,
            supersedes_id=memory_a.id,
            event_date=now,
        )
        remember_memory(session, ctx_owner, payload,
                        hindsight_config=None)

        owner_id = owner.id
        non_owner_id = non_owner.id

    # Fresh session for reads
    with session_scope(factory) as session:
        ctx_owner = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner_id,
        )
        ctx_non_owner = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=non_owner_id,
        )

        # Owner still sees the belief
        beliefs_owner = list_beliefs(
            session, ctx_owner, settings=settings,
            subject_person_id=owner_id,
        )
        assert len(beliefs_owner) == 1

        # Non-owner sees nothing
        beliefs_non_owner = list_beliefs(
            session, ctx_non_owner, settings=settings,
            subject_person_id=owner_id,
        )
        assert len(beliefs_non_owner) == 0


@_DB_SKIP
def test_supersede_requires_readable_target():
    """A caller CANNOT supersede a private memory it cannot read (authz guard).

    Non-vacuous: without the can_read_memory gate in remember_memory's supersede
    path, this remember_memory call would succeed and deprecate + close a
    non-owner's belief evidence (cross-scope tampering).
    """
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        owner = _seed_person(session)
        attacker = _seed_person(session)
        # Owner's PRIVATE memory the attacker must not be able to supersede.
        victim = _seed_memory(
            session, owner_person_id=owner.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        session.flush()

        ctx_attacker = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=attacker.id,
        )
        payload = MemoryCreate(
            context=ctx_attacker,
            owner_person_id=attacker.id,
            content="attacker's superseding memory",
            memory_type=MemoryType.SEMANTIC_FACT,
            source=SourceKind.ASSERTED,
            visibility=Visibility.PRIVATE_TO_PERSON,
            confidence=1.0,
            importance=0.5,
            sensitivity=1,
            supersedes_id=victim.id,
        )
        with pytest.raises(PolicyError):
            remember_memory(session, ctx_attacker, payload, hindsight_config=None)
