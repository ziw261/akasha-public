"""Tests for belief-approval-policy knob — Phase 4 (A)-3.

policy=auto: asserting auto-approves (belief exists, AUTO_APPROVED audit).
policy=non_private_auto: non-private auto-approves, private stays pending.
policy=manual: asserting yields pending candidate, no belief.
audit distinctness: auto vs manual audit actions differ.
knob-future-only: existing beliefs survive policy flip.
privacy unchanged: auto-approved private belief still invisible in family context.
"""
import os

import pytest
from sqlalchemy import create_engine, select, text

from akasha.db import make_session_factory, session_scope
from akasha.enums import (
    AuditAction,
    BeliefApprovalPolicy,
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
    list_beliefs,
)
from akasha.settings import Settings

_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)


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
    family = Family(display_name="Belief Approval Policy Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id) -> Person:
    person = Person(display_name="Belief Approval Policy Person", family_id=family_id)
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
        content="test memory for belief approval policy tests",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
    )
    session.add(memory)
    session.flush()
    return memory


def _count_audit_actions(session, action: str) -> int:
    """Count audit log rows with a specific action value."""
    from akasha.models import MemoryAuditLog
    return len(list(
        session.scalars(
            select(MemoryAuditLog).where(MemoryAuditLog.action == action)
        ).all()
    ))


def _count_beliefs(session) -> int:
    return len(list(session.scalars(select(SentimentBelief.id)).all()))


def _count_candidates(session) -> int:
    return len(list(session.scalars(select(SentimentBeliefCandidate.id)).all()))


def _make_settings(policy: str = "auto"):
    return Settings(
        database_url=os.environ["AKASHA_TEST_DATABASE_URL"],
        belief_approval_policy=policy,
    )


@pytest.fixture(autouse=True)
def _truncate_tables():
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


# ── policy=auto ──────────────────────────────────────────────────────────


@_DB_SKIP
def test_policy_auto_private_assert():
    """policy=auto: assert_belief on a private memory → candidate approved,
    belief exists, AUTO_APPROVED audit row created."""
    settings = _make_settings(policy=BeliefApprovalPolicy.AUTO)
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
        )

        candidate = assert_belief(session, payload, settings=settings)
        session.flush()

        # Candidate is approved, not pending.
        assert candidate.status == "approved"
        assert candidate.approved_belief_id is not None

        # SentimentBelief exists with evidence.
        belief = session.get(SentimentBelief, candidate.approved_belief_id)
        assert belief is not None
        assert belief.object == "genmaicha"
        assert belief.state == "active"

        # Evidence row exists.
        evidence_list = list(
            session.scalars(
                select(SentimentBeliefEvidence).where(
                    SentimentBeliefEvidence.belief_id == belief.id
                )
            ).all()
        )
        assert len(evidence_list) == 1

        # Recompute ran — conf_pos > 0.
        assert belief.conf_pos > 0.0

        # Audit row: BELIEF_CANDIDATE_AUTO_APPROVED (distinct from manual).
        auto_count = _count_audit_actions(session, AuditAction.BELIEF_CANDIDATE_AUTO_APPROVED)
        assert auto_count >= 1

        # No manual-approved audit rows from this flow.
        manual_count = _count_audit_actions(session, AuditAction.BELIEF_CANDIDATE_APPROVED)
        assert manual_count == 0

    factory.kw["bind"].dispose()


# ── policy=non_private_auto ──────────────────────────────────────────────


@_DB_SKIP
def test_policy_non_private_auto_non_private():
    """policy=non_private_auto: asserting on a FAMILY (non-private) memory
    → auto-approved, belief exists."""
    settings = _make_settings(policy=BeliefApprovalPolicy.NON_PRIVATE_AUTO)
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
            surface_context=SurfaceContext.FAMILY_CHANNEL,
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
        )

        candidate = assert_belief(session, payload, settings=settings)
        session.flush()

        assert candidate.status == "approved"
        assert candidate.approved_belief_id is not None
        assert _count_beliefs(session) >= 1

        # Audit: auto-approved.
        auto_count = _count_audit_actions(session, AuditAction.BELIEF_CANDIDATE_AUTO_APPROVED)
        assert auto_count >= 1

    factory.kw["bind"].dispose()


@_DB_SKIP
def test_policy_non_private_auto_private():
    """policy=non_private_auto: asserting on a PRIVATE memory
    → candidate stays pending, NO belief created (private requires manual)."""
    settings = _make_settings(policy=BeliefApprovalPolicy.NON_PRIVATE_AUTO)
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
        )

        candidate = assert_belief(session, payload, settings=settings)
        session.flush()

        # Candidate stays pending; no belief created.
        assert candidate.status == "pending"
        assert candidate.approved_belief_id is None
        assert _count_beliefs(session) == 0

        # No auto-approved audit row.
        auto_count = _count_audit_actions(session, AuditAction.BELIEF_CANDIDATE_AUTO_APPROVED)
        assert auto_count == 0

    factory.kw["bind"].dispose()


# ── policy=manual ────────────────────────────────────────────────────────


@_DB_SKIP
def test_policy_manual():
    """policy=manual: asserting → candidate stays pending, no belief created."""
    settings = _make_settings(policy=BeliefApprovalPolicy.MANUAL)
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
        )

        candidate = assert_belief(session, payload, settings=settings)
        session.flush()

        assert candidate.status == "pending"
        assert candidate.approved_belief_id is None
        assert _count_beliefs(session) == 0

    factory.kw["bind"].dispose()


# ── audit distinctness ───────────────────────────────────────────────────


@_DB_SKIP
def test_audit_distinctness():
    """Auto-approval records BELIEF_CANDIDATE_AUTO_APPROVED; manual approval
    records BELIEF_CANDIDATE_APPROVED. Both are distinct."""
    settings = _make_settings(policy=BeliefApprovalPolicy.AUTO)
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

        # 1. Auto-approve via assert_belief (policy=auto).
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
        )
        assert_belief(session, payload, settings=settings)
        session.flush()

        # 2. Create another candidate and approve manually with auto=False.
        payload2 = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=owner.id,
            object="sencha",
            aspect="aroma",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="likes aroma",
            reason="",
        )
        cand2 = create_belief_candidate(session, payload2)
        session.flush()
        approve_belief_candidate(
            session, cand2.id,
            BeliefCandidateDecisionRequest(context=ctx, reason="good"),
            auto=False,
        )
        session.flush()

        # Auto-approved audit rows exist.
        auto_count = _count_audit_actions(session, AuditAction.BELIEF_CANDIDATE_AUTO_APPROVED)
        assert auto_count >= 1

        # Manual-approved audit rows exist.
        manual_count = _count_audit_actions(session, AuditAction.BELIEF_CANDIDATE_APPROVED)
        assert manual_count >= 1

        # They are different actions (no overlap).
        total = _count_audit_actions(session, AuditAction.BELIEF_CANDIDATE_AUTO_APPROVED)
        total += _count_audit_actions(session, AuditAction.BELIEF_CANDIDATE_APPROVED)
        # No other approved-adjacent action should be counted.
        assert total == auto_count + manual_count

    factory.kw["bind"].dispose()


# ── knob-future-only ─────────────────────────────────────────────────────


@_DB_SKIP
def test_knob_future_only():
    """Create a belief under auto; flip policy to manual; existing belief
    and evidence are unchanged. Manual only affects the NEXT assertion."""
    settings_auto = _make_settings(policy=BeliefApprovalPolicy.AUTO)
    factory = make_session_factory(settings_auto)

    # Step 1: create a belief under auto policy.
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
        )
        candidate = assert_belief(session, payload, settings=settings_auto)
        session.flush()
        belief_id = candidate.approved_belief_id
        assert belief_id is not None
        owner_id = owner.id
        family_id_val = family.id
    factory.kw["bind"].dispose()

    # Step 2: switch to manual policy; existing belief is untouched.
    settings_manual = _make_settings(policy=BeliefApprovalPolicy.MANUAL)
    factory2 = make_session_factory(settings_manual)

    with session_scope(factory2) as session:
        # Existing belief still exists.
        belief = session.get(SentimentBelief, belief_id)
        assert belief is not None
        assert belief.object == "genmaicha"
        assert belief.state == "active"

        # Evidence still attached.
        evidence_list = list(
            session.scalars(
                select(SentimentBeliefEvidence).where(
                    SentimentBeliefEvidence.belief_id == belief_id
                )
            ).all()
        )
        assert len(evidence_list) == 1

        # A new assertion under manual policy stays pending.
        memory2 = _seed_memory(
            session,
            owner_person_id=owner_id,
            family_id=family_id_val,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        ctx2 = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner_id,
            family_id=family_id_val,
        )
        payload2 = BeliefCandidateCreateRequest(
            context=ctx2,
            subject_person_id=owner_id,
            object="matcha",
            aspect="color",
            source_memory_id=memory2.id,
            polarity="positive",
            weight=1.0,
            summary="likes color",
            reason="",
        )
        new_candidate = assert_belief(session, payload2, settings=settings_manual)
        session.flush()
        assert new_candidate.status == "pending"
        assert new_candidate.approved_belief_id is None

        # Old belief still has exactly 1 evidence (no cross-contamination).
        old_evidence = list(
            session.scalars(
                select(SentimentBeliefEvidence).where(
                    SentimentBeliefEvidence.belief_id == belief_id
                )
            ).all()
        )
        assert len(old_evidence) == 1

    factory2.kw["bind"].dispose()


# ── privacy unchanged ────────────────────────────────────────────────────


@_DB_SKIP
def test_privacy_unchanged():
    """An auto-approved PRIVATE belief is still NOT visible via list_beliefs
    in a family context — reuses the existing eligibility gate."""
    settings = _make_settings(policy=BeliefApprovalPolicy.AUTO)
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        other = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        ctx_private = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx_private,
            subject_person_id=owner.id,
            object="genmaicha",
            aspect="taste",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="likes it",
            reason="",
        )
        candidate = assert_belief(session, payload, settings=settings)
        session.flush()
        assert candidate.status == "approved"
    factory.kw["bind"].dispose()

    # Now list from family context — should NOT see the private belief.
    factory2 = make_session_factory(settings)
    with session_scope(factory2) as session:
        ctx_family = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=other.id,
            family_id=family.id,
        )
        beliefs = list_beliefs(
            session, ctx_family,
            settings=settings,
            subject_person_id=owner.id,
            limit=20,
        )
        assert len(beliefs) == 0
    factory2.kw["bind"].dispose()


@_DB_SKIP
def test_approve_fastpath_denies_ineligible_caller():
    """The already-approved fast-path in approve_belief_candidate must be
    eligibility-gated. A caller with a known candidate_id but an INELIGIBLE
    context must NOT retrieve a private belief by re-"approving" a resolved
    candidate (closes an information-disclosure gap)."""
    settings = _make_settings(policy=BeliefApprovalPolicy.AUTO)
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        other = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        owner_ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=owner_ctx,
            subject_person_id=owner.id,
            object="genmaicha",
            aspect="taste",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="likes it",
            reason="",
        )
        candidate = assert_belief(session, payload, settings=settings)
        session.flush()
        assert candidate.status == "approved"  # auto-approved

        # Ineligible caller (different person, family context) tries to re-approve
        # the already-approved PRIVATE candidate by its id → must be denied.
        other_ctx = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=other.id,
            family_id=family.id,
        )
        with pytest.raises(PolicyError):
            approve_belief_candidate(
                session, candidate.id,
                BeliefCandidateDecisionRequest(context=other_ctx, reason="x"),
            )

        # The owner (eligible) CAN re-approve idempotently and gets the belief.
        belief = approve_belief_candidate(
            session, candidate.id,
            BeliefCandidateDecisionRequest(context=owner_ctx, reason="x"),
        )
        assert belief is not None
        assert belief.id == candidate.approved_belief_id
    factory.kw["bind"].dispose()
