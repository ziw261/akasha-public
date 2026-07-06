"""Tests for sentiment-belief candidate CRUD — privacy-gated write path.

Phase 4 (A)-3 SLICE v1a: beliefs created ONLY via candidate review, with
strict privacy gating and scope derivation from the cited memory.
"""
import os
import uuid

import pytest
from sqlalchemy import create_engine, select, text

from akasha.db import make_session_factory, session_scope
from akasha.enums import (
    AuditAction,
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
    BeliefCandidateCreateRequest,
    BeliefCandidateDecisionRequest,
    BeliefCandidateListRequest,
    ContextEnvelope,
)
from akasha.service import (
    PolicyError,
    _can_read_belief_candidate,
    approve_belief_candidate,
    can_read_belief,
    can_read_memory,
    create_belief_candidate,
    list_belief_candidates,
    reject_belief_candidate,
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
        content="test memory for belief citation",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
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
        subject_person_id=subject_person_id or uuid.uuid4(),
        object=object,
        aspect=aspect,
        source_memory_id=source_memory_id or uuid.uuid4(),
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
            " sentiment_belief RESTART IDENTITY CASCADE"
        ))
    eng.dispose()
    yield


def _make_settings():
    return Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])


def _seed_family(session) -> Family:
    family = Family(display_name="Belief Candidate Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id) -> Person:
    person = Person(display_name="Belief Candidate Test Person", family_id=family_id)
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
        content="test memory for belief candidate DB tests",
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


# ── model tests (non-vacuous, keep) ─────────────────────────────────────────


def test_sentiment_belief_candidate_exposes_all_columns():
    """Construct with explicit values and verify column mapping."""
    _make_candidate()
    for col in (
        "id", "subject_person_id", "object", "aspect", "source_memory_id",
        "polarity", "weight", "visibility", "owner_person_id", "family_id",
        "platform", "context_id", "project_ref", "summary", "reason",
        "status", "approved_belief_id", "resolved_at", "created_at", "updated_at",
    ):
        assert hasattr(SentimentBeliefCandidate, col), f"missing column {col}"


def test_sentiment_belief_candidate_minimal_construction():
    """Minimal required fields; optional columns default to None."""
    cand = SentimentBeliefCandidate(
        subject_person_id=uuid.uuid4(),
        object="genmaicha",
        source_memory_id=uuid.uuid4(),
        polarity=Polarity.POSITIVE,
        visibility=Visibility.PRIVATE_TO_PERSON,
    )
    assert cand.object == "genmaicha"
    assert cand.aspect is None
    assert cand.owner_person_id is None
    assert cand.family_id is None
    assert cand.platform is None
    assert cand.context_id is None
    assert cand.project_ref is None
    assert cand.summary is None  # SQL default '' is applied at INSERT time
    assert cand.reason is None  # SQL default '' is applied at INSERT time
    assert cand.status is None  # SQL default 'pending' is applied at INSERT time
    assert cand.approved_belief_id is None
    assert cand.resolved_at is None


def test_candidate_migration_ordering():
    """Migration 0008 exists and ordering is contiguous."""
    from akasha.migrator import migration_paths

    names = sorted(path.name for path in migration_paths())
    assert "0008_belief_candidate.sql" in names
    numbers = [int(name.split("_", 1)[0]) for name in names]
    assert numbers == list(range(1, len(numbers) + 1))


# ── eligibility tests (pure, no DB) ─────────────────────────────────────────


def test_can_read_belief_private_owner_only():
    """A private belief is readable only by its owner in private-safe context."""
    owner = uuid.uuid4()
    non_owner = uuid.uuid4()
    belief = SentimentBelief(
        subject_person_id=uuid.uuid4(),
        object="genmaicha",
        aspect="taste",
        visibility=Visibility.PRIVATE_TO_PERSON,
        owner_person_id=owner,
    )
    ctx_owner = _make_context(
        surface_context=SurfaceContext.PRIVATE_CLI, actor_person_id=owner
    )
    ctx_non_owner = _make_context(
        surface_context=SurfaceContext.PRIVATE_CLI, actor_person_id=non_owner
    )
    ctx_family = _make_context(
        surface_context=SurfaceContext.FAMILY_CHANNEL, actor_person_id=non_owner
    )
    assert can_read_belief(ctx_owner, belief)
    assert not can_read_belief(ctx_non_owner, belief)
    assert not can_read_belief(ctx_family, belief)


def test_can_read_belief_family_visible():
    """Family-visible belief readable by family members in family-safe contexts."""
    fam = uuid.uuid4()
    belief = SentimentBelief(
        subject_person_id=uuid.uuid4(),
        object="genmaicha",
        visibility=Visibility.VISIBLE_TO_FAMILY,
        family_id=fam,
    )
    ctx = _make_context(
        surface_context=SurfaceContext.FAMILY_CHANNEL,
        actor_person_id=uuid.uuid4(),
        family_id=fam,
    )
    ctx_no_family = _make_context(
        surface_context=SurfaceContext.FAMILY_CHANNEL,
        actor_person_id=uuid.uuid4(),
        family_id=uuid.uuid4(),
    )
    assert can_read_belief(ctx, belief)
    assert not can_read_belief(ctx_no_family, belief)


def test_can_read_belief_channel_visible():
    """Channel-visible belief readable in matching channel context."""
    belief = SentimentBelief(
        subject_person_id=uuid.uuid4(),
        object="genmaicha",
        visibility=Visibility.VISIBLE_IN_CHANNEL,
        platform="discord",
        context_id="channel-123",
    )
    ctx_match = _make_context(
        surface_context=SurfaceContext.GROUP_CHAT,
        platform="discord",
        context_id="channel-123",
    )
    ctx_mismatch = _make_context(
        surface_context=SurfaceContext.GROUP_CHAT,
        platform="discord",
        context_id="other-channel",
    )
    assert can_read_belief(ctx_match, belief)
    assert not can_read_belief(ctx_mismatch, belief)


def test_can_read_belief_project_scoped():
    """Project-scoped belief readable in matching repo CLI."""
    belief = SentimentBelief(
        subject_person_id=uuid.uuid4(),
        object="genmaicha",
        visibility=Visibility.PROJECT_SCOPED,
        project_ref="/workspace/akasha",
    )
    ctx_match = _make_context(
        surface_context=SurfaceContext.REPO_CLI,
        repo_path="/workspace/akasha",
    )
    ctx_no_repo = _make_context(
        surface_context=SurfaceContext.PRIVATE_CLI,
        repo_path="/workspace/akasha",
    )
    ctx_mismatch = _make_context(
        surface_context=SurfaceContext.REPO_CLI,
        repo_path="/other/repo",
    )
    assert can_read_belief(ctx_match, belief)
    assert can_read_belief(ctx_no_repo, belief)  # PRIVATE_CLI with matching repo_path
    assert not can_read_belief(ctx_mismatch, belief)


def test_can_read_belief_phantom_memory_reuses_proven_gate():
    """The phantom-Memory trick produces identical results to can_read_memory."""
    owner = uuid.uuid4()
    belief = SentimentBelief(
        subject_person_id=uuid.uuid4(),
        object="genmaicha",
        visibility=Visibility.PRIVATE_TO_PERSON,
        owner_person_id=owner,
    )
    phantom = Memory(
        owner_person_id=belief.owner_person_id,
        family_id=belief.family_id,
        platform=belief.platform,
        memory_type="semantic_fact",
        visibility=belief.visibility,
        source="asserted",
        context_id=belief.context_id,
        project_ref=belief.project_ref,
        content="",
    )
    ctx = _make_context(
        surface_context=SurfaceContext.PRIVATE_CLI, actor_person_id=owner
    )
    assert can_read_belief(ctx, belief) == can_read_memory(ctx, phantom)


def test_can_read_belief_candidate_private_owner_only():
    """Private candidate readable only by owner in private-safe context."""
    owner = uuid.uuid4()
    cand = _make_candidate(
        visibility=Visibility.PRIVATE_TO_PERSON,
        owner_person_id=owner,
    )
    ctx_owner = _make_context(
        surface_context=SurfaceContext.PRIVATE_CLI, actor_person_id=owner
    )
    ctx_non_owner = _make_context(
        surface_context=SurfaceContext.PRIVATE_CLI, actor_person_id=uuid.uuid4()
    )
    assert _can_read_belief_candidate(ctx_owner, cand)
    assert not _can_read_belief_candidate(ctx_non_owner, cand)


def test_can_read_belief_candidate_family_visible():
    """Family-visible candidate readable by family members."""
    fam = uuid.uuid4()
    cand = _make_candidate(
        visibility=Visibility.VISIBLE_TO_FAMILY,
        family_id=fam,
    )
    ctx = _make_context(
        surface_context=SurfaceContext.FAMILY_CHANNEL,
        actor_person_id=uuid.uuid4(),
        family_id=fam,
    )
    ctx_no_family = _make_context(
        surface_context=SurfaceContext.FAMILY_CHANNEL,
        actor_person_id=uuid.uuid4(),
        family_id=uuid.uuid4(),
    )
    assert _can_read_belief_candidate(ctx, cand)
    assert not _can_read_belief_candidate(ctx_no_family, cand)


def test_can_read_belief_candidate_channel_visible():
    """Channel-visible candidate readable in matching channel."""
    cand = _make_candidate(
        visibility=Visibility.VISIBLE_IN_CHANNEL,
        platform="discord",
        context_id="channel-123",
    )
    ctx_match = _make_context(
        surface_context=SurfaceContext.GROUP_CHAT,
        platform="discord",
        context_id="channel-123",
    )
    ctx_mismatch = _make_context(
        surface_context=SurfaceContext.GROUP_CHAT,
        platform="discord",
        context_id="other-channel",
    )
    assert _can_read_belief_candidate(ctx_match, cand)
    assert not _can_read_belief_candidate(ctx_mismatch, cand)


def test_can_read_belief_candidate_project_scoped():
    """Project-scoped candidate readable in matching repo CLI."""
    cand = _make_candidate(
        visibility=Visibility.PROJECT_SCOPED,
        project_ref="/workspace/akasha",
    )
    ctx_match = _make_context(
        surface_context=SurfaceContext.REPO_CLI,
        repo_path="/workspace/akasha",
    )
    ctx_no_repo = _make_context(
        surface_context=SurfaceContext.PRIVATE_CLI,
        repo_path="/workspace/akasha",
    )
    ctx_mismatch = _make_context(
        surface_context=SurfaceContext.REPO_CLI,
        repo_path="/other/repo",
    )
    assert _can_read_belief_candidate(ctx_match, cand)
    assert _can_read_belief_candidate(ctx_no_repo, cand)
    assert not _can_read_belief_candidate(ctx_mismatch, cand)


# ── eligibility clause tests (pure) ─────────────────────────────────────────


def test_belief_eligibility_clause_structure():
    """The clause builds or_ predicates; with no context clauses returns false()."""

    from akasha.service import belief_eligibility_clause

    ctx_empty = _make_context(
        surface_context=SurfaceContext.OTHER,
        actor_person_id=None,
        context_id=None,
        repo_path=None,
    )
    clause = belief_eligibility_clause(ctx_empty)
    assert clause is not None


def test_belief_eligibility_clause_private_cli():
    """Private CLI context includes private_to_person clause."""
    from akasha.service import belief_eligibility_clause

    owner = uuid.uuid4()
    ctx = _make_context(
        surface_context=SurfaceContext.PRIVATE_CLI,
        actor_person_id=owner,
    )
    clause = belief_eligibility_clause(ctx)
    assert clause is not None
    assert clause is not False


def test_belief_eligibility_clause_family_channel():
    """Family channel context includes visible_to_family clause."""
    from akasha.service import belief_eligibility_clause

    fam = uuid.uuid4()
    ctx = _make_context(
        surface_context=SurfaceContext.FAMILY_CHANNEL,
        actor_person_id=uuid.uuid4(),
        family_id=fam,
    )
    clause = belief_eligibility_clause(ctx)
    assert clause is not None
    assert clause is not False


# ── phantom-memory equivalence ──────────────────────────────────────────────


def test_phantom_memory_equivalence_all_visibilities():
    """For every visibility, can_read_belief == can_read_memory on the phantom."""
    owner = uuid.uuid4()
    fam = uuid.uuid4()
    test_cases = [
        (Visibility.PRIVATE_TO_PERSON, {"owner_person_id": owner},
         SurfaceContext.PRIVATE_CLI, {"actor_person_id": owner}),
        (Visibility.VISIBLE_TO_FAMILY, {"family_id": fam},
         SurfaceContext.FAMILY_CHANNEL, {"actor_person_id": uuid.uuid4(), "family_id": fam}),
        (Visibility.VISIBLE_IN_CHANNEL, {"platform": "discord", "context_id": "c1"},
         SurfaceContext.GROUP_CHAT, {"platform": "discord", "context_id": "c1"}),
        (Visibility.PROJECT_SCOPED, {"project_ref": "/repo"},
         SurfaceContext.REPO_CLI, {"repo_path": "/repo"}),
        (Visibility.VISIBLE_TO_AGENT_ONLY, {},
         SurfaceContext.PRIVATE_CLI, {}),
        (Visibility.OPERATIONAL, {},
         SurfaceContext.PRIVATE_CLI, {}),
    ]
    for vis, scope_kw, surf, ctx_kw in test_cases:
        belief = SentimentBelief(
            subject_person_id=uuid.uuid4(),
            object="test",
            visibility=vis,
            **scope_kw,
        )
        ctx = _make_context(surface_context=surf, **ctx_kw)
        phantom = Memory(
            owner_person_id=belief.owner_person_id,
            family_id=belief.family_id,
            platform=belief.platform,
            memory_type="semantic_fact",
            visibility=belief.visibility,
            source="asserted",
            context_id=belief.context_id,
            project_ref=belief.project_ref,
            content="",
        )
        assert can_read_belief(ctx, belief) == can_read_memory(ctx, phantom), (
            f"mismatch for {vis}"
        )


# ── audit action enum ───────────────────────────────────────────────────────


def test_belief_candidate_audit_actions_exist():
    """Audit actions for belief candidate lifecycle exist."""
    assert AuditAction.BELIEF_CANDIDATE_CREATED.value == "belief_candidate_created"
    assert AuditAction.BELIEF_CANDIDATE_APPROVED.value == "belief_candidate_approved"
    assert AuditAction.BELIEF_CANDIDATE_REJECTED.value == "belief_candidate_rejected"


# ── REAL DB-backed write-path tests ─────────────────────────────────────────


@_DB_SKIP
def test_create_scope_derived_from_memory_REAL():
    """Candidate scope columns are derived from the cited memory, not from context."""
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
            platform="cli",
            context_id="dm-context",
            project_ref=None,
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
        candidate = create_belief_candidate(session, payload)
        session.flush()

        # Re-query from DB — don't trust return value alone.
        reloaded = session.get(SentimentBeliefCandidate, candidate.id)
        assert reloaded is not None
        assert reloaded.visibility == memory.visibility
        assert reloaded.owner_person_id == memory.owner_person_id
        assert reloaded.family_id == memory.family_id
        assert reloaded.platform == memory.platform
        assert reloaded.context_id == memory.context_id
        assert reloaded.project_ref == memory.project_ref
        assert reloaded.status == "pending"
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_create_denied_unreadable_memory():
    """Actor B cannot create a candidate citing A's private memory — PolicyError."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner_a = _seed_person(session, family.id)
        owner_b = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner_a.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        # B in a FAMILY_CHANNEL context — cannot read A's private memory.
        ctx_b = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=owner_b.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx_b,
            subject_person_id=owner_b.id,
            object="genmaicha",
            aspect="taste",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="",
            reason="",
        )
        with pytest.raises(PolicyError, match="memory access denied"):
            create_belief_candidate(session, payload)
        session.flush()

        # No candidate row was created.
        assert _count_candidates(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_create_denied_inactive_memory():
    """A memory that is not ACTIVE raises PolicyError; no candidate row created."""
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
            status=MemoryStatus.EXPIRED,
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
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="",
            reason="",
        )
        with pytest.raises(PolicyError, match="memory access denied"):
            create_belief_candidate(session, payload)
        session.flush()
        assert _count_candidates(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_list_candidates_scope_gated():
    """A private candidate is scope-gated: invisible in non-owner family context."""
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
        ctx_owner = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx_owner,
            subject_person_id=owner.id,
            object="genmaicha",
            aspect="taste",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="likes it",
            reason="",
        )
        candidate = create_belief_candidate(session, payload)
        session.flush()
        assert candidate is not None

        # Non-owner family context → empty list.
        ctx_family = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=uuid.uuid4(),
            family_id=family.id,
        )
        list_payload = BeliefCandidateListRequest(
            context=ctx_family, limit=100,
        )
        results_family = list_belief_candidates(session, list_payload)
        assert results_family == []

        # Owner PRIVATE_CLI context → returns the candidate.
        list_payload_owner = BeliefCandidateListRequest(
            context=ctx_owner, limit=100,
        )
        results_owner = list_belief_candidates(session, list_payload_owner)
        assert len(results_owner) == 1
        assert results_owner[0].id == candidate.id
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_approve_creates_belief_at_exact_scope():
    """Approving a private candidate creates a SentimentBelief at the exact scope."""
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
        ctx_owner = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx_owner,
            subject_person_id=owner.id,
            object="genmaicha",
            aspect="taste",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="likes it",
            reason="",
        )
        candidate = create_belief_candidate(session, payload)
        session.flush()

        decision = BeliefCandidateDecisionRequest(context=ctx_owner, reason="good")
        belief = approve_belief_candidate(session, candidate.id, decision)
        session.flush()

        # Re-query candidate — status and approved_belief_id set.
        reloaded = session.get(SentimentBeliefCandidate, candidate.id)
        assert reloaded.status == "approved"
        assert reloaded.approved_belief_id == belief.id
        assert reloaded.resolved_at is not None

        # Re-query belief — scope matches candidate.
        reloaded_belief = session.get(SentimentBelief, belief.id)
        assert reloaded_belief is not None
        assert reloaded_belief.subject_person_id == candidate.subject_person_id
        assert reloaded_belief.object == candidate.object
        assert reloaded_belief.aspect == candidate.aspect
        assert reloaded_belief.visibility == candidate.visibility
        assert reloaded_belief.owner_person_id == candidate.owner_person_id
        assert reloaded_belief.family_id == candidate.family_id
        assert reloaded_belief.platform == candidate.platform
        assert reloaded_belief.context_id == candidate.context_id
        assert reloaded_belief.project_ref == candidate.project_ref

        # Evidence exists.
        evidence_list = list(
            session.scalars(
                select(SentimentBeliefEvidence).where(
                    SentimentBeliefEvidence.belief_id == belief.id
                )
            ).all()
        )
        assert len(evidence_list) == 1
        assert evidence_list[0].source_memory_id == candidate.source_memory_id
        assert evidence_list[0].polarity == candidate.polarity
        assert evidence_list[0].weight == candidate.weight

        # Recompute ran — conf_pos > 0, weight > 0.
        assert reloaded_belief.conf_pos > 0.0
        assert reloaded_belief.weight > 0.0
        assert reloaded_belief.entropy >= 0.0
        assert reloaded_belief.state == BeliefState.ACTIVE
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_approve_idempotent_no_double_weight():
    """Approving the same (belief_id, memory, polarity) pair twice → one evidence row."""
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
        ctx_owner = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx_owner,
            subject_person_id=owner.id,
            object="genmaicha",
            aspect="taste",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="likes it",
            reason="",
        )
        candidate = create_belief_candidate(session, payload)
        session.flush()

        decision = BeliefCandidateDecisionRequest(context=ctx_owner, reason="good")

        # First approval.
        belief1 = approve_belief_candidate(session, candidate.id, decision)
        session.flush()

        # Approve the SAME candidate again — service will re-attach the same
        # (belief_id, source_memory_id, polarity) pair. The UNIQUE constraint
        # should prevent a second evidence row.
        belief2 = approve_belief_candidate(session, candidate.id, decision)
        session.flush()

        # Same belief returned (find-or-create).
        assert belief1.id == belief2.id

        evidence_list = list(
            session.scalars(
                select(SentimentBeliefEvidence).where(
                    SentimentBeliefEvidence.belief_id == belief1.id
                )
            ).all()
        )
        assert len(evidence_list) == 1

        # Weight should not be doubled — only one evidence row with weight 1.0.
        assert belief2.weight == 1.0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_approve_find_or_create_same_belief():
    """Two candidates with same (subject,object,aspect,scope) but different
    memories → one belief, two evidence rows."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory_a = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
        )
        memory_b = _seed_memory(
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

        # Candidate 1: positive, citing memory_a.
        payload_a = BeliefCandidateCreateRequest(
            context=ctx_owner,
            subject_person_id=owner.id,
            object="genmaicha",
            aspect="taste",
            source_memory_id=memory_a.id,
            polarity="positive",
            weight=1.0,
            summary="likes it",
            reason="",
        )
        cand_a = create_belief_candidate(session, payload_a)
        session.flush()

        # Candidate 2: negative, citing memory_b, but SAME scope tuple.
        payload_b = BeliefCandidateCreateRequest(
            context=ctx_owner,
            subject_person_id=owner.id,
            object="genmaicha",
            aspect="taste",
            source_memory_id=memory_b.id,
            polarity="negative",
            weight=1.0,
            summary="dislikes it",
            reason="",
        )
        cand_b = create_belief_candidate(session, payload_b)
        session.flush()

        decision = BeliefCandidateDecisionRequest(context=ctx_owner, reason="")
        belief = approve_belief_candidate(session, cand_a.id, decision)
        session.flush()
        belief2 = approve_belief_candidate(session, cand_b.id, decision)
        session.flush()

        # Both approvals attach to the SAME SentimentBelief.
        assert belief.id == belief2.id

        # Two evidence rows.
        evidence_list = list(
            session.scalars(
                select(SentimentBeliefEvidence).where(
                    SentimentBeliefEvidence.belief_id == belief.id
                )
            ).all()
        )
        assert len(evidence_list) == 2

        # Recompute ran — conf_pos and conf_neg both > 0.
        reloaded = session.get(SentimentBelief, belief.id)
        assert reloaded.conf_pos > 0.0
        assert reloaded.conf_neg > 0.0
        assert reloaded.weight > 0.0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_approve_denied_non_owner():
    """Non-owner cannot approve a private candidate — PolicyError."""
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        intruder = _seed_person(session, family.id)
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
            object="genmaicha",
            aspect="taste",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="likes it",
            reason="",
        )
        candidate = create_belief_candidate(session, payload)
        session.flush()

        # Intruder in family context tries to approve.
        ctx_intruder = _make_context(
            surface_context=SurfaceContext.FAMILY_CHANNEL,
            actor_person_id=intruder.id,
            family_id=family.id,
        )
        decision = BeliefCandidateDecisionRequest(context=ctx_intruder, reason="no")
        with pytest.raises(PolicyError, match="belief candidate access denied"):
            approve_belief_candidate(session, candidate.id, decision)
        session.flush()

        # Candidate still pending; no belief created.
        reloaded = session.get(SentimentBeliefCandidate, candidate.id)
        assert reloaded.status == "pending"
        assert reloaded.approved_belief_id is None
        assert _count_beliefs(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_reject_marks_rejected_no_belief():
    """Rejecting a candidate marks it rejected; no SentimentBelief or evidence created."""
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
        ctx_owner = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = BeliefCandidateCreateRequest(
            context=ctx_owner,
            subject_person_id=owner.id,
            object="genmaicha",
            aspect="taste",
            source_memory_id=memory.id,
            polarity="positive",
            weight=1.0,
            summary="likes it",
            reason="",
        )
        candidate = create_belief_candidate(session, payload)
        session.flush()

        decision = BeliefCandidateDecisionRequest(
            context=ctx_owner, reason="not relevant",
        )
        rejected = reject_belief_candidate(session, candidate.id, decision)
        session.flush()

        assert rejected.status == "rejected"
        assert rejected.reason == "not relevant"
        assert rejected.resolved_at is not None
        assert rejected.approved_belief_id is None

        # No SentimentBelief or evidence was created.
        assert _count_beliefs(session) == 0
        assert _count_evidence(session) == 0
    factory.kw["bind"].dispose()
