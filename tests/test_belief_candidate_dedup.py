"""Tests for belief-candidate dedup constraint (Build Item #3).

Migration 0011 pre-flight dedupe + partial unique expression index, then
idempotent-create in all three insert paths with rejected-suppression for
automated paths.
"""
import os
from uuid import uuid4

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
    Memory,
    Person,
    SentimentBeliefCandidate,
    SentimentBeliefEvidence,
)
from akasha.schemas import (
    BeliefCandidateCreateRequest,
    ContextEnvelope,
)
from akasha.service import (
    create_belief_candidate,
    extract_beliefs_from_memory,
)
from akasha.settings import Settings

# ── skipif marker ──
_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)


# ── helpers ──────────────────────────────────────────────────────────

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
        memory_type=MemoryType.SEMANTIC_FACT,
        status=status,
        visibility=visibility,
        source=SourceKind.ASSERTED,
        context_id=context_id,
        project_ref=project_ref,
        content="test memory for dedup tests",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
    )


def _make_candidate(
    subject_person_id=None,
    object="green tea",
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


# ── DB harness ──────────────────────────────────────────────────────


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
            " sentiment_belief, memories, persons"
            " RESTART IDENTITY CASCADE"
        ))
    eng.dispose()
    yield


def _make_settings():
    return Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])


def _seed_person(session, family_id=None) -> Person:
    person = Person(display_name="Dedup Test Person", family_id=family_id)
    session.add(person)
    session.flush()
    return person


def _seed_memory(session, owner_person_id=None, family_id=None,
                 visibility=Visibility.PRIVATE_TO_PERSON,
                 status=MemoryStatus.ACTIVE, platform="cli",
                 context_id=None, project_ref=None):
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
        content="test memory for dedup tests",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
    )
    session.add(memory)
    session.flush()
    return memory


def _count_candidates(session) -> int:
    return len(list(session.scalars(select(SentimentBeliefCandidate.id))))


def _count_evidence(session) -> int:
    return len(list(session.scalars(select(SentimentBeliefEvidence.id))))


# ── Migration pre-flight dedupe tests ────────────────────────────────


@_DB_SKIP
def test_migration_dedupes_pending_approved_only():
    """Seed pending/approved/rejected duplicates; migration collapses pending/approved
    duplicates and leaves rejected untouched."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    # The unique index already exists on the test DB (migration 0011 applied).
    # To exercise the migration's PRE-FLIGHT dedupe on pre-existing duplicates
    # we must drop it, seed dupes, then re-run the migration SQL (which the
    # eng.begin() block below recreates unconditionally).
    url = os.environ["AKASHA_TEST_DATABASE_URL"]
    eng = create_engine(url)
    with eng.begin() as conn:
        conn.execute(text(
            "DROP INDEX IF EXISTS ux_sentiment_belief_candidate_norm"
        ))
    eng.dispose()

    with session_scope(factory) as session:
        person = _seed_person(session)
        memory = _seed_memory(session, owner_person_id=person.id)

        norm_key = dict(
            subject_person_id=person.id,
            source_memory_id=memory.id,
            object="  Green   TEA ",
            aspect="  taste  ",
            polarity=Polarity.POSITIVE.value,
        )

        # Insert 4 pending rows (dupes) + 2 approved + 1 rejected
        for _ in range(4):
            session.add(_make_candidate(status="pending", **norm_key))
        for _ in range(2):
            session.add(_make_candidate(status="approved", **norm_key))
        # Rejected — should survive
        c_rejected = _make_candidate(
            status="rejected", **norm_key,
        )
        session.add(c_rejected)
        session.flush()
        assert _count_candidates(session) == 7

        # Also seed a second group with different polarity to ensure
        # constraint isn't over-broad.
        norm_key2 = dict(
            subject_person_id=person.id,
            source_memory_id=memory.id,
            object="  Green   TEA ",
            aspect="  taste  ",
            polarity=Polarity.NEGATIVE.value,
        )
        for _ in range(3):
            session.add(_make_candidate(status="pending", **norm_key2))
        session.flush()
        assert _count_candidates(session) == 10

    # Apply the REAL migration 0011 SQL (pre-flight dedupe + recreate index).
    mig_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "migrations", "0011_belief_candidate_dedup.sql",
    )
    with open(mig_path) as fh:
        mig_sql = fh.read()
    eng = create_engine(url)
    with eng.begin() as conn:
        conn.execute(text(mig_sql))
    eng.dispose()

    # Re-query: should have 1 row per norm key for pending+approved (2 groups = 2 rows)
    # + 1 rejected row = 3 total
    with session_scope(factory) as session:
        remaining = _count_candidates(session)
        # Group 1 (pos): 4 pending + 2 approved → 1 (approved kept)
        # Group 2 (neg): 3 pending → 1 (earliest pending kept)
        # Rejected: 1 (untouched)
        assert remaining == 3, f"expected 3, got {remaining}"

        # Verify the surviving pending/approved positive row is the approved one
        # (the rejected row is ALSO positive-polarity and survives untouched).
        pos_rows = session.execute(
            select(SentimentBeliefCandidate).where(
                SentimentBeliefCandidate.polarity == Polarity.POSITIVE.value,
                SentimentBeliefCandidate.source_memory_id == memory.id,
                SentimentBeliefCandidate.status.in_(["pending", "approved"]),
            )
        ).scalars().all()
        assert len(pos_rows) == 1
        assert pos_rows[0].status == "approved"

        # Verify the surviving negative row is pending
        neg_rows = session.execute(
            select(SentimentBeliefCandidate).where(
                SentimentBeliefCandidate.polarity == Polarity.NEGATIVE.value,
                SentimentBeliefCandidate.source_memory_id == memory.id,
            )
        ).scalars().all()
        assert len(neg_rows) == 1
        assert neg_rows[0].status == "pending"

        # Verify rejected row survived
        rej_rows = session.execute(
            select(SentimentBeliefCandidate).where(
                SentimentBeliefCandidate.status == "rejected",
                SentimentBeliefCandidate.source_memory_id == memory.id,
            )
        ).scalars().all()
        assert len(rej_rows) == 1
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_create_belief_candidate_idempotent():
    """create_belief_candidate twice with same normalized key (both pending)
    → one row, second returns existing (same id)."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        memory = _seed_memory(session, owner_person_id=person.id)

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        payload = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=person.id,
            object="green tea",
            aspect="taste",
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE.value,
            weight=1.0,
            summary="likes it",
            reason="test",
            object_type="thing",
        )

        # First create → returns new candidate
        first = create_belief_candidate(session, payload)
        first_id = first.id
        assert first.status == "pending"
        assert _count_candidates(session) == 1

        # Second create with same normalized key → returns existing
        second = create_belief_candidate(session, payload)
        assert second.id == first_id
        assert second.status == "pending"
        assert _count_candidates(session) == 1  # no new row

        # Session is still usable
        memory2 = _seed_memory(session, owner_person_id=person.id)
        payload2 = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=person.id,
            object="different tea",
            aspect="aroma",
            source_memory_id=memory2.id,
            polarity=Polarity.NEUTRAL.value,
            weight=1.0,
            summary="ok",
            reason="test",
            object_type="thing",
        )
        third = create_belief_candidate(session, payload2)
        assert third.id != first_id
        assert _count_candidates(session) == 2
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_normalization_parity_db_level():
    """'  Green   TEA ' vs 'green tea' dedupe at DB level via the expression
    index — create the second directly and assert IntegrityError is absorbed."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        memory = _seed_memory(session, owner_person_id=person.id)

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        # First create with whitespace-heavy object
        payload1 = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=person.id,
            object="  Green   TEA ",
            aspect="taste",
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE.value,
            weight=1.0,
            summary="likes it",
            reason="test",
            object_type="thing",
        )
        first = create_belief_candidate(session, payload1)
        assert _count_candidates(session) == 1

        # Second with normalized-equal object — should dedupe
        payload2 = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=person.id,
            object="green tea",
            aspect="taste",
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE.value,
            weight=1.0,
            summary="also likes it",
            reason="test",
            object_type="thing",
        )
        second = create_belief_candidate(session, payload2)
        assert second.id == first.id  # same row
        assert _count_candidates(session) == 1

        # Tab/newline edges must ALSO dedupe. The drift only bites when the
        # STORED row has tab/newline edges (its index key differs), so store a
        # tab-padded row FIRST on a fresh memory, then dedup a clean insert.
        # Non-vacuous: with btrim-only (btrim doesn't trim tabs), the stored key
        # keeps an edge space and the clean insert would NOT collide → 2 rows.
        memory2 = _seed_memory(session, owner_person_id=person.id)
        stored_tab = create_belief_candidate(session, BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=person.id,
            object="\tGREEN\ttea\n",
            aspect="taste",
            source_memory_id=memory2.id,
            polarity=Polarity.POSITIVE.value,
            weight=1.0,
            summary="tab-padded (stored first)",
            reason="test",
            object_type="thing",
        ))
        clean = create_belief_candidate(session, BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=person.id,
            object="green tea",
            aspect="taste",
            source_memory_id=memory2.id,
            polarity=Polarity.POSITIVE.value,
            weight=1.0,
            summary="clean",
            reason="test",
            object_type="thing",
        ))
        assert clean.id == stored_tab.id  # deduped against the tab-padded row
        # memory1 group (1) + memory2 group (1) = 2 total
        assert _count_candidates(session) == 2
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_blank_aspect_normalized_to_none():
    """Blank aspect '' stored as NULL; aspect='' and aspect=None dedupe together."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        memory = _seed_memory(session, owner_person_id=person.id)

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        # Create with blank aspect (should normalize to None)
        payload1 = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=person.id,
            object="green tea",
            aspect="  ",
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE.value,
            weight=1.0,
            summary="likes it",
            reason="test",
            object_type="thing",
        )
        first = create_belief_candidate(session, payload1)
        first_id = first.id

        # Verify aspect stored as None
        stored = session.get(SentimentBeliefCandidate, first_id)
        assert stored.aspect is None

        # Create with aspect=None explicitly
        payload2 = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=person.id,
            object="green tea",
            aspect=None,
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE.value,
            weight=1.0,
            summary="likes it too",
            reason="test",
            object_type="thing",
        )
        second = create_belief_candidate(session, payload2)
        assert second.id == first_id  # same row
        assert _count_candidates(session) == 1
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_existing_rejected_allows_human_create():
    """Existing REJECTED row: human create_belief_candidate PROCEEDS
    (new pending row coexists with rejected)."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        memory = _seed_memory(session, owner_person_id=person.id)

        # Seed a rejected candidate
        rejected = _make_candidate(
            subject_person_id=person.id,
            object="green tea",
            aspect="taste",
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE.value,
            status="rejected",
        )
        session.add(rejected)
        session.flush()
        assert _count_candidates(session) == 1

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        # Human create with same normalized key — should create fresh pending
        payload = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=person.id,
            object="green tea",
            aspect="taste",
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE.value,
            weight=1.0,
            summary="re-assertion",
            reason="test",
            object_type="thing",
        )
        fresh = create_belief_candidate(session, payload)
        assert fresh.status == "pending"
        assert fresh.id != rejected.id
        # Both rows coexist
        assert _count_candidates(session) == 2
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_different_key_produces_separate_rows():
    """Different source_memory_id / polarity / subject_person_id
    → separate rows (constraint not over-broad)."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        memory1 = _seed_memory(session, owner_person_id=person.id)
        memory2 = _seed_memory(session, owner_person_id=person.id)

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        # Same normalized key but different source_memory_id → separate rows
        p1 = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=person.id,
            object="green tea",
            aspect="taste",
            source_memory_id=memory1.id,
            polarity=Polarity.POSITIVE.value,
            weight=1.0,
            summary="from mem1",
            reason="test",
            object_type="thing",
        )
        p2 = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=person.id,
            object="green tea",
            aspect="taste",
            source_memory_id=memory2.id,
            polarity=Polarity.POSITIVE.value,
            weight=1.0,
            summary="from mem2",
            reason="test",
            object_type="thing",
        )
        c1 = create_belief_candidate(session, p1)
        c2 = create_belief_candidate(session, p2)
        assert c1.id != c2.id
        assert _count_candidates(session) == 2

        # Different polarity → separate rows
        p3 = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=person.id,
            object="green tea",
            aspect="taste",
            source_memory_id=memory1.id,
            polarity=Polarity.NEGATIVE.value,
            weight=1.0,
            summary="neg",
            reason="test",
            object_type="thing",
        )
        c3 = create_belief_candidate(session, p3)
        assert c3.id != c1.id
        assert _count_candidates(session) == 3
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_concurrent_duplicate_absorbed():
    """Simulate concurrent-duplicate: within one session insert two normalized-equal
    pending candidates via direct add+flush → second absorbed, one row, session usable."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        memory = _seed_memory(session, owner_person_id=person.id)

        # First candidate — direct add
        c1 = _make_candidate(
            subject_person_id=person.id,
            object="green tea",
            aspect="taste",
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE.value,
        )
        session.add(c1)
        session.flush()
        assert _count_candidates(session) == 1

        # Second candidate — same normalized key, direct add.
        # This would hit the unique index; the service path wraps in IntegrityError,
        # but here we test the direct SQL fails (proving the index exists).
        from sqlalchemy.exc import IntegrityError as SAIntegrityError

        c2 = _make_candidate(
            subject_person_id=person.id,
            object="  green   tea ",  # different raw text but normalized-equal
            aspect="taste",
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE.value,
        )
        sp = session.begin_nested()
        session.add(c2)
        with pytest.raises(SAIntegrityError):
            session.flush()
        sp.rollback()  # roll back only the savepoint; seeded rows survive

        # Count still 1
        assert _count_candidates(session) == 1

        # Session still usable — do a follow-up query
        remaining = session.execute(select(SentimentBeliefCandidate.id)).scalars().all()
        assert len(list(remaining)) == 1
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_index_exists_and_blocks_direct_duplicate():
    """Assert the index exists AND a direct SQL duplicate INSERT raises."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        memory = _seed_memory(session, owner_person_id=person.id)

        # Verify index exists
        result = session.execute(text("""
            SELECT 1 FROM pg_indexes
            WHERE indexname = 'ux_sentiment_belief_candidate_norm'
        """))
        assert result.scalar_one_or_none() is not None, "index not found"

        # Insert one row
        c1 = _make_candidate(
            subject_person_id=person.id,
            object="green tea",
            aspect="taste",
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE.value,
        )
        session.add(c1)
        session.flush()

        # Direct SQL duplicate INSERT (same normalized key, raw SQL). The raw
        # execute fires the IntegrityError immediately (not at flush); wrap it
        # in a savepoint so the seeded rows and the session survive.
        from sqlalchemy.exc import IntegrityError as SAIntegrityError

        sp = session.begin_nested()
        with pytest.raises(SAIntegrityError):
            session.execute(text("""
                INSERT INTO sentiment_belief_candidate
                    (id, subject_person_id, object, aspect, source_memory_id,
                     polarity, weight, visibility, owner_person_id, status)
                VALUES (
                    :id, :spid, '  GREEN   tea ', '  taste  ', :smid, 'positive',
                     1.0, 'private_to_person', :spid, 'pending'
                )
            """), {
                "id": uuid4(),
                "spid": person.id,
                "smid": memory.id,
            })
        sp.rollback()

        # Session still usable; original row intact.
        assert _count_candidates(session) == 1
    factory.kw["bind"].dispose()


def _mock_extractor_fn(content: str):
    """Deterministic extractor: 'object|object_type|aspect|polarity' per line."""
    from akasha.belief_extract import ExtractedSentiment
    out = []
    for line in content.strip().splitlines():
        parts = line.split("|")
        if len(parts) >= 4:
            out.append(ExtractedSentiment(
                object=parts[0],
                object_type=parts[1],
                aspect=parts[2] if parts[2] != "None" else None,
                polarity=parts[3],
            ))
    return out


@_DB_SKIP
def test_automated_path_suppressed_by_rejected():
    """Automated path (extract_beliefs_from_memory): an existing REJECTED row for
    the normalized key → skip (no re-nag), unlike the human path which proceeds."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        memory = _seed_memory(session, owner_person_id=person.id)
        memory.content = "green tea|thing|taste|positive"
        session.flush()

        # Seed a rejected candidate for the same normalized key.
        rejected = _make_candidate(
            subject_person_id=person.id,
            object="  Green   TEA ",
            aspect="taste",
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE.value,
            owner_person_id=person.id,
            status="rejected",
        )
        session.add(rejected)
        session.flush()
        assert _count_candidates(session) == 1

        # Automated path must SKIP (rejected-suppression) — no new candidate.
        results = extract_beliefs_from_memory(
            session, memory, settings=settings, extractor=_mock_extractor_fn,
        )
        assert results == []
        assert _count_candidates(session) == 1  # still just the rejected row
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_create_belief_candidate_backward_compatible():
    """create_belief_candidate MUST remain backward-compatible for the non-duplicate
    case: returns the created candidate as today."""
    settings = _make_settings()
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        person = _seed_person(session)
        memory = _seed_memory(session, owner_person_id=person.id)

        ctx = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=person.id,
        )

        payload = BeliefCandidateCreateRequest(
            context=ctx,
            subject_person_id=person.id,
            object="unique tea",
            aspect="flavor",
            source_memory_id=memory.id,
            polarity=Polarity.POSITIVE.value,
            weight=1.0,
            summary="likes it",
            reason="test",
            object_type="thing",
        )
        candidate = create_belief_candidate(session, payload)
        assert candidate.status == "pending"
        assert candidate.object == "unique tea"
        assert candidate.aspect == "flavor"
        assert candidate.polarity == Polarity.POSITIVE.value
        assert candidate.summary == "likes it"
        assert candidate.reason == "test"
        assert candidate.weight == 1.0
    factory.kw["bind"].dispose()
