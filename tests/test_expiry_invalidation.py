"""Tests for due-memory expiry invalidating belief evidence and Hindsight docs."""

from __future__ import annotations

import os
from datetime import timedelta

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
from akasha.hindsight import HindsightConfig
from akasha.models import (
    Family,
    Memory,
    MemoryJob,
    Person,
    SentimentBelief,
    SentimentBeliefCandidate,
    SentimentBeliefEvidence,
    now_utc,
)
from akasha.schemas import BeliefCandidateDecisionRequest, ContextEnvelope
from akasha.service import (
    _run_memory_job_handler,
    approve_belief_candidate,
    expire_due_memories,
)
from akasha.settings import Settings

_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)

_DB_TRUNCATE = text(
    "TRUNCATE memory_jobs, memory_audit_log, hindsight_sync,"
    " sentiment_belief_candidate, sentiment_belief_evidence,"
    " sentiment_belief, memories, persons, families RESTART IDENTITY CASCADE"
)


@pytest.fixture(autouse=True)
def _truncate_tables():
    url = os.environ.get("AKASHA_TEST_DATABASE_URL")
    if not url:
        yield
        return
    engine = create_engine(url)
    with engine.begin() as connection:
        connection.execute(_DB_TRUNCATE)
    engine.dispose()
    yield


def _make_settings() -> Settings:
    return Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])


def _make_context(person_id, family_id) -> ContextEnvelope:
    return ContextEnvelope(
        caller_agent=CallerAgent.CODEX,
        persona=Persona.CODEX_WORKER,
        platform="cli",
        platform_user_id=None,
        actor_person_id=person_id,
        family_id=family_id,
        surface_context=SurfaceContext.PRIVATE_CLI,
        context_id=None,
        purpose=Purpose.CHAT,
        repo_path=None,
    )


def _seed_family(session) -> Family:
    family = Family(display_name="Expiry Invalidation Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id) -> Person:
    person = Person(display_name="Expiry Invalidation Test Person", family_id=family_id)
    session.add(person)
    session.flush()
    return person


def _seed_memory(session, person_id, family_id, *, expires_delta: timedelta) -> Memory:
    memory = Memory(
        owner_person_id=person_id,
        family_id=None,
        platform="cli",
        memory_type=MemoryType.SEMANTIC_FACT,
        status=MemoryStatus.ACTIVE,
        visibility=Visibility.PRIVATE_TO_PERSON,
        source=SourceKind.ASSERTED,
        content="genmaicha tastes bright",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
        expires_at=now_utc() + expires_delta,
    )
    session.add(memory)
    session.flush()
    return memory


def _seed_candidate(session, memory_id, person_id) -> SentimentBeliefCandidate:
    candidate = SentimentBeliefCandidate(
        subject_person_id=person_id,
        object="genmaicha",
        aspect="taste",
        source_memory_id=memory_id,
        polarity=Polarity.POSITIVE,
        weight=1.0,
        visibility=Visibility.PRIVATE_TO_PERSON,
        owner_person_id=person_id,
        family_id=None,
        platform="cli",
        summary="likes it",
        reason="",
        status="pending",
    )
    session.add(candidate)
    session.flush()
    return candidate


def _create_belief_with_evidence(session, family, person, memory) -> SentimentBelief:
    candidate = _seed_candidate(session, memory.id, person.id)
    payload = BeliefCandidateDecisionRequest(
        context=_make_context(person.id, family.id),
        reason="approved",
    )
    belief = approve_belief_candidate(session, candidate.id, payload)
    session.flush()
    return belief


def _mark_memory_due(session, memory) -> None:
    memory.expires_at = now_utc() - timedelta(seconds=1)
    session.flush()


def _evidence_for_memory(session, memory_id) -> list[SentimentBeliefEvidence]:
    return list(
        session.scalars(
            select(SentimentBeliefEvidence).where(
                SentimentBeliefEvidence.source_memory_id == memory_id
            )
        )
    )


def _invalidate_jobs(session) -> list[MemoryJob]:
    return list(
        session.scalars(
            select(MemoryJob).where(MemoryJob.job_type == "hindsight.invalidate")
        )
    )


def _assert_belief_recomputed_without_evidence(session, belief) -> None:
    session.flush()
    session.expire(belief)
    session.refresh(belief)
    assert belief.weight == 0.0
    assert belief.state == BeliefState.BELOW_THRESHOLD
    assert abs(belief.conf_pos - 1 / 3) < 0.001
    assert abs(belief.conf_neg - 1 / 3) < 0.001
    assert abs(belief.conf_neu - 1 / 3) < 0.001


@_DB_SKIP
def test_expire_due_memories_removes_open_belief_evidence_and_recomputes():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        person = _seed_person(session, family.id)
        memory = _seed_memory(session, person.id, family.id, expires_delta=timedelta(days=1))
        belief = _create_belief_with_evidence(session, family, person, memory)
        evidence_id = _evidence_for_memory(session, memory.id)[0].id
        assert belief.weight > 0
        _mark_memory_due(session, memory)

        expired = expire_due_memories(session, limit=10)

        assert [row.id for row in expired] == [memory.id]
        assert memory.status == MemoryStatus.EXPIRED
        assert _evidence_for_memory(session, memory.id) == []
        assert session.get(SentimentBeliefEvidence, evidence_id) is None
        _assert_belief_recomputed_without_evidence(session, belief)
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_expire_due_memories_default_config_does_not_enqueue_hindsight_but_invalidates_beliefs():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        person = _seed_person(session, family.id)
        memory = _seed_memory(session, person.id, family.id, expires_delta=timedelta(days=1))
        belief = _create_belief_with_evidence(session, family, person, memory)
        assert _evidence_for_memory(session, memory.id)
        _mark_memory_due(session, memory)

        expire_due_memories(session, limit=10)

        assert memory.status == MemoryStatus.EXPIRED
        assert _evidence_for_memory(session, memory.id) == []
        _assert_belief_recomputed_without_evidence(session, belief)
        assert _invalidate_jobs(session) == []
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_expire_due_memories_enabled_hindsight_config_enqueues_invalidate_job():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        person = _seed_person(session, family.id)
        memory = _seed_memory(session, person.id, family.id, expires_delta=timedelta(days=1))
        belief = _create_belief_with_evidence(session, family, person, memory)
        _mark_memory_due(session, memory)

        expire_due_memories(
            session,
            limit=10,
            hindsight_config=HindsightConfig(enabled=True),
        )

        assert memory.status == MemoryStatus.EXPIRED
        assert _evidence_for_memory(session, memory.id) == []
        _assert_belief_recomputed_without_evidence(session, belief)
        jobs = _invalidate_jobs(session)
        assert len(jobs) == 1
        assert jobs[0].idempotency_key == f"hindsight.invalidate:{memory.id}"
        assert jobs[0].payload_json == {"memory_id": str(memory.id)}
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_memory_expire_due_job_handler_invalidates_belief_evidence():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        person = _seed_person(session, family.id)
        memory = _seed_memory(session, person.id, family.id, expires_delta=timedelta(days=1))
        belief = _create_belief_with_evidence(session, family, person, memory)
        _mark_memory_due(session, memory)
        job = MemoryJob(
            job_type="memory.expire_due",
            idempotency_key="memory.expire_due:test",
            payload_json={"limit": 10},
            run_after=now_utc(),
        )
        session.add(job)
        session.flush()

        _run_memory_job_handler(session, job)

        assert memory.status == MemoryStatus.EXPIRED
        assert _evidence_for_memory(session, memory.id) == []
        _assert_belief_recomputed_without_evidence(session, belief)
    factory.kw["bind"].dispose()
