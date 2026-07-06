"""Tests for belief temporal-edge catch-up recompute."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select, text

from akasha.belief import BeliefProjection, project_belief_as_of
from akasha.db import make_session_factory, session_scope
from akasha.enums import (
    AuditAction,
    BeliefState,
    MemoryStatus,
    MemoryType,
    Polarity,
    SourceKind,
    ValidTimeBasis,
    Visibility,
)
from akasha.models import (
    Family,
    Memory,
    MemoryAuditLog,
    MemoryJob,
    Person,
    SentimentBelief,
    SentimentBeliefEvidence,
)
from akasha.service import _run_memory_job_handler, belief_catchup_recompute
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

_NOW = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
_OLD = _NOW - timedelta(days=2)
_EDGE = _NOW - timedelta(hours=1)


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


def _seed_family(session) -> Family:
    family = Family(display_name="Belief Catchup Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id) -> Person:
    person = Person(display_name="Belief Catchup Test Person", family_id=family_id)
    session.add(person)
    session.flush()
    return person


def _make_memory(person_id, *, content: str = "catch-up source memory") -> Memory:
    return Memory(
        id=uuid4(),
        owner_person_id=person_id,
        family_id=None,
        platform="cli",
        memory_type=MemoryType.SEMANTIC_FACT,
        status=MemoryStatus.ACTIVE,
        visibility=Visibility.PRIVATE_TO_PERSON,
        source=SourceKind.ASSERTED,
        content=content,
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
        created_at=_OLD,
        updated_at=_OLD,
    )


def _apply_projection(belief: SentimentBelief, projection: BeliefProjection) -> None:
    belief.conf_pos = projection.conf_pos
    belief.conf_neg = projection.conf_neg
    belief.conf_neu = projection.conf_neu
    belief.weight = projection.weight
    belief.entropy = projection.entropy
    belief.state = projection.state


def _assert_projection_matches(
    belief: SentimentBelief, projection: BeliefProjection
) -> None:
    assert belief.conf_pos == pytest.approx(projection.conf_pos)
    assert belief.conf_neg == pytest.approx(projection.conf_neg)
    assert belief.conf_neu == pytest.approx(projection.conf_neu)
    assert belief.weight == pytest.approx(projection.weight)
    assert belief.entropy == pytest.approx(projection.entropy)
    assert belief.state == projection.state


def _create_belief(
    session,
    *,
    updated_at: datetime,
    evidence_specs: list[dict],
    object_name: str = "genmaicha",
) -> tuple[SentimentBelief, list[tuple]]:
    family = _seed_family(session)
    person = _seed_person(session, family.id)
    evidence_tuples = [
        (
            spec["polarity"],
            spec["weight"],
            spec["created_at"],
            spec.get("valid_from"),
            spec.get("valid_to"),
        )
        for spec in evidence_specs
    ]
    stored_projection = project_belief_as_of(
        evidence_tuples,
        updated_at,
        now=updated_at,
    )
    belief = SentimentBelief(
        id=uuid4(),
        subject_person_id=person.id,
        object=object_name,
        aspect="taste",
        visibility=Visibility.PRIVATE_TO_PERSON,
        owner_person_id=person.id,
        family_id=None,
        platform="cli",
        object_type="thing",
        summary="catch-up belief",
        reason="seeded stale projection",
        created_at=updated_at,
        updated_at=updated_at,
    )
    _apply_projection(belief, stored_projection)
    session.add(belief)

    for index, spec in enumerate(evidence_specs):
        memory = _make_memory(person.id, content=f"catch-up source memory {index}")
        evidence = SentimentBeliefEvidence(
            belief_id=belief.id,
            source_memory_id=memory.id,
            polarity=spec["polarity"],
            weight=spec["weight"],
            valid_from=spec.get("valid_from"),
            valid_to=spec.get("valid_to"),
            valid_time_basis=ValidTimeBasis.SOURCE_MEMORY_EVENT_DATE,
            created_at=spec["created_at"],
        )
        session.add_all([memory, evidence])

    session.flush()
    return belief, evidence_tuples


@_DB_SKIP
def test_future_valid_from_now_passed_recomputes_to_include_evidence():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        belief, evidence = _create_belief(
            session,
            updated_at=_OLD,
            evidence_specs=[
                {
                    "polarity": Polarity.POSITIVE,
                    "weight": 2.0,
                    "created_at": _EDGE,
                    "valid_from": _EDGE,
                    "valid_to": None,
                }
            ],
        )
        old_updated_at = belief.updated_at
        assert belief.weight == 0.0
        assert belief.state == BeliefState.BELOW_THRESHOLD

        recomputed = belief_catchup_recompute(session, now=_NOW, limit=10)

        assert recomputed == [belief.id]
        session.refresh(belief)
        assert belief.updated_at == _NOW
        assert belief.updated_at > old_updated_at
        expected = project_belief_as_of(evidence, _NOW, now=_NOW)
        assert expected.weight == pytest.approx(2.0)
        _assert_projection_matches(belief, expected)
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_future_valid_to_now_passed_recomputes_to_exclude_evidence():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        belief, evidence = _create_belief(
            session,
            updated_at=_OLD,
            evidence_specs=[
                {
                    "polarity": Polarity.POSITIVE,
                    "weight": 2.0,
                    "created_at": _OLD,
                    "valid_from": None,
                    "valid_to": _EDGE,
                }
            ],
        )
        assert belief.weight == pytest.approx(2.0)

        recomputed = belief_catchup_recompute(session, now=_NOW, limit=10)

        assert recomputed == [belief.id]
        session.refresh(belief)
        assert belief.updated_at == _NOW
        expected = project_belief_as_of(evidence, _NOW, now=_NOW)
        assert expected.weight == 0.0
        _assert_projection_matches(belief, expected)
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_second_run_is_idempotent_after_edge_catchup():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        belief, _evidence = _create_belief(
            session,
            updated_at=_OLD,
            evidence_specs=[
                {
                    "polarity": Polarity.POSITIVE,
                    "weight": 1.5,
                    "created_at": _EDGE,
                    "valid_from": _EDGE,
                    "valid_to": None,
                }
            ],
        )

        assert belief_catchup_recompute(session, now=_NOW, limit=10) == [belief.id]
        session.refresh(belief)
        first_updated_at = belief.updated_at

        assert belief_catchup_recompute(session, now=_NOW, limit=10) == []
        session.refresh(belief)
        assert belief.updated_at == first_updated_at
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_clamped_empty_interval_recomputes_but_excludes_evidence():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        belief, evidence = _create_belief(
            session,
            updated_at=_OLD,
            evidence_specs=[
                {
                    "polarity": Polarity.POSITIVE,
                    "weight": 5.0,
                    "created_at": _EDGE,
                    "valid_from": _EDGE,
                    "valid_to": _EDGE,
                }
            ],
        )
        assert belief.weight == 0.0

        recomputed = belief_catchup_recompute(session, now=_NOW, limit=10)

        assert recomputed == [belief.id]
        session.refresh(belief)
        assert belief.updated_at == _NOW
        expected = project_belief_as_of(evidence, _NOW, now=_NOW)
        assert expected.weight == 0.0
        _assert_projection_matches(belief, expected)
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_no_stale_temporal_edge_is_not_recomputed():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        belief, _evidence = _create_belief(
            session,
            updated_at=_NOW,
            evidence_specs=[
                {
                    "polarity": Polarity.POSITIVE,
                    "weight": 1.0,
                    "created_at": _OLD,
                    "valid_from": _OLD,
                    "valid_to": None,
                },
                {
                    "polarity": Polarity.NEGATIVE,
                    "weight": 1.0,
                    "created_at": _OLD,
                    "valid_from": None,
                    "valid_to": _EDGE,
                },
            ],
        )
        original_updated_at = belief.updated_at
        original_weight = belief.weight

        assert belief_catchup_recompute(session, now=_NOW, limit=10) == []
        session.refresh(belief)
        assert belief.updated_at == original_updated_at
        assert belief.weight == original_weight
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_belief_catchup_job_handler_respects_disabled_flag(monkeypatch):
    monkeypatch.delenv("AKASHA_BELIEF_CATCHUP_ENABLED", raising=False)
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        belief, _evidence = _create_belief(
            session,
            updated_at=_OLD,
            evidence_specs=[
                {
                    "polarity": Polarity.POSITIVE,
                    "weight": 2.0,
                    "created_at": _EDGE,
                    "valid_from": _EDGE,
                    "valid_to": None,
                }
            ],
        )
        job = MemoryJob(
            job_type="belief.catchup_recompute",
            idempotency_key="belief.catchup_recompute:test",
            payload_json={"limit": 10},
            run_after=_NOW,
        )
        session.add(job)
        session.flush()
        original_updated_at = belief.updated_at

        _run_memory_job_handler(session, job)

        session.refresh(belief)
        assert belief.updated_at == original_updated_at
        assert belief.weight == 0.0

        monkeypatch.setenv("AKASHA_BELIEF_CATCHUP_ENABLED", "true")
        _run_memory_job_handler(session, job)

        session.refresh(belief)
        assert belief.updated_at > original_updated_at
        assert belief.weight == pytest.approx(2.0)
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_catchup_recompute_writes_audit_log():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        belief, _evidence = _create_belief(
            session,
            updated_at=_OLD,
            evidence_specs=[
                {
                    "polarity": Polarity.POSITIVE,
                    "weight": 1.0,
                    "created_at": _EDGE,
                    "valid_from": _EDGE,
                    "valid_to": None,
                }
            ],
        )

        assert belief_catchup_recompute(session, now=_NOW, limit=10) == [belief.id]

        audit = session.scalars(
            select(MemoryAuditLog).where(
                MemoryAuditLog.action == AuditAction.BELIEF_CATCHUP_RECOMPUTED.value
            )
        ).one()
        assert audit.memory_id is None
        assert audit.metadata_json["belief_id"] == str(belief.id)
        assert audit.metadata_json["as_of"] == _NOW.isoformat()
    factory.kw["bind"].dispose()
