"""Tests for C2 STALE-aging belief catch-up recompute."""
from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text

from akasha.belief import BeliefParams, project_belief_as_of
from akasha.db import make_session_factory, session_scope
from akasha.enums import (
    BeliefState,
    Polarity,
    SourceKind,
    ValidTimeBasis,
    Visibility,
)
from akasha.models import (
    Family,
    Memory,
    MemoryStatus,
    MemoryType,
    Person,
    SentimentBelief,
    SentimentBeliefEvidence,
)
from akasha.service import belief_catchup_recompute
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
# For aging tests: evidence created_at must be OLDER than stale_after_days
_STALE_OLD = _NOW - timedelta(days=200)
_STALE_OLD2 = _NOW - timedelta(days=181)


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
    family = Family(display_name="Belief Catchup Aging Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id) -> Person:
    person = Person(display_name="Belief Catchup Aging Test Person", family_id=family_id)
    session.add(person)
    session.flush()
    return person


def _make_memory(person_id, *, content: str = "aging source memory") -> Memory:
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


def _project_belief_and_apply(belief, evidence_tuples, now):
    """Project and apply projection fields to a belief."""
    projection = project_belief_as_of(evidence_tuples, now, now=now)
    belief.conf_pos = projection.conf_pos
    belief.conf_neg = projection.conf_neg
    belief.conf_neu = projection.conf_neu
    belief.weight = projection.weight
    belief.entropy = projection.entropy
    belief.state = projection.state


def _seed_belief_with_evidence(
    session,
    *,
    updated_at: datetime,
    evidence_created_at: datetime,
    evidence_weight: float = 2.0,
    evidence_valid_from=None,
    evidence_valid_to=None,
    state_override: BeliefState | None = None,
    object_name: str = "genmaicha",
) -> SentimentBelief:
    family = _seed_family(session)
    person = _seed_person(session, family.id)

    evidence_tuples = [
        (Polarity.POSITIVE, evidence_weight, evidence_created_at,
         evidence_valid_from, evidence_valid_to)
    ]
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
        summary="aging catch-up belief",
        reason="seeded projection for aging test",
        created_at=updated_at,
        updated_at=updated_at,
    )
    _project_belief_and_apply(belief, evidence_tuples, updated_at)

    # Override state if caller wants STALE already
    if state_override is not None:
        belief.state = state_override

    session.add(belief)

    memory = _make_memory(person.id, content="aging source memory 0")
    evidence = SentimentBeliefEvidence(
        belief_id=belief.id,
        source_memory_id=memory.id,
        polarity=Polarity.POSITIVE,
        weight=evidence_weight,
        valid_from=evidence_valid_from,
        valid_to=evidence_valid_to,
        valid_time_basis=ValidTimeBasis.SOURCE_MEMORY_EVENT_DATE,
        created_at=evidence_created_at,
    )
    session.add_all([memory, evidence])
    session.flush()
    return belief


def _seed_belief_two_evidences(
    session,
    *,
    updated_at: datetime,
    ev1_created_at: datetime,
    ev1_weight: float,
    ev1_valid_to=None,
    ev2_created_at: datetime,
    ev2_weight: float,
    ev2_valid_from=None,
    ev2_valid_to=None,
    object_name: str = "genmaicha",
) -> SentimentBelief:
    """Seed a belief with TWO evidence rows for combined dedupe test."""
    family = _seed_family(session)
    person = _seed_person(session, family.id)

    evidence_tuples = [
        (Polarity.POSITIVE, ev1_weight, ev1_created_at,
         None, ev1_valid_to),
        (Polarity.POSITIVE, ev2_weight, ev2_created_at,
         ev2_valid_from, ev2_valid_to),
    ]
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
        summary="aging catch-up belief",
        reason="seeded projection for aging test",
        created_at=updated_at,
        updated_at=updated_at,
    )
    _project_belief_and_apply(belief, evidence_tuples, updated_at)
    session.add(belief)

    memory1 = _make_memory(person.id, content="aging source memory 1")
    evidence1 = SentimentBeliefEvidence(
        belief_id=belief.id,
        source_memory_id=memory1.id,
        polarity=Polarity.POSITIVE,
        weight=ev1_weight,
        valid_from=None,
        valid_to=ev1_valid_to,
        valid_time_basis=ValidTimeBasis.SOURCE_MEMORY_EVENT_DATE,
        created_at=ev1_created_at,
    )
    session.add_all([memory1, evidence1])

    memory2 = _make_memory(person.id, content="aging source memory 2")
    evidence2 = SentimentBeliefEvidence(
        belief_id=belief.id,
        source_memory_id=memory2.id,
        polarity=Polarity.POSITIVE,
        weight=ev2_weight,
        valid_from=ev2_valid_from,
        valid_to=ev2_valid_to,
        valid_time_basis=ValidTimeBasis.SOURCE_MEMORY_EVENT_DATE,
        created_at=ev2_created_at,
    )
    session.add_all([memory2, evidence2])
    session.flush()
    return belief


# ─────────────────────────────────────────────────────────────────────
# 1. STALE-AGING selected + recomputed
# ─────────────────────────────────────────────────────────────────────


@_DB_SKIP
def test_stale_aging_selects_and_recomputes_to_stale():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        belief = _seed_belief_with_evidence(
            session,
            updated_at=_OLD,
            evidence_created_at=_STALE_OLD,
            evidence_weight=2.0,
            state_override=BeliefState.ACTIVE,  # force ACTIVE despite old evidence
        )

        recomputed = belief_catchup_recompute(session, now=_NOW, limit=10)

        assert recomputed == [belief.id]
        session.refresh(belief)
        assert belief.state == BeliefState.STALE
        assert belief.updated_at == _NOW
    factory.kw["bind"].dispose()


# ─────────────────────────────────────────────────────────────────────
# 2. IDEMPOTENT: second run returns [] and updated_at unchanged
# ─────────────────────────────────────────────────────────────────────


@_DB_SKIP
def test_second_run_idempotent_after_aging_catchup():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        belief = _seed_belief_with_evidence(
            session,
            updated_at=_OLD,
            evidence_created_at=_STALE_OLD,
            evidence_weight=2.0,
            state_override=BeliefState.ACTIVE,  # force ACTIVE to detect drift
        )

        first = belief_catchup_recompute(session, now=_NOW, limit=10)
        assert first == [belief.id]
        session.refresh(belief)
        first_updated_at = belief.updated_at
        assert belief.state == BeliefState.STALE

        second = belief_catchup_recompute(session, now=_NOW, limit=10)
        assert second == []
        session.refresh(belief)
        assert belief.updated_at == first_updated_at
    factory.kw["bind"].dispose()


# ─────────────────────────────────────────────────────────────────────
# 3. BELOW min_weight NOT aging-selected
# ─────────────────────────────────────────────────────────────────────


@_DB_SKIP
def test_below_min_weight_not_selected():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        belief = _seed_belief_with_evidence(
            session,
            updated_at=_OLD,
            evidence_created_at=_STALE_OLD,
            evidence_weight=0.5,  # < min_weight 1.0
        )
        original_updated_at = belief.updated_at
        original_state = belief.state

        recomputed = belief_catchup_recompute(session, now=_NOW, limit=10)

        assert recomputed == []
        session.refresh(belief)
        assert belief.updated_at == original_updated_at
        assert belief.state == original_state
    factory.kw["bind"].dispose()


# ─────────────────────────────────────────────────────────────────────
# 4. ALREADY STALE not re-selected
# ─────────────────────────────────────────────────────────────────────


@_DB_SKIP
def test_already_stale_not_re_selected():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        belief = _seed_belief_with_evidence(
            session,
            updated_at=_OLD,
            evidence_created_at=_STALE_OLD,
            evidence_weight=2.0,
            state_override=BeliefState.STALE,
        )

        recomputed = belief_catchup_recompute(session, now=_NOW, limit=10)

        assert recomputed == []
        session.refresh(belief)
        # updated_at unchanged (already STALE, never entered recompute body)
        assert belief.updated_at == _OLD
    factory.kw["bind"].dispose()


# ─────────────────────────────────────────────────────────────────────
# 5. FRESH evidence not selected
# ─────────────────────────────────────────────────────────────────────


@_DB_SKIP
def test_fresh_evidence_not_selected():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        belief = _seed_belief_with_evidence(
            session,
            updated_at=_OLD,
            evidence_created_at=_NOW - timedelta(days=10),  # 10 days < 180
            evidence_weight=2.0,
        )
        original_updated_at = belief.updated_at

        recomputed = belief_catchup_recompute(session, now=_NOW, limit=10)

        assert recomputed == []
        session.refresh(belief)
        assert belief.updated_at == original_updated_at
    factory.kw["bind"].dispose()


# ─────────────────────────────────────────────────────────────────────
# 6. CEIL / fractional stale_after_days via params
# ─────────────────────────────────────────────────────────────────────


@_DB_SKIP
def test_fractional_stale_after_days_via_params():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        # Belief A: evidence at _NOW-181 days → ceil(180.5)=181 → selected
        belief_a = _seed_belief_with_evidence(
            session,
            updated_at=_OLD,
            evidence_created_at=_STALE_OLD2,  # 181 days old
            evidence_weight=2.0,
            object_name="genmaicha_a",
        )
        # Belief B: evidence at _NOW-180 days → 180 < 181 → NOT selected
        belief_b = _seed_belief_with_evidence(
            session,
            updated_at=_OLD,
            evidence_created_at=_NOW - timedelta(days=180),
            evidence_weight=2.0,
            object_name="genmaicha_b",
        )

        params = BeliefParams(stale_after_days=180.5, min_weight=1.0)
        recomputed = belief_catchup_recompute(session, now=_NOW, limit=10, params=params)

        assert belief_a.id in recomputed
        assert belief_b.id not in recomputed

        session.refresh(belief_a)
        assert belief_a.state == BeliefState.STALE
        assert belief_a.updated_at == _NOW

        session.refresh(belief_b)
        assert belief_b.state == BeliefState.ACTIVE
        assert belief_b.updated_at == _OLD
    factory.kw["bind"].dispose()


# ─────────────────────────────────────────────────────────────────────
# 7. OPEN-ONLY rollup: closed evidence excluded
# ─────────────────────────────────────────────────────────────────────


@_DB_SKIP
def test_closed_evidence_not_aging_selected():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        belief = _seed_belief_with_evidence(
            session,
            updated_at=_OLD,
            evidence_created_at=_STALE_OLD,
            evidence_weight=2.0,
            evidence_valid_to=_NOW - timedelta(days=100),  # CLOSED: valid_to <= now,
                                                           # and much older than updated_at
                                                           # so C1 temporal edge doesn't fire
        )
        original_updated_at = belief.updated_at

        recomputed = belief_catchup_recompute(session, now=_NOW, limit=10)

        assert recomputed == []
        session.refresh(belief)
        assert belief.updated_at == original_updated_at
    factory.kw["bind"].dispose()


# ─────────────────────────────────────────────────────────────────────
# 8. PARAMS threshold: stale_after_days=5.0 picks up 10-day-old evidence
# ─────────────────────────────────────────────────────────────────────


@_DB_SKIP
def test_params_threshold_selects_old_evidence():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        belief = _seed_belief_with_evidence(
            session,
            updated_at=_OLD,
            evidence_created_at=_NOW - timedelta(days=10),
            evidence_weight=2.0,
        )

        params = BeliefParams(stale_after_days=5.0, min_weight=1.0)
        recomputed = belief_catchup_recompute(session, now=_NOW, limit=10, params=params)

        assert recomputed == [belief.id]
        session.refresh(belief)
        assert belief.state == BeliefState.STALE
        assert belief.updated_at == _NOW
    factory.kw["bind"].dispose()


# ─────────────────────────────────────────────────────────────────────
# 9. COMBINED dedupe: temporal edge AND aging → exactly once
# ─────────────────────────────────────────────────────────────────────


@_DB_SKIP
def test_combined_temporal_and_aging_dedupe():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        # Seed a belief with TWO evidences:
        #   ev1: temporal edge — valid_to in (_OLD, _NOW] (closed at _EDGE)
        #   ev2: aging — old open evidence
        ev1_valid_to = _NOW - timedelta(hours=1)  # temporal edge: valid_to <= now
        belief = _seed_belief_two_evidences(
            session,
            updated_at=_OLD,
            ev1_created_at=_OLD,
            ev1_weight=1.5,
            ev1_valid_to=ev1_valid_to,
            ev2_created_at=_STALE_OLD,
            ev2_weight=2.0,
            ev2_valid_from=None,
            ev2_valid_to=None,
        )

        # Both C1 and C2 should flag this belief; must appear EXACTLY ONCE
        recomputed = belief_catchup_recompute(session, now=_NOW, limit=10)

        assert recomputed == [belief.id]
        session.refresh(belief)
        assert belief.state == BeliefState.STALE
        assert belief.updated_at == _NOW
    factory.kw["bind"].dispose()
