"""Tests for Feature C — deterministic reconciliation suggestion detector."""

import os
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine, select, text

from akasha.db import make_session_factory, session_scope
from akasha.enums import MemoryStatus, MemoryType, SourceKind, Visibility
from akasha.models import (
    Family,
    Memory,
    MemoryConflict,
    MemoryEntity,
    MemoryEntityMention,
    Person,
)
from akasha.reconciliation import detect_reconciliation_suggestions
from akasha.settings import Settings

_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)
pytestmark = _DB_SKIP

_NOW = datetime.now(UTC)


@pytest.fixture(autouse=True)
def _truncate():
    url = os.environ.get("AKASHA_TEST_DATABASE_URL")
    if not url:
        yield
        return
    eng = create_engine(url)
    with eng.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE memory_conflicts, memory_entity_mentions, memory_entities,"
                " memories, persons, families RESTART IDENTITY CASCADE"
            )
        )
    eng.dispose()
    yield


def _factory():
    return make_session_factory(Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"]))


def _seed_family_person(session):
    fam = Family(display_name="Recon Detect Fam")
    session.add(fam)
    session.flush()
    p = Person(display_name="Recon Detect Person", family_id=fam.id)
    session.add(p)
    session.flush()
    return fam, p


def _seed_memory(
    session, *, owner_id, family_id=None, visibility=Visibility.PRIVATE_TO_PERSON,
    valence=None, valid_until=None, content="c",
):
    m = Memory(
        owner_person_id=owner_id,
        family_id=family_id,
        platform="cli",
        memory_type=MemoryType.SEMANTIC_FACT,
        status=MemoryStatus.ACTIVE,
        visibility=visibility,
        source=SourceKind.ASSERTED,
        content=content,
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
        valence=valence,
        valid_until=valid_until,
    )
    session.add(m)
    session.flush()
    return m


def _seed_entity(session, name="tea"):
    e = MemoryEntity(entity_type="thing", canonical_name=name)
    session.add(e)
    session.flush()
    return e


def _mention(session, entity_id, memory_id):
    session.add(MemoryEntityMention(entity_id=entity_id, memory_id=memory_id))
    session.flush()


def _conflict_count(session):
    return len(list(session.scalars(select(MemoryConflict)).all()))


def test_positive_opposite_valence_shared_entity_creates_one_conflict():
    with session_scope(_factory()) as session:
        _fam, p = _seed_family_person(session)
        m1 = _seed_memory(session, owner_id=p.id, valence=0.8)
        m2 = _seed_memory(session, owner_id=p.id, valence=-0.8)
        e = _seed_entity(session)
        _mention(session, e.id, m1.id)
        _mention(session, e.id, m2.id)

        n = detect_reconciliation_suggestions(session, limit=10)
        assert n == 1
        conflicts = list(session.scalars(select(MemoryConflict)).all())
        assert len(conflicts) == 1
        lo, hi = sorted([m1.id, m2.id])
        assert conflicts[0].memory_id == lo
        assert conflicts[0].conflicts_with_memory_id == hi
        assert conflicts[0].status == "open"


def test_idempotent_second_run_creates_zero():
    with session_scope(_factory()) as session:
        _fam, p = _seed_family_person(session)
        m1 = _seed_memory(session, owner_id=p.id, valence=0.8)
        m2 = _seed_memory(session, owner_id=p.id, valence=-0.8)
        e = _seed_entity(session)
        _mention(session, e.id, m1.id)
        _mention(session, e.id, m2.id)

        assert detect_reconciliation_suggestions(session, limit=10) == 1
        assert detect_reconciliation_suggestions(session, limit=10) == 0
        assert _conflict_count(session) == 1


def test_same_sign_not_flagged():
    with session_scope(_factory()) as session:
        _fam, p = _seed_family_person(session)
        m1 = _seed_memory(session, owner_id=p.id, valence=0.8)
        m2 = _seed_memory(session, owner_id=p.id, valence=0.6)
        e = _seed_entity(session)
        _mention(session, e.id, m1.id)
        _mention(session, e.id, m2.id)

        assert detect_reconciliation_suggestions(session, limit=10) == 0
        assert _conflict_count(session) == 0


def test_no_shared_entity_not_flagged():
    with session_scope(_factory()) as session:
        _fam, p = _seed_family_person(session)
        m1 = _seed_memory(session, owner_id=p.id, valence=0.8)
        m2 = _seed_memory(session, owner_id=p.id, valence=-0.8)
        e1 = _seed_entity(session, "tea")
        e2 = _seed_entity(session, "coffee")
        _mention(session, e1.id, m1.id)
        _mention(session, e2.id, m2.id)

        assert detect_reconciliation_suggestions(session, limit=10) == 0
        assert _conflict_count(session) == 0


def test_cross_scope_not_flagged():
    """Opposite valence + shared entity but DIFFERENT scope (distinct owners) → 0."""
    with session_scope(_factory()) as session:
        fam, p1 = _seed_family_person(session)
        p2 = Person(display_name="Other", family_id=fam.id)
        session.add(p2)
        session.flush()
        m1 = _seed_memory(session, owner_id=p1.id, valence=0.8)
        m2 = _seed_memory(session, owner_id=p2.id, valence=-0.8)
        e = _seed_entity(session)
        _mention(session, e.id, m1.id)
        _mention(session, e.id, m2.id)

        assert detect_reconciliation_suggestions(session, limit=10) == 0
        assert _conflict_count(session) == 0


def test_non_current_excluded():
    """One memory past its valid_until → not current → pair not flagged."""
    with session_scope(_factory()) as session:
        _fam, p = _seed_family_person(session)
        m1 = _seed_memory(session, owner_id=p.id, valence=0.8)
        m2 = _seed_memory(
            session, owner_id=p.id, valence=-0.8, valid_until=_NOW - timedelta(days=1)
        )
        e = _seed_entity(session)
        _mention(session, e.id, m1.id)
        _mention(session, e.id, m2.id)

        assert detect_reconciliation_suggestions(session, limit=10) == 0
        assert _conflict_count(session) == 0


def test_preexisting_conflict_opposite_ordering_skipped():
    with session_scope(_factory()) as session:
        _fam, p = _seed_family_person(session)
        m1 = _seed_memory(session, owner_id=p.id, valence=0.8)
        m2 = _seed_memory(session, owner_id=p.id, valence=-0.8)
        e = _seed_entity(session)
        _mention(session, e.id, m1.id)
        _mention(session, e.id, m2.id)
        lo, hi = sorted([m1.id, m2.id])
        # Seed the conflict in the OPPOSITE (hi, lo) ordering.
        session.add(
            MemoryConflict(memory_id=hi, conflicts_with_memory_id=lo, status="open")
        )
        session.flush()

        assert detect_reconciliation_suggestions(session, limit=10) == 0
        assert _conflict_count(session) == 1  # only the pre-existing one
