"""Tests for Phase 2 — DB-level unique constraints for idempotency.

Covers:
1. memory_embeddings UNIQUE (memory_id, embedding_model_id)
2. memory_conflicts partial-open UNIQUE on unordered pair (LEAST/GREATEST)

All tests are DB-backed (_DB_SKIP). Uses raw SQLAlchemy ORM against the models;
no app logic paths are tested here.
"""

import os

import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import IntegrityError

from akasha.db import make_session_factory, session_scope
from akasha.enums import MemoryStatus, MemoryType, SourceKind, Visibility
from akasha.models import Family, Memory, MemoryConflict, MemoryEmbedding, Person
from akasha.settings import Settings

_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)
pytestmark = _DB_SKIP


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
                "TRUNCATE memory_embeddings, memory_conflicts,"
                " memories, persons, families RESTART IDENTITY CASCADE"
            )
        )
    eng.dispose()
    yield


def _factory():
    return make_session_factory(Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"]))


def _seed_family_person(session):
    fam = Family(display_name="P2 Constraint Test Fam")
    session.add(fam)
    session.flush()
    p = Person(display_name="P2 Constraint Test Person", family_id=fam.id)
    session.add(p)
    session.flush()
    return fam, p


def _seed_memory(session, *, owner_id, family_id=None):
    m = Memory(
        owner_person_id=owner_id,
        family_id=family_id,
        platform="cli",
        memory_type=MemoryType.SEMANTIC_FACT,
        status=MemoryStatus.ACTIVE,
        visibility=Visibility.PRIVATE_TO_PERSON,
        source=SourceKind.ASSERTED,
        content="p2 constraint test",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
    )
    session.add(m)
    session.flush()
    return m


# ---------------------------------------------------------------------------
# 1. memory_embeddings UNIQUE (memory_id, embedding_model_id)
# ---------------------------------------------------------------------------


@_DB_SKIP
def test_embeddings_unique_same_memory_same_model_raises():
    """Inserting a second MemoryEmbedding with same (M, m1) raises IntegrityError."""
    with session_scope(_factory()) as session:
        _fam, p = _seed_family_person(session)
        m = _seed_memory(session, owner_id=p.id)

        # First insert succeeds
        session.add(
            MemoryEmbedding(
                memory_id=m.id,
                embedding_model_id="m1",
                embedding=[1.0, 2.0, 3.0],
            )
        )
        session.flush()

        # Second insert with same (memory_id, embedding_model_id) must fail. Wrap in a
        # SAVEPOINT so the expected IntegrityError doesn't poison the outer transaction.
        with pytest.raises(IntegrityError), session.begin_nested():
            session.add(
                MemoryEmbedding(
                    memory_id=m.id,
                    embedding_model_id="m1",
                    embedding=[4.0, 5.0, 6.0],
                )
            )
            session.flush()


@_DB_SKIP
def test_embeddings_unique_same_memory_different_model_allowed():
    """Inserting embeddings with different model_ids for the same memory is OK."""
    with session_scope(_factory()) as session:
        _fam, p = _seed_family_person(session)
        m = _seed_memory(session, owner_id=p.id)

        session.add(
            MemoryEmbedding(
                memory_id=m.id,
                embedding_model_id="m1",
                embedding=[1.0, 2.0, 3.0],
            )
        )
        session.flush()

        # Different model_id for same memory is allowed
        session.add(
            MemoryEmbedding(
                memory_id=m.id,
                embedding_model_id="m2",
                embedding=[4.0, 5.0, 6.0],
            )
        )
        session.flush()

        rows = list(session.scalars(select(MemoryEmbedding)).all())
        assert len(rows) == 2


@_DB_SKIP
def test_embeddings_unique_different_memory_same_model_allowed():
    """Inserting embeddings for different memories with same model_id is OK."""
    with session_scope(_factory()) as session:
        _fam, p = _seed_family_person(session)
        m_a = _seed_memory(session, owner_id=p.id)
        m_b = _seed_memory(session, owner_id=p.id)

        session.add(
            MemoryEmbedding(
                memory_id=m_a.id,
                embedding_model_id="m1",
                embedding=[1.0, 2.0, 3.0],
            )
        )
        session.add(
            MemoryEmbedding(
                memory_id=m_b.id,
                embedding_model_id="m1",
                embedding=[4.0, 5.0, 6.0],
            )
        )
        session.flush()

        rows = list(session.scalars(select(MemoryEmbedding)).all())
        assert len(rows) == 2


# ---------------------------------------------------------------------------
# 2. memory_conflicts partial-open UNIQUE on unordered pair
# ---------------------------------------------------------------------------


@_DB_SKIP
def test_conflicts_unique_open_same_pair_raises():
    """A second open MemoryConflict for the SAME unordered pair raises IntegrityError."""
    with session_scope(_factory()) as session:
        _fam, p = _seed_family_person(session)
        m_a = _seed_memory(session, owner_id=p.id)
        m_b = _seed_memory(session, owner_id=p.id)

        # First open conflict succeeds
        session.add(
            MemoryConflict(
                memory_id=m_a.id,
                conflicts_with_memory_id=m_b.id,
                status="open",
            )
        )
        session.flush()

        # Second open conflict for same unordered pair must fail (savepoint-wrapped).
        with pytest.raises(IntegrityError), session.begin_nested():
            session.add(
                MemoryConflict(
                    memory_id=m_b.id,
                    conflicts_with_memory_id=m_a.id,
                    status="open",
                )
            )
            session.flush()


@_DB_SKIP
def test_conflicts_unique_open_reverse_ordering_raises():
    """(B, A) open raises when (A, B) open already exists (reverse ordering)."""
    with session_scope(_factory()) as session:
        _fam, p = _seed_family_person(session)
        m_a = _seed_memory(session, owner_id=p.id)
        m_b = _seed_memory(session, owner_id=p.id)

        session.add(
            MemoryConflict(
                memory_id=m_a.id,
                conflicts_with_memory_id=m_b.id,
                status="open",
            )
        )
        session.flush()

        # Reverse ordering must fail (savepoint-wrapped so it doesn't poison the tx).
        with pytest.raises(IntegrityError), session.begin_nested():
            session.add(
                MemoryConflict(
                    memory_id=m_b.id,
                    conflicts_with_memory_id=m_a.id,
                    status="open",
                )
            )
            session.flush()


@_DB_SKIP
def test_conflicts_non_open_same_pair_allowed():
    """Same unordered pair with non-open status (resolved/dismissed) IS allowed."""
    with session_scope(_factory()) as session:
        _fam, p = _seed_family_person(session)
        m_a = _seed_memory(session, owner_id=p.id)
        m_b = _seed_memory(session, owner_id=p.id)

        # Insert a resolved conflict
        session.add(
            MemoryConflict(
                memory_id=m_a.id,
                conflicts_with_memory_id=m_b.id,
                status="resolved",
            )
        )
        session.flush()

        # A dismissed conflict for same pair is also allowed
        session.add(
            MemoryConflict(
                memory_id=m_b.id,
                conflicts_with_memory_id=m_a.id,
                status="dismissed",
            )
        )
        session.flush()

        rows = list(session.scalars(select(MemoryConflict)).all())
        assert len(rows) == 2


@_DB_SKIP
def test_conflicts_resolve_then_new_open_allowed():
    """After resolving an open conflict, a new open conflict for same pair is allowed."""
    with session_scope(_factory()) as session:
        _fam, p = _seed_family_person(session)
        m_a = _seed_memory(session, owner_id=p.id)
        m_b = _seed_memory(session, owner_id=p.id)

        # First open conflict
        c = MemoryConflict(
            memory_id=m_a.id,
            conflicts_with_memory_id=m_b.id,
            status="open",
        )
        session.add(c)
        session.flush()

        # Resolve it
        c.status = "resolved"
        session.flush()

        # Now a NEW open conflict for same pair is allowed again
        c2 = MemoryConflict(
            memory_id=m_b.id,
            conflicts_with_memory_id=m_a.id,
            status="open",
        )
        session.add(c2)
        session.flush()

        rows = list(session.scalars(select(MemoryConflict)).all())
        assert len(rows) == 2
