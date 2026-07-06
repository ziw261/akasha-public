"""Tests for embedding backfill operations."""
from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select, text

from akasha.db import make_session_factory, session_scope
from akasha.embedding_ops import backfill_memory_embeddings
from akasha.enums import MemoryStatus, MemoryType, SourceKind, Visibility
from akasha.models import Family, Memory, MemoryEmbedding, Person
from akasha.settings import Settings

_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)

_DB_TRUNCATE = text(
    "TRUNCATE memory_embeddings, memories, persons, families RESTART IDENTITY CASCADE"
)

_NOW = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
_PAST = _NOW - timedelta(days=1)


class _FakeEmbedder:
    model_id = "test-model"

    def embed(self, text: str) -> list[float]:
        # Deterministic 3-dim vector
        return [float(len(text)), 1.0, 2.0]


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
    family = Family(display_name="Embedding Ops Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id) -> Person:
    person = Person(display_name="Embedding Ops Test Person", family_id=family_id)
    session.add(person)
    session.flush()
    return person


def _make_memory(
    person_id,
    *,
    content: str = "test memory content",
    status: MemoryStatus = MemoryStatus.ACTIVE,
    valid_until: datetime | None = None,
    expires_at: datetime | None = None,
) -> Memory:
    return Memory(
        id=uuid4(),
        owner_person_id=person_id,
        family_id=None,
        platform="cli",
        memory_type=MemoryType.SEMANTIC_FACT,
        status=status,
        visibility=Visibility.PRIVATE_TO_PERSON,
        source=SourceKind.ASSERTED,
        content=content,
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
        created_at=_PAST,
        updated_at=_PAST,
        valid_until=valid_until,
        expires_at=expires_at,
    )


def _seed_memory(session, **kwargs) -> Memory:
    family = _seed_family(session)
    person = _seed_person(session, family.id)
    memory = _make_memory(person.id, **kwargs)
    session.add(memory)
    session.flush()
    return memory


def _count_embeddings(session, model_id: str = "test-model") -> int:
    count = session.execute(
        select(MemoryEmbedding).where(
            MemoryEmbedding.embedding_model_id == model_id
        )
    ).all()
    return len(count)


@_DB_SKIP
def test_backfill_creates_missing_embeddings():
    settings = _make_settings()
    factory = make_session_factory(settings)
    embedder = _FakeEmbedder()

    with session_scope(factory) as session:
        # Seed 3 ACTIVE memories, none with an embedding
        for i in range(3):
            _seed_memory(session, content=f"memory {i}")

        result = backfill_memory_embeddings(
            session, embedder, embedding_model_id="test-model", limit=10
        )
        assert result == 3

        count = _count_embeddings(session, "test-model")
        assert count == 3


@_DB_SKIP
def test_backfill_idempotent():
    settings = _make_settings()
    factory = make_session_factory(settings)
    embedder = _FakeEmbedder()

    with session_scope(factory) as session:
        for i in range(2):
            _seed_memory(session, content=f"mem {i}")

        # First run creates 2
        r1 = backfill_memory_embeddings(
            session, embedder, embedding_model_id="test-model", limit=10
        )
        assert r1 == 2

        # Second run — all already have embeddings
        r2 = backfill_memory_embeddings(
            session, embedder, embedding_model_id="test-model", limit=10
        )
        assert r2 == 0


@_DB_SKIP
def test_skip_memories_with_existing_embedding():
    settings = _make_settings()
    factory = make_session_factory(settings)
    embedder = _FakeEmbedder()

    with session_scope(factory) as session:
        m1 = _seed_memory(session, content="mem A")
        _seed_memory(session, content="mem B")

        # Pre-insert an embedding for m1 only
        session.add(
            MemoryEmbedding(
                memory_id=m1.id,
                embedding_model_id="test-model",
                embedding=[1.0, 2.0, 3.0],
            )
        )
        session.flush()

        result = backfill_memory_embeddings(
            session, embedder, embedding_model_id="test-model", limit=10
        )
        assert result == 1  # only m2

        count = _count_embeddings(session, "test-model")
        assert count == 2  # pre-inserted + backfilled


@_DB_SKIP
def test_limit_respected():
    settings = _make_settings()
    factory = make_session_factory(settings)
    embedder = _FakeEmbedder()

    with session_scope(factory) as session:
        for i in range(5):
            _seed_memory(session, content=f"mem {i}")

        # First pass: limit=2
        r1 = backfill_memory_embeddings(
            session, embedder, embedding_model_id="test-model", limit=2
        )
        assert r1 == 2

        # Second pass: limit=10 picks up remaining 3
        r2 = backfill_memory_embeddings(
            session, embedder, embedding_model_id="test-model", limit=10
        )
        assert r2 == 3

        assert _count_embeddings(session, "test-model") == 5


@_DB_SKIP
def test_non_active_and_non_current_excluded():
    settings = _make_settings()
    factory = make_session_factory(settings)
    embedder = _FakeEmbedder()

    with session_scope(factory) as session:
        # 1 ACTIVE, current memory
        _seed_memory(session, content="good memory")

        # 1 DEPRECATED memory
        _seed_memory(session, content="deprecated", status=MemoryStatus.DEPRECATED)

        # 1 memory past valid_until
        _seed_memory(
            session,
            content="expired memory",
            valid_until=_NOW - timedelta(hours=1),
        )

        result = backfill_memory_embeddings(
            session, embedder, embedding_model_id="test-model", limit=10
        )
        assert result == 1

        assert _count_embeddings(session, "test-model") == 1


@_DB_SKIP
def test_different_model_not_confused():
    settings = _make_settings()
    factory = make_session_factory(settings)
    embedder = _FakeEmbedder()

    with session_scope(factory) as session:
        memory = _seed_memory(session, content="cross-model test")

        # Pre-insert embedding for model "other" only
        session.add(
            MemoryEmbedding(
                memory_id=memory.id,
                embedding_model_id="other",
                embedding=[0.5, 0.5, 0.5],
            )
        )
        session.flush()

        # Backfill for "test-model" should still create one
        result = backfill_memory_embeddings(
            session, embedder, embedding_model_id="test-model", limit=10
        )
        assert result == 1

        assert _count_embeddings(session, "test-model") == 1
        assert _count_embeddings(session, "other") == 1
