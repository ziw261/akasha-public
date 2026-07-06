"""Tests for mental_models.py — pin_mental_model / unpin_mental_model /
list_pinned_mental_models.

GROUP-A crux: pin/unpin/list are gated by an explicit `enabled` parameter (not a
settings flag), and pin requires the memory to be an APPROVED reflect-derived
memory readable by the caller. Private memories are never readable by a
different person's context.
"""
import os

import pytest
from sqlalchemy import create_engine, text

from akasha.db import make_session_factory, session_scope
from akasha.enums import (
    CallerAgent,
    MemoryStatus,
    MemoryType,
    Persona,
    Purpose,
    SourceKind,
    SurfaceContext,
    Visibility,
)
from akasha.mental_models import (
    list_pinned_mental_models,
    pin_mental_model,
    unpin_mental_model,
)
from akasha.models import (
    Family,
    Memory,
    MemoryCandidate,
    Person,
)
from akasha.schemas import ContextEnvelope
from akasha.service import PolicyError
from akasha.settings import Settings

_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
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
            "TRUNCATE memory_candidates, memory_relationships, memory_entity_mentions,"
            " memory_entities, memory_audit_log, memories, persons, families"
            " RESTART IDENTITY CASCADE"
        ))
    eng.dispose()
    yield


def _settings():
    return Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])


def _factory(settings):
    return make_session_factory(settings)


def _ctx(actor_person_id, family_id):
    return ContextEnvelope(
        caller_agent=CallerAgent.CODEX,
        persona=Persona.CODEX_WORKER,
        platform="cli",
        platform_user_id=None,
        actor_person_id=actor_person_id,
        family_id=family_id,
        surface_context=SurfaceContext.PRIVATE_CLI,
        context_id=None,
        purpose=Purpose.CHAT,
        repo_path=None,
    )


def _fam(session):
    f = Family(display_name="Fam")
    session.add(f)
    session.flush()
    return f


def _person(session, family_id):
    p = Person(display_name="p", family_id=family_id)
    session.add(p)
    session.flush()
    return p


def _seed_approved_reflect_memory(session, owner_id, family_id):
    """Seed an approved reflect-derived memory owned by ``owner_id``.

    Returns (candidate, memory) so tests can reference them.
    """
    cand = MemoryCandidate(
        status="approved",
        visibility=Visibility.PRIVATE_TO_PERSON,
        owner_person_id=owner_id,
        family_id=family_id,
        platform="cli",
        memory_type=MemoryType.SEMANTIC_FACT,
        source=SourceKind.INFERRED,
        content="mental model",
        metadata_json={"reflect": True, "reflect_key": "related_by_entity"},
    )
    session.add(cand)
    session.flush()
    cand_id = cand.id

    mem = Memory(
        owner_person_id=owner_id,
        family_id=family_id,
        platform="cli",
        memory_type=MemoryType.SEMANTIC_FACT,
        status=MemoryStatus.ACTIVE,
        visibility=Visibility.PRIVATE_TO_PERSON,
        source=SourceKind.INFERRED,
        content="mental model",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
        metadata_json={
            "reflect": True,
            "memory_candidate_id": str(cand_id),
        },
    )
    session.add(mem)
    session.flush()

    cand.approved_memory_id = mem.id
    session.flush()
    return cand, mem


def _seed_plain_memory(session, owner_id, family_id):
    """Seed a plain Memory (no reflect metadata) owned by owner_id."""
    mem = Memory(
        owner_person_id=owner_id,
        family_id=family_id,
        platform="cli",
        memory_type=MemoryType.SEMANTIC_FACT,
        status=MemoryStatus.ACTIVE,
        visibility=Visibility.PRIVATE_TO_PERSON,
        source=SourceKind.ASSERTED,
        content="plain memory",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
        metadata_json={},
    )
    session.add(mem)
    session.flush()
    return mem


# ── Tests ──────────────────────────────────────────────────────────

@_DB_SKIP
def test_pin_disabled():
    """pin_mental_model with enabled=False raises PolicyError."""
    settings = _settings()
    factory = _factory(settings)
    with session_scope(factory) as session:
        fam = _fam(session)
        owner = _person(session, fam.id)
        _, mem = _seed_approved_reflect_memory(session, owner.id, fam.id)
        ctx = _ctx(owner.id, fam.id)

        with pytest.raises(PolicyError, match="mental model pinning is disabled"):
            pin_mental_model(session, ctx, mem.id, enabled=False)
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_pin_enabled_valid():
    """pin_mental_model with enabled=True sets mental_model_pin metadata."""
    settings = _settings()
    factory = _factory(settings)
    with session_scope(factory) as session:
        fam = _fam(session)
        owner = _person(session, fam.id)
        _, mem = _seed_approved_reflect_memory(session, owner.id, fam.id)
        ctx = _ctx(owner.id, fam.id)

        result = pin_mental_model(session, ctx, mem.id, enabled=True)

        md = result.metadata_json
        pin = md.get("mental_model_pin")
        assert pin is not None
        assert pin["pinned"] is True
        assert pin["pinned_by_actor_person_id"] == str(owner.id)
        assert "pinned_at" in pin
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_pin_non_reflect_memory():
    """pin_mental_model on a plain (non-reflect) memory raises PolicyError."""
    settings = _settings()
    factory = _factory(settings)
    with session_scope(factory) as session:
        fam = _fam(session)
        owner = _person(session, fam.id)
        mem = _seed_plain_memory(session, owner.id, fam.id)
        ctx = _ctx(owner.id, fam.id)

        with pytest.raises(PolicyError, match="not an approved reflect-derived mental model"):
            pin_mental_model(session, ctx, mem.id, enabled=True)
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_pin_read_gate():
    """A different person cannot pin the owner's private memory (read gate)."""
    settings = _settings()
    factory = _factory(settings)
    with session_scope(factory) as session:
        fam = _fam(session)
        owner = _person(session, fam.id)
        other = _person(session, fam.id)
        _, mem = _seed_approved_reflect_memory(session, owner.id, fam.id)
        ctx_other = _ctx(other.id, fam.id)  # other person's context

        with pytest.raises((PolicyError, KeyError)):
            pin_mental_model(session, ctx_other, mem.id, enabled=True)
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_list():
    """list_pinned_mental_models: owner sees pinned, other does not;
    enabled=False returns empty list."""
    settings = _settings()
    factory = _factory(settings)
    with session_scope(factory) as session:
        fam = _fam(session)
        owner = _person(session, fam.id)
        other = _person(session, fam.id)
        _, mem = _seed_approved_reflect_memory(session, owner.id, fam.id)
        ctx_owner = _ctx(owner.id, fam.id)
        ctx_other = _ctx(other.id, fam.id)

        # Pin the memory
        pin_mental_model(session, ctx_owner, mem.id, enabled=True)

        # Owner sees it
        owner_list = list_pinned_mental_models(session, ctx_owner, enabled=True)
        assert len(owner_list) == 1
        assert owner_list[0].id == mem.id

        # Other person does NOT see the private pinned memory
        other_list = list_pinned_mental_models(session, ctx_other, enabled=True)
        assert len(other_list) == 0

        # enabled=False returns empty list
        disabled_list = list_pinned_mental_models(session, ctx_owner, enabled=False)
        assert len(disabled_list) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_unpin():
    """unpin_mental_model sets pinned=False; memory disappears from list."""
    settings = _settings()
    factory = _factory(settings)
    with session_scope(factory) as session:
        fam = _fam(session)
        owner = _person(session, fam.id)
        _, mem = _seed_approved_reflect_memory(session, owner.id, fam.id)
        ctx = _ctx(owner.id, fam.id)

        # Pin
        pin_mental_model(session, ctx, mem.id, enabled=True)

        # Unpin
        result = unpin_mental_model(session, ctx, mem.id, enabled=True)
        md = result.metadata_json
        pin = md.get("mental_model_pin")
        assert pin is not None
        assert pin["pinned"] is False
        assert "unpinned_at" in pin

        # No longer appears in list
        pinned_list = list_pinned_mental_models(session, ctx, enabled=True)
        assert len(pinned_list) == 0
    factory.kw["bind"].dispose()
