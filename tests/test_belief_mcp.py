"""Tests for belief-write/review MCP tools — validation + service routing.

Phase 4 (A)-3 SLICE v1e: additive plumbing tests. Non-vacuous: each test
verifies the tool actually calls the service function and returns the expected
result, not just that it doesn't error.
"""
import os
import uuid

import pytest
from sqlalchemy import create_engine, select, text

from akasha import mcp_server
from akasha.db import make_session_factory, session_scope
from akasha.enums import (
    Visibility,
)
from akasha.models import (
    Family,
    Memory,
    Person,
    SentimentBeliefCandidate,
)
from akasha.settings import Settings

# ── skipif marker for DB-backed tests only ──
_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)


def _make_context(**overrides) -> dict:
    defaults = {
        "caller_agent": "codex",
        "persona": "codex_worker",
        "platform": "cli",
        "surface_context": "private_cli",
        "purpose": "coding",
        "actor_person_id": str(uuid.uuid4()),
    }
    defaults.update(overrides)
    return defaults


# ── DB harness ──────────────────────────────────────────────────────────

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


def _seed_family(session) -> Family:
    family = Family(display_name="Belief MCP Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id) -> Person:
    person = Person(display_name="Belief MCP Test Person", family_id=family_id)
    session.add(person)
    session.flush()
    return person


def _seed_memory(session, owner_person_id, family_id, visibility=Visibility.PRIVATE_TO_PERSON):
    memory = Memory(
        owner_person_id=owner_person_id,
        family_id=family_id,
        platform="cli",
        memory_type="semantic_fact",
        status="active",
        visibility=visibility,
        source="asserted",
        content="test memory for belief MCP citation",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
    )
    session.add(memory)
    session.flush()
    return memory


# ── NO-DB validation tests (mirror test_mcp_server.py) ──────────────────

def test_belief_assert_validation_error():
    """Missing required field → validation_error."""
    response = mcp_server.belief_assert({"context": _make_context()})
    assert response["error"] == "validation_error"


def test_belief_list_candidates_validation_error():
    """Missing required context field → validation_error."""
    response = mcp_server.belief_list_candidates({"limit": 1})
    assert response["error"] == "validation_error"


def test_belief_approve_validation_error():
    """Missing request body → validation_error."""
    response = mcp_server.belief_approve(str(uuid.uuid4()), {})
    assert response["error"] == "validation_error"


def test_belief_reject_validation_error():
    """Missing request body → validation_error."""
    response = mcp_server.belief_reject(str(uuid.uuid4()), {})
    assert response["error"] == "validation_error"


def test_belief_list_validation_error():
    """Missing required context field → validation_error."""
    response = mcp_server.belief_list({"limit": 1})
    assert response["error"] == "validation_error"


# ── REAL-DB behavior tests ─────────────────────────────────────────────

@_DB_SKIP
def test_belief_assert_with_db(monkeypatch):
    """Real-DB: seed a readable memory, call belief_assert, verify candidate created."""
    monkeypatch.setenv("AKASHA_DATABASE_URL", os.environ["AKASHA_TEST_DATABASE_URL"])
    monkeypatch.setenv("AKASHA_BELIEF_APPROVAL_POLICY", "manual")
    settings = Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    factory = make_session_factory(settings)

    # Seed data
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(session, owner_person_id=owner.id, family_id=family.id)
        memory_id = str(memory.id)
        person_id = str(owner.id)
    factory.kw["bind"].dispose()

    request = {
        "context": _make_context(actor_person_id=person_id),
        "subject_person_id": person_id,
        "object": "genmaicha",
        "aspect": "taste",
        "source_memory_id": memory_id,
        "polarity": "positive",
        "weight": 1.0,
        "summary": "likes it",
        "reason": "",
    }
    response = mcp_server.belief_assert(request)

    assert "candidate" in response
    assert response["candidate"]["object"] == "genmaicha"
    assert response["candidate"]["subject_person_id"] == person_id
    assert response["candidate"]["source_memory_id"] == memory_id
    assert response["candidate"]["visibility"] == "private_to_person"
    assert response["candidate"]["owner_person_id"] == person_id
    assert response["candidate"]["status"] == "pending"

    # Verify the candidate actually exists in DB
    factory2 = make_session_factory(settings)
    with session_scope(factory2) as session:
        reloaded = session.get(SentimentBeliefCandidate, uuid.UUID(response["candidate"]["id"]))
        assert reloaded is not None
        assert str(reloaded.source_memory_id) == memory_id
    factory2.kw["bind"].dispose()


@_DB_SKIP
def test_belief_assert_policy_error_on_unreadable_memory(monkeypatch):
    """Citing an unreadable memory returns policy_denied, not a candidate."""
    monkeypatch.setenv("AKASHA_DATABASE_URL", os.environ["AKASHA_TEST_DATABASE_URL"])
    settings = Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    factory = make_session_factory(settings)

    # Seed: owner_a has a private memory; owner_b (different person in same family)
    # cannot read it from a family-channel context.
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner_a = _seed_person(session, family.id)
        owner_b = _seed_person(session, family.id)
        memory = _seed_memory(session, owner_person_id=owner_a.id, family_id=family.id)
        memory_id = str(memory.id)
        person_b_id = str(owner_b.id)
    factory.kw["bind"].dispose()

    request = {
        "context": _make_context(
            actor_person_id=person_b_id,
            surface_context="family_channel",
        ),
        "subject_person_id": person_b_id,
        "object": "genmaicha",
        "source_memory_id": memory_id,
        "polarity": "positive",
        "weight": 1.0,
        "summary": "",
        "reason": "",
    }
    response = mcp_server.belief_assert(request)

    assert response["error"] == "policy_denied"
    assert "memory access denied" in response.get("message", "")

    # No candidate row was created
    factory2 = make_session_factory(settings)
    with session_scope(factory2) as session:
        count = len(list(session.scalars(select(SentimentBeliefCandidate.id))))
        assert count == 0
    factory2.kw["bind"].dispose()


@_DB_SKIP
def test_belief_list_candidates_with_db(monkeypatch):
    """Real-DB: create a candidate, then list and verify it appears."""
    monkeypatch.setenv("AKASHA_DATABASE_URL", os.environ["AKASHA_TEST_DATABASE_URL"])
    monkeypatch.setenv("AKASHA_BELIEF_APPROVAL_POLICY", "manual")
    settings = Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(session, owner_person_id=owner.id, family_id=family.id)
        memory_id = str(memory.id)
        person_id = str(owner.id)
    factory.kw["bind"].dispose()

    # Create candidate via the tool
    create_request = {
        "context": _make_context(actor_person_id=person_id),
        "subject_person_id": person_id,
        "object": "genmaicha",
        "aspect": "taste",
        "source_memory_id": memory_id,
        "polarity": "positive",
        "weight": 1.0,
        "summary": "likes it",
        "reason": "",
    }
    mcp_server.belief_assert(create_request)

    # List candidates
    list_request = {
        "context": _make_context(actor_person_id=person_id),
        "status": "pending",
        "limit": 100,
    }
    response = mcp_server.belief_list_candidates(list_request)

    assert "candidates" in response
    assert isinstance(response["candidates"], list)
    assert len(response["candidates"]) >= 1
    assert response["candidates"][0]["object"] == "genmaicha"
    assert response["candidates"][0]["status"] == "pending"


@_DB_SKIP
def test_belief_approve_with_db(monkeypatch):
    """Real-DB: create a candidate, approve it, verify belief created."""
    monkeypatch.setenv("AKASHA_DATABASE_URL", os.environ["AKASHA_TEST_DATABASE_URL"])
    monkeypatch.setenv("AKASHA_BELIEF_APPROVAL_POLICY", "manual")
    settings = Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(session, owner_person_id=owner.id, family_id=family.id)
        memory_id = str(memory.id)
        person_id = str(owner.id)
    factory.kw["bind"].dispose()

    # Create candidate
    create_request = {
        "context": _make_context(actor_person_id=person_id),
        "subject_person_id": person_id,
        "object": "genmaicha",
        "aspect": "taste",
        "source_memory_id": memory_id,
        "polarity": "positive",
        "weight": 1.0,
        "summary": "likes it",
        "reason": "",
    }
    create_response = mcp_server.belief_assert(create_request)
    candidate_id = create_response["candidate"]["id"]

    # Approve the candidate
    approve_request = {
        "context": _make_context(actor_person_id=person_id),
        "reason": "good",
    }
    approve_response = mcp_server.belief_approve(candidate_id, approve_request)

    assert "conf_pos" in approve_response
    assert approve_response["object"] == "genmaicha"
    assert approve_response["state"] == "active"


@_DB_SKIP
def test_belief_reject_with_db(monkeypatch):
    """Real-DB: create a candidate, reject it, verify status is rejected."""
    monkeypatch.setenv("AKASHA_DATABASE_URL", os.environ["AKASHA_TEST_DATABASE_URL"])
    monkeypatch.setenv("AKASHA_BELIEF_APPROVAL_POLICY", "manual")
    settings = Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(session, owner_person_id=owner.id, family_id=family.id)
        memory_id = str(memory.id)
        person_id = str(owner.id)
    factory.kw["bind"].dispose()

    # Create candidate
    create_request = {
        "context": _make_context(actor_person_id=person_id),
        "subject_person_id": person_id,
        "object": "genmaicha",
        "aspect": "taste",
        "source_memory_id": memory_id,
        "polarity": "positive",
        "weight": 1.0,
        "summary": "likes it",
        "reason": "",
    }
    create_response = mcp_server.belief_assert(create_request)
    candidate_id = create_response["candidate"]["id"]

    # Reject the candidate
    reject_request = {
        "context": _make_context(actor_person_id=person_id),
        "reason": "no",
    }
    reject_response = mcp_server.belief_reject(candidate_id, reject_request)

    assert reject_response["status"] == "rejected"
    assert reject_response["reason"] == "no"


@_DB_SKIP
def test_belief_list_with_db(monkeypatch):
    """Real-DB: create candidate + approve, then list beliefs."""
    monkeypatch.setenv("AKASHA_DATABASE_URL", os.environ["AKASHA_TEST_DATABASE_URL"])
    monkeypatch.setenv("AKASHA_BELIEFS_SURFACING_ENABLED", "true")
    monkeypatch.setenv("AKASHA_BELIEF_APPROVAL_POLICY", "manual")
    settings = Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    factory = make_session_factory(settings)

    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(session, owner_person_id=owner.id, family_id=family.id)
        memory_id = str(memory.id)
        person_id = str(owner.id)
    factory.kw["bind"].dispose()

    # Create and approve
    create_request = {
        "context": _make_context(actor_person_id=person_id),
        "subject_person_id": person_id,
        "object": "genmaicha",
        "aspect": "taste",
        "source_memory_id": memory_id,
        "polarity": "positive",
        "weight": 1.0,
        "summary": "likes it",
        "reason": "",
    }
    create_response = mcp_server.belief_assert(create_request)
    candidate_id = create_response["candidate"]["id"]
    approve_request = {"context": _make_context(actor_person_id=person_id), "reason": "good"}
    mcp_server.belief_approve(candidate_id, approve_request)

    # List beliefs
    list_request = {
        "context": _make_context(actor_person_id=person_id),
        "subject_person_id": person_id,
        "limit": 20,
    }
    response = mcp_server.belief_list(list_request)

    assert "beliefs" in response
    assert isinstance(response["beliefs"], list)
    assert len(response["beliefs"]) >= 1
    assert response["beliefs"][0]["object"] == "genmaicha"
