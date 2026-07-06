"""Tests for belief-candidate API routes — auth + existence + create/list.

Phase 4 (A)-3 SLICE v1e: additive plumbing tests. Mirrors the pattern from
test_api_auth.py and memory-candidate route conventions.
"""
import os
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from akasha.api import create_app
from akasha.db import make_session_factory, session_scope
from akasha.models import Family, Memory, Person
from akasha.settings import Settings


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
    try:
        with eng.begin() as conn:
            conn.execute(text(
                "TRUNCATE sentiment_belief_candidate, sentiment_belief_evidence,"
                " sentiment_belief, memories, persons, families RESTART IDENTITY CASCADE"
            ))
    except Exception:
        # Tables may not exist if migrations haven't been applied; skip truncation.
        pass
    eng.dispose()
    yield


_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)


# ── Auth tests (no DB needed) ───────────────────────────────────────────

def test_belief_candidates_create_requires_auth():
    """POST /v1/belief-candidates/create requires API key when configured."""
    client = TestClient(create_app(Settings(api_key="secret")), raise_server_exceptions=False)
    response = client.post(
        "/v1/belief-candidates/create",
        json={
            "context": _make_context(),
            "subject_person_id": str(uuid.uuid4()),
            "object": "genmaicha",
            "source_memory_id": str(uuid.uuid4()),
            "polarity": "positive",
            "weight": 1.0,
            "summary": "",
            "reason": "",
        },
    )
    assert response.status_code == 401


def test_belief_candidates_list_requires_auth():
    """POST /v1/belief-candidates/list requires API key when configured."""
    client = TestClient(create_app(Settings(api_key="secret")), raise_server_exceptions=False)
    response = client.post(
        "/v1/belief-candidates/list",
        json={"context": _make_context(), "limit": 100},
    )
    assert response.status_code == 401


def test_belief_candidates_approve_requires_auth():
    """POST /v1/belief-candidates/{id}/approve requires API key."""
    client = TestClient(create_app(Settings(api_key="secret")), raise_server_exceptions=False)
    response = client.post(
        f"/v1/belief-candidates/{uuid.uuid4()}/approve",
        json={"context": _make_context(), "reason": "good"},
    )
    assert response.status_code == 401


def test_belief_candidates_reject_requires_auth():
    """POST /v1/belief-candidates/{id}/reject requires API key."""
    client = TestClient(create_app(Settings(api_key="secret")), raise_server_exceptions=False)
    response = client.post(
        f"/v1/belief-candidates/{uuid.uuid4()}/reject",
        json={"context": _make_context(), "reason": "no"},
    )
    assert response.status_code == 401


def test_beliefs_list_requires_auth():
    """POST /v1/beliefs/list requires API key."""
    client = TestClient(create_app(Settings(api_key="secret")), raise_server_exceptions=False)
    response = client.post(
        "/v1/beliefs/list",
        json={"context": _make_context(), "limit": 20},
    )
    assert response.status_code == 401


def test_belief_candidates_create_validation_error():
    """Missing required fields → 422 validation error."""
    client = TestClient(create_app(Settings(api_key="secret")), raise_server_exceptions=False)
    response = client.post(
        "/v1/belief-candidates/create",
        headers={"X-Akasha-Key": "secret"},
        json={"context": _make_context()},  # missing subject_person_id, object, etc.
    )
    assert response.status_code == 422


def test_belief_candidates_list_validation_error():
    """Missing context → 422."""
    client = TestClient(create_app(Settings(api_key="secret")), raise_server_exceptions=False)
    response = client.post(
        "/v1/belief-candidates/list",
        headers={"X-Akasha-Key": "secret"},
        json={"limit": 100},  # missing context
    )
    assert response.status_code == 422


def test_beliefs_list_validation_error():
    """Missing context → 422."""
    client = TestClient(create_app(Settings(api_key="secret")), raise_server_exceptions=False)
    response = client.post(
        "/v1/beliefs/list",
        headers={"X-Akasha-Key": "secret"},
        json={"limit": 20},  # missing context
    )
    assert response.status_code == 422


# ── Real-DB behavior tests ─────────────────────────────────────────────

@_DB_SKIP
def test_belief_candidates_create_with_db():
    """Real-DB: create a memory, then POST a belief candidate citing it."""
    settings = Settings(
        database_url=os.environ["AKASHA_TEST_DATABASE_URL"],
        api_key="secret",
        belief_approval_policy="manual",
    )
    factory = make_session_factory(settings)
    client = TestClient(create_app(settings), raise_server_exceptions=False)

    # Seed a memory
    with session_scope(factory) as session:
        family = Family(display_name="Belief API Test")
        session.add(family)
        session.flush()
        person = Person(display_name="Belief API Person", family_id=family.id)
        session.add(person)
        session.flush()
        memory = Memory(
            owner_person_id=person.id,
            family_id=family.id,
            platform="cli",
            memory_type="semantic_fact",
            status="active",
            visibility="private_to_person",
            source="asserted",
            content="test memory for belief API",
            confidence=1.0,
            importance=0.5,
            sensitivity=1,
        )
        session.add(memory)
        session.flush()
        memory_id = memory.id
        person_id = person.id
    factory.kw["bind"].dispose()

    response = client.post(
        "/v1/belief-candidates/create",
        headers={"X-Akasha-Key": "secret"},
        json={
            "context": _make_context(actor_person_id=str(person_id)),
            "subject_person_id": str(person_id),
            "object": "genmaicha",
            "aspect": "taste",
            "source_memory_id": str(memory_id),
            "polarity": "positive",
            "weight": 1.0,
            "summary": "likes it",
            "reason": "",
        },
    )
    assert response.status_code == 201
    assert response.json()["object"] == "genmaicha"
    assert response.json()["status"] == "pending"


@_DB_SKIP
def test_belief_candidates_list_with_db():
    """Real-DB: create a candidate, then list and verify it appears."""
    import os

    from akasha.db import make_session_factory, session_scope
    from akasha.models import Family, Memory, Person

    settings = Settings(
        database_url=os.environ["AKASHA_TEST_DATABASE_URL"],
        api_key="secret",
        belief_approval_policy="manual",
    )
    factory = make_session_factory(settings)
    client = TestClient(create_app(settings), raise_server_exceptions=False)

    with session_scope(factory) as session:
        family = Family(display_name="Belief API List Test")
        session.add(family)
        session.flush()
        person = Person(display_name="Belief API Person", family_id=family.id)
        session.add(person)
        session.flush()
        memory = Memory(
            owner_person_id=person.id,
            family_id=family.id,
            platform="cli",
            memory_type="semantic_fact",
            status="active",
            visibility="private_to_person",
            source="asserted",
            content="test memory for belief list API",
            confidence=1.0,
            importance=0.5,
            sensitivity=1,
        )
        session.add(memory)
        session.flush()
        memory_id = memory.id
        person_id = person.id
    factory.kw["bind"].dispose()

    # Create candidate via API
    client.post(
        "/v1/belief-candidates/create",
        headers={"X-Akasha-Key": "secret"},
        json={
            "context": _make_context(actor_person_id=str(person_id)),
            "subject_person_id": str(person_id),
            "object": "genmaicha",
            "source_memory_id": str(memory_id),
            "polarity": "positive",
            "weight": 1.0,
            "summary": "likes it",
            "reason": "",
        },
    )

    # List candidates
    response = client.post(
        "/v1/belief-candidates/list",
        headers={"X-Akasha-Key": "secret"},
        json={
            "context": _make_context(actor_person_id=str(person_id)),
            "limit": 100,
        },
    )
    assert response.status_code == 200
    assert isinstance(response.json(), list)
    assert len(response.json()) >= 1

    # Cleanup handled by autouse fixture


@_DB_SKIP
def test_belief_candidates_create_privacy_denial():
    """Citing an unreadable memory returns 403 and creates no candidate."""
    settings = Settings(
        database_url=os.environ["AKASHA_TEST_DATABASE_URL"],
        api_key="secret",
    )
    factory = make_session_factory(settings)
    client = TestClient(create_app(settings), raise_server_exceptions=False)

    # Seed: owner_a has a private memory; owner_b (different person, same family)
    # cannot read it from a family-channel context.
    with session_scope(factory) as session:
        family = Family(display_name="Privacy Denial Test")
        session.add(family)
        session.flush()
        owner_a = Person(display_name="Owner A", family_id=family.id)
        session.add(owner_a)
        session.flush()
        owner_b = Person(display_name="Owner B", family_id=family.id)
        session.add(owner_b)
        session.flush()
        memory = Memory(
            owner_person_id=owner_a.id,
            family_id=family.id,
            platform="cli",
            memory_type="semantic_fact",
            status="active",
            visibility="private_to_person",
            source="asserted",
            content="private memory of owner A",
            confidence=1.0,
            importance=0.5,
            sensitivity=1,
        )
        session.add(memory)
        session.flush()
        memory_id = memory.id
        person_b_id = owner_b.id
    factory.kw["bind"].dispose()

    # Owner B tries to cite A's private memory from family channel context
    response = client.post(
        "/v1/belief-candidates/create",
        headers={"X-Akasha-Key": "secret"},
        json={
            "context": _make_context(
                actor_person_id=str(person_b_id),
                surface_context="family_channel",
            ),
            "subject_person_id": str(person_b_id),
            "object": "genmaicha",
            "source_memory_id": str(memory_id),
            "polarity": "positive",
            "weight": 1.0,
            "summary": "",
            "reason": "",
        },
    )
    assert response.status_code == 403
    assert "memory access denied" in response.json()["detail"]

    # Verify no candidate was created
    eng = create_engine(os.environ["AKASHA_TEST_DATABASE_URL"])
    with eng.begin() as conn:
        count = conn.scalar(text("SELECT count(*) FROM sentiment_belief_candidate"))
        assert count == 0
    eng.dispose()
