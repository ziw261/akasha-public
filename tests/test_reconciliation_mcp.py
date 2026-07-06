"""Tests for D3 reconciliation review MCP tools (memory candidates + conflicts).

Default-OFF gate (reconciliation_review_tools_enabled) + read-gate preservation.
Mirrors tests/test_belief_mcp.py (tools called directly; settings via monkeypatch env).
"""

import os
import uuid

import pytest
from sqlalchemy import create_engine, text

from akasha import mcp_server
from akasha.db import make_session_factory, session_scope
from akasha.enums import MemoryType, SourceKind, Visibility
from akasha.models import Family, Memory, MemoryCandidate, MemoryConflict, Person
from akasha.settings import Settings

_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)

_TOOL_NAMES = [
    "memory_candidate_list",
    "memory_candidate_approve",
    "memory_candidate_reject",
    "memory_conflict_list",
    "memory_conflict_resolve",
]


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


def _call(tool_name: str, request: dict):
    """Invoke a tool by name; single-arg tools take (request), id tools take (id, request)."""
    tool = getattr(mcp_server, tool_name)
    if tool_name in ("memory_candidate_list", "memory_conflict_list"):
        return tool(request)
    return tool(str(uuid.uuid4()), request)


# ── Default-OFF gate (no DB — the gate raises before any DB access) ──────────


def test_all_tools_disabled_by_default(monkeypatch):
    """With the flag OFF (default), every tool returns policy_denied 'disabled'."""
    monkeypatch.setenv("AKASHA_RECONCILIATION_REVIEW_TOOLS_ENABLED", "false")
    for name in _TOOL_NAMES:
        resp = _call(name, {"context": _make_context()})
        assert resp["error"] == "policy_denied", f"{name}: {resp}"
        assert "disabled" in resp["message"], f"{name}: {resp}"


def test_gate_passes_when_enabled(monkeypatch):
    """With the flag ON, the gate passes and a malformed request reaches validation
    (validation_error, NOT the disabled policy_denied) — proves the gate is the only
    thing the default blocks."""
    monkeypatch.setenv("AKASHA_RECONCILIATION_REVIEW_TOOLS_ENABLED", "true")
    resp = mcp_server.memory_candidate_list({"limit": 1})  # missing required context
    assert resp["error"] == "validation_error"


# ── DB harness ──────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _truncate(monkeypatch):
    url = os.environ.get("AKASHA_TEST_DATABASE_URL")
    if not url:
        yield
        return
    eng = create_engine(url)
    with eng.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE memory_conflicts, memory_candidates, memories, persons,"
                " families RESTART IDENTITY CASCADE"
            )
        )
    eng.dispose()
    yield


def _factory():
    return make_session_factory(Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"]))


def _seed_family(session, name="Recon MCP Family") -> Family:
    fam = Family(display_name=name)
    session.add(fam)
    session.flush()
    return fam


def _seed_person(session, family_id) -> Person:
    p = Person(display_name="Recon MCP Person", family_id=family_id)
    session.add(p)
    session.flush()
    return p


def _seed_candidate(session, *, owner_id, family_id, visibility, content) -> MemoryCandidate:
    cand = MemoryCandidate(
        owner_person_id=owner_id,
        family_id=family_id,
        platform="cli",
        memory_type=MemoryType.SEMANTIC_FACT,
        visibility=visibility,
        source=SourceKind.INFERRED,
        content=content,
        status="pending",
    )
    session.add(cand)
    session.flush()
    return cand


def _seed_memory(session, *, owner_id, family_id, visibility, content) -> Memory:
    mem = Memory(
        owner_person_id=owner_id,
        family_id=family_id,
        platform="cli",
        memory_type=MemoryType.SEMANTIC_FACT,
        status="active",
        visibility=visibility,
        source=SourceKind.ASSERTED,
        content=content,
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
    )
    session.add(mem)
    session.flush()
    return mem


@_DB_SKIP
def test_candidate_list_owner_sees_nonowner_does_not(monkeypatch):
    """READ-GATE preserved through the MCP tool: a PRIVATE candidate is visible to its
    owner but NOT to a different person (non-vacuous: owner sees it, so the query isn't
    just always-empty)."""
    monkeypatch.setenv("AKASHA_DATABASE_URL", os.environ["AKASHA_TEST_DATABASE_URL"])
    monkeypatch.setenv("AKASHA_RECONCILIATION_REVIEW_TOOLS_ENABLED", "true")
    factory = _factory()
    with session_scope(factory) as session:
        fam = _seed_family(session)
        owner = _seed_person(session, fam.id)
        other = _seed_person(session, fam.id)
        cand = _seed_candidate(
            session, owner_id=owner.id, family_id=fam.id,
            visibility=Visibility.PRIVATE_TO_PERSON, content="private candidate secret",
        )
        owner_id, other_id, cand_id = str(owner.id), str(other.id), str(cand.id)
    factory.kw["bind"].dispose()

    owner_resp = mcp_server.memory_candidate_list(
        {"context": _make_context(actor_person_id=owner_id)}
    )
    owner_ids = [c["id"] for c in owner_resp["candidates"]]
    assert cand_id in owner_ids

    other_resp = mcp_server.memory_candidate_list(
        {"context": _make_context(actor_person_id=other_id)}
    )
    other_ids = [c["id"] for c in other_resp["candidates"]]
    assert cand_id not in other_ids


@_DB_SKIP
def test_candidate_reject_through_tool(monkeypatch):
    """memory_candidate_reject wraps the service fn: a pending candidate → rejected."""
    monkeypatch.setenv("AKASHA_DATABASE_URL", os.environ["AKASHA_TEST_DATABASE_URL"])
    monkeypatch.setenv("AKASHA_RECONCILIATION_REVIEW_TOOLS_ENABLED", "true")
    factory = _factory()
    with session_scope(factory) as session:
        fam = _seed_family(session)
        owner = _seed_person(session, fam.id)
        cand = _seed_candidate(
            session, owner_id=owner.id, family_id=fam.id,
            visibility=Visibility.PRIVATE_TO_PERSON, content="to reject",
        )
        owner_id, cand_id = str(owner.id), str(cand.id)
    factory.kw["bind"].dispose()

    resp = mcp_server.memory_candidate_reject(
        cand_id, {"context": _make_context(actor_person_id=owner_id), "reason": "no"}
    )
    assert resp.get("status") == "rejected", resp


@_DB_SKIP
def test_conflict_list_and_resolve_through_tool(monkeypatch):
    """memory_conflict_list surfaces an owner's open conflict; memory_conflict_resolve
    resolves it (resolution_action='none')."""
    monkeypatch.setenv("AKASHA_DATABASE_URL", os.environ["AKASHA_TEST_DATABASE_URL"])
    monkeypatch.setenv("AKASHA_RECONCILIATION_REVIEW_TOOLS_ENABLED", "true")
    factory = _factory()
    with session_scope(factory) as session:
        fam = _seed_family(session)
        owner = _seed_person(session, fam.id)
        m1 = _seed_memory(
            session, owner_id=owner.id, family_id=fam.id,
            visibility=Visibility.PRIVATE_TO_PERSON, content="mem one",
        )
        m2 = _seed_memory(
            session, owner_id=owner.id, family_id=fam.id,
            visibility=Visibility.PRIVATE_TO_PERSON, content="mem two",
        )
        conflict = MemoryConflict(
            memory_id=m1.id, conflicts_with_memory_id=m2.id, status="open",
        )
        session.add(conflict)
        session.flush()
        owner_id, conflict_id = str(owner.id), str(conflict.id)
    factory.kw["bind"].dispose()

    list_resp = mcp_server.memory_conflict_list(
        {"context": _make_context(actor_person_id=owner_id)}
    )
    assert conflict_id in [c["id"] for c in list_resp["conflicts"]]

    resolve_resp = mcp_server.memory_conflict_resolve(
        conflict_id,
        {
            "context": _make_context(actor_person_id=owner_id),
            "status": "resolved",
            "resolution_action": "none",
        },
    )
    assert resolve_resp.get("status") == "resolved", resolve_resp


@_DB_SKIP
def test_conflict_list_nonowner_does_not_see_private(monkeypatch):
    """READ-GATE: a conflict over another person's PRIVATE memories is not visible to a
    non-owner via the MCP tool."""
    monkeypatch.setenv("AKASHA_DATABASE_URL", os.environ["AKASHA_TEST_DATABASE_URL"])
    monkeypatch.setenv("AKASHA_RECONCILIATION_REVIEW_TOOLS_ENABLED", "true")
    factory = _factory()
    with session_scope(factory) as session:
        fam = _seed_family(session)
        owner = _seed_person(session, fam.id)
        other = _seed_person(session, fam.id)
        m1 = _seed_memory(
            session, owner_id=owner.id, family_id=fam.id,
            visibility=Visibility.PRIVATE_TO_PERSON, content="p one",
        )
        m2 = _seed_memory(
            session, owner_id=owner.id, family_id=fam.id,
            visibility=Visibility.PRIVATE_TO_PERSON, content="p two",
        )
        conflict = MemoryConflict(
            memory_id=m1.id, conflicts_with_memory_id=m2.id, status="open",
        )
        session.add(conflict)
        session.flush()
        other_id, conflict_id = str(other.id), str(conflict.id)
    factory.kw["bind"].dispose()

    resp = mcp_server.memory_conflict_list(
        {"context": _make_context(actor_person_id=other_id)}
    )
    assert conflict_id not in [c["id"] for c in resp["conflicts"]]
