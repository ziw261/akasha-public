"""Tests for reflect_ops.py — refresh_reflect_scopes gating + integration.

GROUP-A crux: refresh_reflect_scopes is gated by BOTH settings.reflect_enabled
AND settings.reflect_auto_refresh_enabled; when either is off it returns a
zeroed summary and creates no candidates. When both are on, it enumerates
distinct ACTIVE scopes and delegates to run_reflect per scope, which is
already tested in test_reflect.py for correctness.
"""
import os

import pytest
from sqlalchemy import create_engine, select, text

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
from akasha.models import (
    Family,
    Memory,
    MemoryCandidate,
    MemoryEntity,
    MemoryEntityMention,
    Person,
)
from akasha.reflect import ReflectWorkItem
from akasha.reflect_ops import refresh_reflect_scopes
from akasha.schemas import ContextEnvelope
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


def _settings(reflect_enabled: bool, reflect_auto_refresh_enabled: bool = False):
    return Settings(
        database_url=os.environ["AKASHA_TEST_DATABASE_URL"],
        reflect_enabled=reflect_enabled,
        reflect_auto_refresh_enabled=reflect_auto_refresh_enabled,
    )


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


def _mem(session, *, owner=None, family_id=None, visibility,
         platform="cli", context_id=None, project_ref=None, sensitivity=1,
         status=MemoryStatus.ACTIVE):
    m = Memory(
        owner_person_id=owner,
        family_id=family_id,
        platform=platform,
        memory_type=MemoryType.SEMANTIC_FACT,
        status=status,
        visibility=visibility,
        source=SourceKind.ASSERTED,
        context_id=context_id,
        project_ref=project_ref,
        content="m",
        confidence=1.0,
        importance=0.5,
        sensitivity=sensitivity,
    )
    session.add(m)
    session.flush()
    return m


def _entity(session, name="acme", family_id=None):
    e = MemoryEntity(entity_type="org", canonical_name=name, family_id=family_id,
                     aliases_json=[], metadata_json={})
    session.add(e)
    session.flush()
    return e


def _mention(session, entity_id, memory_id):
    session.add(MemoryEntityMention(entity_id=entity_id, memory_id=memory_id))
    session.flush()


def _fam_work_item(fam):
    return ReflectWorkItem(visibility=Visibility.VISIBLE_TO_FAMILY, family_id=fam.id,
                           platform="cli")


def _count_candidates(session):
    return len(list(session.scalars(select(MemoryCandidate.id)).all()))


# ── Tests ──────────────────────────────────────────────────────────

@_DB_SKIP
def test_disabled_both_false():
    """Both flags off → zeroed summary, no candidates created."""
    settings = _settings(reflect_enabled=False, reflect_auto_refresh_enabled=False)
    factory = _factory(settings)
    with session_scope(factory) as session:
        fam = _fam(session)
        e = _entity(session, family_id=fam.id)
        for _ in range(2):
            m = _mem(session, family_id=fam.id, visibility=Visibility.VISIBLE_TO_FAMILY)
            _mention(session, e.id, m.id)

        res = refresh_reflect_scopes(session, settings=settings)
        assert res == {"scopes": 0, "clusters_found": 0, "candidates_created": 0, "skipped": 0}
        assert _count_candidates(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_disabled_auto_refresh_false():
    """reflect_enabled=True but reflect_auto_refresh_enabled=False → zeroed summary."""
    settings = _settings(reflect_enabled=True, reflect_auto_refresh_enabled=False)
    factory = _factory(settings)
    with session_scope(factory) as session:
        fam = _fam(session)
        e = _entity(session, family_id=fam.id)
        for _ in range(2):
            m = _mem(session, family_id=fam.id, visibility=Visibility.VISIBLE_TO_FAMILY)
            _mention(session, e.id, m.id)

        res = refresh_reflect_scopes(session, settings=settings)
        assert res == {"scopes": 0, "clusters_found": 0, "candidates_created": 0, "skipped": 0}
        assert _count_candidates(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_enabled_private_scope():
    """Both flags on: seed a PRIVATE_TO_PERSON scope with 2 ACTIVE memories
    sharing an entity → refresh enumerates the scope and delegates to
    run_reflect, producing a reflect candidate."""
    settings = _settings(reflect_enabled=True, reflect_auto_refresh_enabled=True)
    factory = _factory(settings)
    with session_scope(factory) as session:
        fam = _fam(session)
        owner = _person(session, fam.id)
        e = _entity(session, family_id=fam.id)

        mems = []
        for _ in range(2):
            m = _mem(session, owner=owner.id, family_id=fam.id,
                     visibility=Visibility.PRIVATE_TO_PERSON)
            _mention(session, e.id, m.id)
            mems.append(m)

        res = refresh_reflect_scopes(session, settings=settings, limit=100)

        # At least one scope enumerated, at least one candidate created
        assert res["scopes"] >= 1
        assert res["candidates_created"] >= 1

        # The candidate exists and is reflect-derived
        cand = session.scalar(
            select(MemoryCandidate)
            .where(MemoryCandidate.visibility == Visibility.PRIVATE_TO_PERSON)
            .where(MemoryCandidate.owner_person_id == owner.id)
        )
        assert cand is not None
        assert cand.status == "pending"
        assert cand.metadata_json.get("reflect") is True
        assert cand.metadata_json.get("reflect_key") == "related_by_entity"
        assert cand.owner_person_id == owner.id
        assert cand.family_id == fam.id
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_idempotent_rerun():
    """Second refresh run creates 0 additional candidates (run_reflect dedupes)."""
    settings = _settings(reflect_enabled=True, reflect_auto_refresh_enabled=True)
    factory = _factory(settings)
    with session_scope(factory) as session:
        fam = _fam(session)
        owner = _person(session, fam.id)
        e = _entity(session, family_id=fam.id)

        for _ in range(2):
            m = _mem(session, owner=owner.id, family_id=fam.id,
                     visibility=Visibility.PRIVATE_TO_PERSON)
            _mention(session, e.id, m.id)

        r1 = refresh_reflect_scopes(session, settings=settings)
        assert r1["candidates_created"] >= 1
        count1 = _count_candidates(session)

        r2 = refresh_reflect_scopes(session, settings=settings)
        assert r2["candidates_created"] == 0
        assert _count_candidates(session) == count1
    factory.kw["bind"].dispose()
