"""Tests for item #4 Reflect v1 (scope-homogeneous, candidate-only, default-OFF).

GROUP-A crux: the scope-exact loader never crosses scopes, and the §3.5 reflect
read gate is at least as strong as source-memory readability (all members
readable, fail-closed). Reflect only ever INSERTs pending candidates.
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
from akasha.reflect import ReflectWorkItem, run_reflect
from akasha.schemas import ContextEnvelope
from akasha.service import _can_read_candidate_full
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


def _settings(reflect_enabled: bool):
    return Settings(
        database_url=os.environ["AKASHA_TEST_DATABASE_URL"],
        reflect_enabled=reflect_enabled,
    )


def _factory(reflect_enabled=True):
    return make_session_factory(_settings(reflect_enabled))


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
    # platform="cli" to match the seeded memories' exact scope tuple.
    return ReflectWorkItem(visibility=Visibility.VISIBLE_TO_FAMILY, family_id=fam.id,
                           platform="cli")


def _count_candidates(session):
    return len(list(session.scalars(select(MemoryCandidate.id)).all()))


# ── tests ────────────────────────────────────────────────────────────

@_DB_SKIP
def test_disabled_is_noop():
    factory = _factory(reflect_enabled=False)
    with session_scope(factory) as session:
        fam = _fam(session)
        e = _entity(session, family_id=fam.id)
        for _ in range(2):
            m = _mem(session, family_id=fam.id, visibility=Visibility.VISIBLE_TO_FAMILY)
            _mention(session, e.id, m.id)
        res = run_reflect(session, _fam_work_item(fam), settings=_settings(False))
        assert res.candidates_created == 0
        assert _count_candidates(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_clusters_related_memories():
    factory = _factory()
    with session_scope(factory) as session:
        fam = _fam(session)
        e = _entity(session, family_id=fam.id)
        mems = []
        for _ in range(2):
            m = _mem(session, family_id=fam.id, visibility=Visibility.VISIBLE_TO_FAMILY,
                     sensitivity=3)
            _mention(session, e.id, m.id)
            mems.append(m)

        res = run_reflect(session, _fam_work_item(fam), settings=_settings(True))
        assert res.candidates_created == 1
        assert _count_candidates(session) == 1

        cand = session.scalar(select(MemoryCandidate))
        assert cand.status == "pending"
        assert cand.visibility == Visibility.VISIBLE_TO_FAMILY
        assert cand.family_id == fam.id
        assert cand.owner_person_id is None
        assert cand.reason == "reflect:related_by_entity"
        # generic content — NO entity name.
        assert "acme" not in cand.content
        md = cand.metadata_json
        assert md["reflect"] is True
        assert md["entity_id"] == str(e.id)
        assert sorted(md["member_memory_ids"]) == sorted(str(m.id) for m in mems)
        assert "member_fingerprint" in md
        assert cand.sensitivity == 3  # max member sensitivity
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_single_mention_no_candidate():
    factory = _factory()
    with session_scope(factory) as session:
        fam = _fam(session)
        e = _entity(session, family_id=fam.id)
        m = _mem(session, family_id=fam.id, visibility=Visibility.VISIBLE_TO_FAMILY)
        _mention(session, e.id, m.id)
        # a second family memory that mentions NOTHING
        _mem(session, family_id=fam.id, visibility=Visibility.VISIBLE_TO_FAMILY)
        res = run_reflect(session, _fam_work_item(fam), settings=_settings(True))
        assert res.candidates_created == 0
        assert _count_candidates(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_idempotent_rerun():
    factory = _factory()
    with session_scope(factory) as session:
        fam = _fam(session)
        e = _entity(session, family_id=fam.id)
        for _ in range(2):
            m = _mem(session, family_id=fam.id, visibility=Visibility.VISIBLE_TO_FAMILY)
            _mention(session, e.id, m.id)
        r1 = run_reflect(session, _fam_work_item(fam), settings=_settings(True))
        assert r1.candidates_created == 1
        r2 = run_reflect(session, _fam_work_item(fam), settings=_settings(True))
        assert r2.candidates_created == 0  # pending suppresses
        assert _count_candidates(session) == 1
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_private_work_item_requires_owner():
    factory = _factory()
    with session_scope(factory) as session:
        fam = _fam(session)
        e = _entity(session, family_id=fam.id)
        owner = _person(session, fam.id)
        for _ in range(2):
            m = _mem(session, owner=owner.id, family_id=fam.id,
                     visibility=Visibility.PRIVATE_TO_PERSON)
            _mention(session, e.id, m.id)
        # Private work item WITHOUT owner_person_id → refuse (no candidates).
        bad = ReflectWorkItem(visibility=Visibility.PRIVATE_TO_PERSON, family_id=fam.id)
        res = run_reflect(session, bad, settings=_settings(True))
        assert res.candidates_created == 0
        assert _count_candidates(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_scope_exact_isolation_group_a():
    """The scope-exact loader never crosses scopes: the SAME entity is mentioned
    by family + private(A) + private(B) memories; a family work item consolidates
    ONLY the family members; a private(A) work item ONLY A's private ones."""
    factory = _factory()
    with session_scope(factory) as session:
        fam = _fam(session)
        a = _person(session, fam.id)
        b = _person(session, fam.id)
        e = _entity(session, family_id=fam.id)

        fam_mems = []
        for _ in range(2):
            m = _mem(session, family_id=fam.id, visibility=Visibility.VISIBLE_TO_FAMILY)
            _mention(session, e.id, m.id)
            fam_mems.append(m)
        a_mems = []
        for _ in range(2):
            m = _mem(session, owner=a.id, family_id=fam.id,
                     visibility=Visibility.PRIVATE_TO_PERSON)
            _mention(session, e.id, m.id)
            a_mems.append(m)
        for _ in range(2):  # B's private — must never appear
            m = _mem(session, owner=b.id, family_id=fam.id,
                     visibility=Visibility.PRIVATE_TO_PERSON)
            _mention(session, e.id, m.id)

        # Family work item → only family members.
        run_reflect(session, _fam_work_item(fam), settings=_settings(True))
        fam_cand = session.scalar(
            select(MemoryCandidate).where(
                MemoryCandidate.visibility == Visibility.VISIBLE_TO_FAMILY))
        assert sorted(fam_cand.metadata_json["member_memory_ids"]) == sorted(
            str(m.id) for m in fam_mems)

        # Private(A) work item → only A's private members.
        wi_a = ReflectWorkItem(visibility=Visibility.PRIVATE_TO_PERSON,
                               owner_person_id=a.id, family_id=fam.id, platform="cli")
        run_reflect(session, wi_a, settings=_settings(True))
        a_cand = session.scalar(
            select(MemoryCandidate).where(
                MemoryCandidate.visibility == Visibility.PRIVATE_TO_PERSON,
                MemoryCandidate.owner_person_id == a.id))
        assert a_cand is not None
        assert sorted(a_cand.metadata_json["member_memory_ids"]) == sorted(
            str(m.id) for m in a_mems)
        # A's candidate is owner-scoped; family candidate never references A's private ids.
        assert set(fam_cand.metadata_json["member_memory_ids"]).isdisjoint(
            str(m.id) for m in a_mems)
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_reflect_read_gate_all_members_readable():
    """§3.5: a reflect candidate is readable only if the caller can read EVERY
    member memory (fail-closed). Hand-crafted candidate isolates the gate."""
    factory = _factory()
    with session_scope(factory) as session:
        fam = _fam(session)
        a = _person(session, fam.id)
        b = _person(session, fam.id)
        mf = _mem(session, family_id=fam.id, visibility=Visibility.VISIBLE_TO_FAMILY)
        mp = _mem(session, owner=a.id, family_id=fam.id,
                  visibility=Visibility.PRIVATE_TO_PERSON)  # only A can read

        # Family-scope reflect candidate whose lineage includes A's private memory.
        cand = MemoryCandidate(
            family_id=fam.id, visibility=Visibility.VISIBLE_TO_FAMILY,
            memory_type=MemoryType.SEMANTIC_FACT, source=SourceKind.INFERRED,
            content="2 memories in this scope are related through a shared entity.",
            confidence=0.5, importance=0.5, sensitivity=1,
            reason="reflect:related_by_entity", status="pending",
            metadata_json={"reflect": True, "reflect_key": "related_by_entity",
                           "member_memory_ids": [str(mf.id), str(mp.id)]},
        )
        session.add(cand)
        session.flush()

        ctx_a = _ctx(a.id, fam.id)
        ctx_b = _ctx(b.id, fam.id)
        # A can read both members → candidate readable.
        assert _can_read_candidate_full(session, ctx_a, cand) is True
        # B cannot read A's private member → candidate NOT readable (the leak the
        # scope-only gate would have allowed).
        assert _can_read_candidate_full(session, ctx_b, cand) is False
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_reflect_read_gate_fail_closed_on_bad_metadata():
    """Malformed/empty lineage → unreadable (fail-closed)."""
    factory = _factory()
    with session_scope(factory) as session:
        fam = _fam(session)
        a = _person(session, fam.id)
        ctx_a = _ctx(a.id, fam.id)

        empty = MemoryCandidate(
            family_id=fam.id, visibility=Visibility.VISIBLE_TO_FAMILY,
            memory_type=MemoryType.SEMANTIC_FACT, source=SourceKind.INFERRED,
            content="x", confidence=0.5, importance=0.5, sensitivity=1,
            reason="reflect:related_by_entity", status="pending",
            metadata_json={"reflect": True, "member_memory_ids": []},
        )
        session.add(empty)
        session.flush()
        assert _can_read_candidate_full(session, ctx_a, empty) is False

        missing = MemoryCandidate(
            family_id=fam.id, visibility=Visibility.VISIBLE_TO_FAMILY,
            memory_type=MemoryType.SEMANTIC_FACT, source=SourceKind.INFERRED,
            content="x", confidence=0.5, importance=0.5, sensitivity=1,
            reason="reflect:related_by_entity", status="pending",
            metadata_json={"reflect": True},  # no member_memory_ids
        )
        session.add(missing)
        session.flush()
        assert _can_read_candidate_full(session, ctx_a, missing) is False

        # Non-dict metadata → fail-closed (§3.5).
        nondict = MemoryCandidate(
            family_id=fam.id, visibility=Visibility.VISIBLE_TO_FAMILY,
            memory_type=MemoryType.SEMANTIC_FACT, source=SourceKind.INFERRED,
            content="x", confidence=0.5, importance=0.5, sensitivity=1,
            reason="reflect:related_by_entity", status="pending",
            metadata_json=None,
        )
        session.add(nondict)
        session.flush()
        assert _can_read_candidate_full(session, ctx_a, nondict) is False
    factory.kw["bind"].dispose()
