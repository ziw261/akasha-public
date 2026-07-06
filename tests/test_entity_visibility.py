"""Privacy tests for item #1b: mention-derived entity visibility.

An entity is visible to caller C iff C can read >=1 memory that mentions it.
GROUP-A: an entity whose only mention is a private_to_person memory is invisible
to a non-owner via search_memory_entities, _get_visible_entity, and graph recall
(which gates every seed id through _get_visible_entity); visible to the owner.
Also covers §2.4 (no alias merge), §2.5 (upsert gate), §2.6 (first-mention).
"""
import os

import pytest
from sqlalchemy import create_engine, text

from akasha.db import make_session_factory, session_scope
from akasha.enums import (
    CallerAgent,
    MemoryType,
    Persona,
    Purpose,
    SourceKind,
    SurfaceContext,
    Visibility,
)
from akasha.models import Family, Memory, Person
from akasha.schemas import (
    ContextEnvelope,
    MemoryEntityCreate,
    MemoryEntityMentionCreate,
    MemoryEntitySearchRequest,
)
from akasha.service import (
    PolicyError,
    _get_visible_entity,
    create_memory_entity_mention,
    search_memory_entities,
    upsert_memory_entity,
)
from akasha.settings import Settings

_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)


# ── harness ──────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _truncate_tables():
    url = os.environ.get("AKASHA_TEST_DATABASE_URL")
    if not url:
        yield
        return
    eng = create_engine(url)
    with eng.begin() as conn:
        conn.execute(text(
            "TRUNCATE sentiment_belief_candidate, sentiment_belief_evidence,"
            " sentiment_belief, memory_relationships, memory_entity_mentions,"
            " memory_entities, memory_audit_log, memories, persons, families"
            " RESTART IDENTITY CASCADE"
        ))
    eng.dispose()
    yield


def _factory():
    return make_session_factory(Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"]))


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


def _seed_family(session):
    fam = Family(display_name="Test Family")
    session.add(fam)
    session.flush()
    return fam


def _seed_person(session, family_id):
    p = Person(display_name="p", family_id=family_id)
    session.add(p)
    session.flush()
    return p


def _seed_memory(session, owner_person_id, family_id, visibility):
    m = Memory(
        owner_person_id=owner_person_id,
        family_id=family_id,
        platform="cli",
        memory_type=MemoryType.SEMANTIC_FACT,
        status="active",
        visibility=visibility,
        source=SourceKind.ASSERTED,
        content="test memory",
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
    )
    session.add(m)
    session.flush()
    return m


def _make_entity_with_private_mention(session, ctx_owner, family, private_mem, name="acme"):
    """Create entity via owner upsert (mentionless), then attach its ONLY mention
    to a private_to_person memory owned by the owner. Returns the entity id."""
    entity = upsert_memory_entity(session, MemoryEntityCreate(
        context=ctx_owner, entity_type="org", canonical_name=name, family_id=family.id,
    ))
    # §2.6: first mention on a (mentionless) entity — attaches despite the entity
    # being invisible via the default-gated _get_visible_entity.
    create_memory_entity_mention(session, MemoryEntityMentionCreate(
        context=ctx_owner, entity_id=entity.id, memory_id=private_mem.id,
    ))
    return entity.id


# ── tests ────────────────────────────────────────────────────────────

@_DB_SKIP
def test_private_only_entity_invisible_to_non_owner():
    factory = _factory()
    with session_scope(factory) as session:
        fam = _seed_family(session)
        owner = _seed_person(session, fam.id)
        other = _seed_person(session, fam.id)
        ctx_owner = _ctx(owner.id, fam.id)
        ctx_other = _ctx(other.id, fam.id)

        priv = _seed_memory(session, owner.id, fam.id, Visibility.PRIVATE_TO_PERSON)
        eid = _make_entity_with_private_mention(session, ctx_owner, fam, priv)

        # Owner sees it (search + single-entity gate).
        owner_hits = search_memory_entities(session, MemoryEntitySearchRequest(
            context=ctx_owner, query="acme"))
        assert [e.id for e in owner_hits] == [eid]
        assert _get_visible_entity(session, ctx_owner, eid).id == eid

        # Non-owner family member: invisible via BOTH read paths (and thus via
        # graph recall, whose seed gating calls _get_visible_entity).
        other_hits = search_memory_entities(session, MemoryEntitySearchRequest(
            context=ctx_other, query="acme"))
        assert other_hits == []
        with pytest.raises(PolicyError):
            _get_visible_entity(session, ctx_other, eid)
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_family_mention_unlocks_visibility():
    """When the SAME entity later gets a family-scoped mention, the family sees it."""
    factory = _factory()
    with session_scope(factory) as session:
        fam = _seed_family(session)
        owner = _seed_person(session, fam.id)
        other = _seed_person(session, fam.id)
        ctx_owner = _ctx(owner.id, fam.id)
        ctx_other = _ctx(other.id, fam.id)

        priv = _seed_memory(session, owner.id, fam.id, Visibility.PRIVATE_TO_PERSON)
        eid = _make_entity_with_private_mention(session, ctx_owner, fam, priv)

        # Initially invisible to the family member.
        with pytest.raises(PolicyError):
            _get_visible_entity(session, ctx_other, eid)

        # A family-visible memory now mentions the same entity.
        fam_mem = _seed_memory(session, owner.id, fam.id, Visibility.VISIBLE_TO_FAMILY)
        create_memory_entity_mention(session, MemoryEntityMentionCreate(
            context=ctx_owner, entity_id=eid, memory_id=fam_mem.id))

        # Now the family member CAN see it.
        assert _get_visible_entity(session, ctx_other, eid).id == eid
        hits = search_memory_entities(session, MemoryEntitySearchRequest(
            context=ctx_other, query="acme"))
        assert [e.id for e in hits] == [eid]
        # §2.4: no private-derived aliases accumulated on the shared row.
        assert _get_visible_entity(session, ctx_other, eid).aliases_json == []
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_upsert_gate_blocks_non_owner_on_private_only_entity():
    """§2.5: upsert on an existing row whose only mention is another's private
    memory raises for a non-owner (no echo, no merge); owner + mentionless OK."""
    factory = _factory()
    with session_scope(factory) as session:
        fam = _seed_family(session)
        owner = _seed_person(session, fam.id)
        other = _seed_person(session, fam.id)
        ctx_owner = _ctx(owner.id, fam.id)
        ctx_other = _ctx(other.id, fam.id)

        priv = _seed_memory(session, owner.id, fam.id, Visibility.PRIVATE_TO_PERSON)
        _make_entity_with_private_mention(session, ctx_owner, fam, priv, name="acme")

        # Non-owner upsert of the SAME name → existing row, no readable mention → blocked.
        with pytest.raises(PolicyError):
            upsert_memory_entity(session, MemoryEntityCreate(
                context=ctx_other, entity_type="org", canonical_name="acme",
                family_id=fam.id, aliases=["leak-probe"]))

        # Owner upsert of the same name → allowed (owner can read the mention).
        got = upsert_memory_entity(session, MemoryEntityCreate(
            context=ctx_owner, entity_type="org", canonical_name="acme",
            family_id=fam.id, aliases=["owner-alias"]))
        assert "owner-alias" in got.aliases_json

        # Mentionless curation entity: create then re-upsert both work for anyone.
        created = upsert_memory_entity(session, MemoryEntityCreate(
            context=ctx_other, entity_type="thing", canonical_name="widget",
            family_id=fam.id))
        again = upsert_memory_entity(session, MemoryEntityCreate(
            context=ctx_other, entity_type="thing", canonical_name="widget",
            family_id=fam.id, aliases=["w"]))
        assert again.id == created.id
        assert "w" in again.aliases_json
    factory.kw["bind"].dispose()
