"""Tests for deterministic affect-aggregation belief extraction."""

from __future__ import annotations

import os

import pytest
from sqlalchemy import create_engine, select, text

from akasha.belief_extract import (
    MemorySentimentExtractor,
    deterministic_affect_extractions,
    normalize,
)
from akasha.db import make_session_factory, session_scope
from akasha.enums import MemoryStatus, MemoryType, SourceKind, Visibility
from akasha.models import (
    Family,
    Memory,
    MemoryEntity,
    MemoryEntityMention,
    MemoryJob,
    Person,
    SentimentBelief,
    SentimentBeliefCandidate,
    now_utc,
)
from akasha.service import _run_memory_job_handler, extract_beliefs_from_memory
from akasha.settings import Settings

_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)

_DB_TRUNCATE = text(
    "TRUNCATE memory_jobs, memory_entity_mentions, memory_relationships,"
    " memory_entities, memories, persons, families,"
    " sentiment_belief_candidate, sentiment_belief_evidence,"
    " sentiment_belief RESTART IDENTITY CASCADE"
)


@pytest.fixture(autouse=True)
def _truncate_affect_tables():
    url = os.environ.get("AKASHA_TEST_DATABASE_URL")
    if not url:
        yield
        return
    eng = create_engine(url)
    with eng.begin() as conn:
        conn.execute(_DB_TRUNCATE)
    eng.dispose()
    yield


def _make_settings(**kwargs) -> Settings:
    defaults = {"database_url": os.environ["AKASHA_TEST_DATABASE_URL"]}
    defaults.update(kwargs)
    return Settings(**defaults)


def _seed_family(session) -> Family:
    family = Family(display_name="Belief Affect Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id) -> Person:
    person = Person(display_name="Belief Affect Test Person", family_id=family_id)
    session.add(person)
    session.flush()
    return person


def _seed_memory(
    session,
    *,
    owner_person_id=None,
    family_id=None,
    visibility=Visibility.PRIVATE_TO_PERSON,
    valence=None,
    content="affect memory",
):
    memory = Memory(
        owner_person_id=owner_person_id,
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
    )
    session.add(memory)
    session.flush()
    return memory


def _seed_entity_mention(
    session,
    memory,
    *,
    entity_type: str,
    canonical_name: str,
) -> MemoryEntity:
    entity = MemoryEntity(
        entity_type=entity_type,
        canonical_name=canonical_name,
        family_id=memory.family_id,
    )
    session.add(entity)
    session.flush()
    session.add(
        MemoryEntityMention(
            entity_id=entity.id,
            memory_id=memory.id,
            source_text=canonical_name,
        )
    )
    session.flush()
    return entity


def _seed_job(session, memory) -> MemoryJob:
    job = MemoryJob(
        job_type="belief.extract",
        idempotency_key=f"belief.extract:{memory.id}",
        payload_json={"memory_id": str(memory.id)},
        run_after=now_utc(),
    )
    session.add(job)
    session.flush()
    return job


def _candidate_rows(session) -> list[SentimentBeliefCandidate]:
    return list(session.scalars(select(SentimentBeliefCandidate)).all())


def _belief_count(session) -> int:
    return len(list(session.scalars(select(SentimentBelief.id)).all()))


@_DB_SKIP
def test_memory_valence_none_returns_empty():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        memory = _seed_memory(session, family_id=family.id, valence=None)
        _seed_entity_mention(
            session, memory, entity_type="thing", canonical_name="genmaicha"
        )

        assert deterministic_affect_extractions(session, memory) == []
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_neutral_valence_below_threshold_returns_empty_even_with_mentions():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        memory = _seed_memory(session, family_id=family.id, valence=0.05)
        _seed_entity_mention(session, memory, entity_type="thing", canonical_name="tea")
        _seed_entity_mention(session, memory, entity_type="person", canonical_name="Alice")

        assert deterministic_affect_extractions(session, memory, threshold=0.15) == []
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_positive_valence_emits_distinct_positive_mentions():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        memory = _seed_memory(session, family_id=family.id, valence=0.7)
        _seed_entity_mention(session, memory, entity_type="thing", canonical_name="Tea")
        _seed_entity_mention(session, memory, entity_type="org", canonical_name="Cafe")
        _seed_entity_mention(session, memory, entity_type="person", canonical_name="Alice")

        results = deterministic_affect_extractions(session, memory)

        assert [(r.object, r.object_type, r.aspect, r.polarity) for r in results] == [
            ("Alice", "person", None, "positive"),
            ("Cafe", "thing", None, "positive"),
            ("Tea", "thing", None, "positive"),
        ]
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_negative_valence_emits_negative_polarity():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        memory = _seed_memory(session, family_id=family.id, valence=-0.4)
        _seed_entity_mention(session, memory, entity_type="thing", canonical_name="Coffee")

        results = deterministic_affect_extractions(session, memory)

        assert len(results) == 1
        assert results[0].polarity == "negative"
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_threshold_boundaries_are_inclusive():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        positive = _seed_memory(
            session, owner_person_id=owner.id, family_id=family.id, valence=0.15
        )
        negative = _seed_memory(
            session, owner_person_id=owner.id, family_id=family.id, valence=-0.15
        )
        _seed_entity_mention(session, positive, entity_type="thing", canonical_name="Matcha")
        _seed_entity_mention(session, negative, entity_type="thing", canonical_name="Sencha")

        pos_results = deterministic_affect_extractions(session, positive, threshold=0.15)
        neg_results = deterministic_affect_extractions(session, negative, threshold=0.15)

        assert [r.polarity for r in pos_results] == ["positive"]
        assert [r.polarity for r in neg_results] == ["negative"]
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_no_mentions_returns_empty():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        memory = _seed_memory(session, family_id=family.id, valence=0.8)

        assert deterministic_affect_extractions(session, memory) == []
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_entity_type_mapping_and_skips_preserve_person_object_type():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        memory = _seed_memory(session, family_id=family.id, valence=0.9)
        for entity_type, name in [
            ("place", "Kyoto"),
            ("org", "Akasha Labs"),
            ("event", "Tea Expo"),
            ("thing", "Kettle"),
            ("person", "Alice"),
            ("person_proxy", "Team Rocket"),
            ("uncertain", "Someone"),
            ("unknown_type", "Mystery"),
        ]:
            _seed_entity_mention(
                session, memory, entity_type=entity_type, canonical_name=name
            )

        results = deterministic_affect_extractions(session, memory)
        by_object = {r.object: r.object_type for r in results}

        assert by_object == {
            "Akasha Labs": "thing",
            "Alice": "person",
            "Kettle": "thing",
            "Kyoto": "thing",
            "Team Rocket": "person_proxy",
            "Tea Expo": "thing",
        }
        assert by_object["Alice"] == "person"
        assert by_object["Alice"] != "thing"
        assert "Someone" not in by_object
        assert "Mystery" not in by_object
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_dedupe_by_normalized_object_and_object_type():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        memory = _seed_memory(session, family_id=family.id, valence=0.9)
        _seed_entity_mention(session, memory, entity_type="thing", canonical_name=" Tea ")
        _seed_entity_mention(session, memory, entity_type="place", canonical_name="tea")
        _seed_entity_mention(session, memory, entity_type="person", canonical_name="Tea")

        results = deterministic_affect_extractions(session, memory)

        assert [(normalize(r.object), r.object_type) for r in results] == [
            ("tea", "person"),
            ("tea", "thing"),
        ]
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_stable_sort_is_deterministic_across_calls_and_insert_order():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        first = _seed_memory(session, family_id=family.id, valence=0.9)
        second = _seed_memory(session, family_id=family.id, valence=0.9)
        first_entities = [
            ("thing", "zeta"),
            ("person", "Alpha"),
            ("org", "Beta"),
        ]
        second_entities = list(reversed(first_entities))
        for entity_type, name in first_entities:
            _seed_entity_mention(
                session, first, entity_type=entity_type, canonical_name=f"{name} one"
            )
        for entity_type, name in second_entities:
            _seed_entity_mention(
                session, second, entity_type=entity_type, canonical_name=f"{name} two"
            )

        first_once = deterministic_affect_extractions(session, first)
        first_twice = deterministic_affect_extractions(session, first)
        second_results = deterministic_affect_extractions(session, second)

        assert [(r.object, r.object_type) for r in first_once] == [
            ("Alpha one", "person"),
            ("Beta one", "thing"),
            ("zeta one", "thing"),
        ]
        assert first_once == first_twice
        assert [(normalize(r.object), r.object_type) for r in second_results] == [
            ("alpha two", "person"),
            ("beta two", "thing"),
            ("zeta two", "thing"),
        ]
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_extract_beliefs_affect_private_thing_creates_pending_scoped_candidate():
    settings = _make_settings(
        belief_affect_extraction_enabled=True,
        belief_approval_policy="manual",
    )
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
            valence=0.8,
        )
        _seed_entity_mention(session, memory, entity_type="thing", canonical_name="Tea")

        results = extract_beliefs_from_memory(
            session,
            memory,
            settings=settings,
            memory_extractor=deterministic_affect_extractions,
        )

        assert len(results) == 1
        candidate = results[0]
        assert candidate.status == "pending"
        assert candidate.approved_belief_id is None
        assert candidate.source_memory_id == memory.id
        assert candidate.subject_person_id == owner.id
        assert candidate.object == "Tea"
        assert candidate.object_type == "thing"
        assert candidate.aspect is None
        assert candidate.polarity == "positive"
        assert candidate.visibility == memory.visibility
        assert candidate.owner_person_id == memory.owner_person_id
        assert candidate.family_id == memory.family_id
        assert _belief_count(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_handler_affect_flag_off_default_creates_no_candidates(monkeypatch):
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
            valence=0.8,
        )
        _seed_entity_mention(session, memory, entity_type="thing", canonical_name="Tea")
        job = _seed_job(session, memory)

        monkeypatch.setenv("AKASHA_BELIEF_EXTRACTION_ENABLED", "true")
        monkeypatch.setenv("AKASHA_BELIEF_AFFECT_EXTRACTION_ENABLED", "false")
        monkeypatch.setenv("AKASHA_EXTRACTION_ENVELOPE_ENABLED", "false")
        monkeypatch.setenv("AKASHA_BELIEF_EXTRACTOR_ENDPOINT", "")
        monkeypatch.setenv("AKASHA_BELIEF_EXTRACTOR_MODEL", "")

        _run_memory_job_handler(session, job)

        assert _candidate_rows(session) == []
        assert _belief_count(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_handler_affect_flag_on_creates_pending_candidate(monkeypatch):
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
            valence=0.8,
        )
        _seed_entity_mention(session, memory, entity_type="thing", canonical_name="Tea")
        job = _seed_job(session, memory)

        monkeypatch.setenv("AKASHA_BELIEF_EXTRACTION_ENABLED", "true")
        monkeypatch.setenv("AKASHA_BELIEF_AFFECT_EXTRACTION_ENABLED", "true")
        monkeypatch.setenv("AKASHA_BELIEF_AFFECT_VALENCE_THRESHOLD", "0.15")
        monkeypatch.setenv("AKASHA_BELIEF_APPROVAL_POLICY", "manual")
        monkeypatch.setenv("AKASHA_EXTRACTION_ENVELOPE_ENABLED", "false")
        monkeypatch.setenv("AKASHA_BELIEF_EXTRACTOR_ENDPOINT", "")
        monkeypatch.setenv("AKASHA_BELIEF_EXTRACTOR_MODEL", "")

        _run_memory_job_handler(session, job)

        candidates = _candidate_rows(session)
        assert len(candidates) == 1
        assert candidates[0].status == "pending"
        assert candidates[0].source_memory_id == memory.id
        assert candidates[0].visibility == memory.visibility
        assert candidates[0].owner_person_id == memory.owner_person_id
        assert candidates[0].family_id == memory.family_id
        assert candidates[0].object == "Tea"
        assert candidates[0].object_type == "thing"
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_affect_private_person_creates_manual_pending_interpersonal_candidate():
    settings = _make_settings(belief_affect_extraction_enabled=True)
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
            valence=0.8,
        )
        _seed_entity_mention(session, memory, entity_type="person", canonical_name="Alice")

        results = extract_beliefs_from_memory(
            session,
            memory,
            settings=settings,
            memory_extractor=deterministic_affect_extractions,
        )

        assert len(results) == 1
        candidate = results[0]
        assert candidate.object == "Alice"
        assert candidate.object_type == "person"
        assert candidate.status == "pending"
        assert candidate.approved_belief_id is None
        assert _belief_count(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_affect_visible_to_family_person_creates_no_interpersonal_candidate():
    settings = _make_settings(belief_affect_extraction_enabled=True)
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.VISIBLE_TO_FAMILY,
            valence=0.8,
        )
        _seed_entity_mention(session, memory, entity_type="person", canonical_name="Alice")

        results = extract_beliefs_from_memory(
            session,
            memory,
            settings=settings,
            memory_extractor=deterministic_affect_extractions,
        )

        assert results == []
        assert _candidate_rows(session) == []
        assert _belief_count(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_extract_beliefs_requires_exactly_one_extractor():
    settings = _make_settings()
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = _seed_memory(
            session,
            owner_person_id=owner.id,
            family_id=family.id,
            visibility=Visibility.PRIVATE_TO_PERSON,
            valence=0.8,
        )

        with pytest.raises(ValueError, match="provide exactly one"):
            extract_beliefs_from_memory(session, memory, settings=settings)

        def text_extractor(_content):
            return []

        def memory_extractor(_session, _memory):
            return []

        typed_memory_extractor: MemorySentimentExtractor = memory_extractor
        with pytest.raises(ValueError, match="provide exactly one"):
            extract_beliefs_from_memory(
                session,
                memory,
                settings=settings,
                extractor=text_extractor,
                memory_extractor=typed_memory_extractor,
            )
    factory.kw["bind"].dispose()
