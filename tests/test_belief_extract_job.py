"""Tests for belief extraction job plumbing — Phase 4 (A)-3 v1f-PLUMBING.

DISABLED-BY-DEFAULT: belief_extraction_enabled default False.
- flag OFF: remember_memory does NOT enqueue belief.extract; handler is no-op.
- flag ON: remember_memory enqueues; handler creates beliefs via mock extractor.
- default_sentiment_extractor PARSING (injected transport): valid JSON → parsed
  ExtractedSentiment list; malformed/non-2xx → [].
- backfill_belief_extraction: seeds N eligible + some ineligible → enqueues exactly
  eligible; re-run does not double-enqueue (idempotency_key).
- extractor None when disabled or endpoint/model missing.
"""

from __future__ import annotations

import json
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
from akasha.models import Family, Memory, MemoryJob, Person, now_utc
from akasha.schemas import ContextEnvelope, MemoryCreate
from akasha.service import (
    _run_memory_job_handler,
    backfill_belief_extraction,
    enqueue_belief_extraction,
    remember_memory,
)
from akasha.settings import Settings

# ── skipif marker for DB-backed tests only ──
_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)


# ── helpers ──


def _make_context(
    surface_context=SurfaceContext.PRIVATE_CLI,
    actor_person_id=None,
    family_id=None,
    platform="cli",
    context_id=None,
):
    return ContextEnvelope(
        caller_agent=CallerAgent.CODEX,
        persona=Persona.CODEX_WORKER,
        platform=platform,
        platform_user_id=None,
        actor_person_id=actor_person_id,
        family_id=family_id,
        surface_context=surface_context,
        context_id=context_id,
        purpose=Purpose.CHAT,
        repo_path=None,
    )


def _make_memory_payload(
    owner_person_id=None,
    family_id=None,
    visibility=Visibility.PRIVATE_TO_PERSON,
    platform="cli",
    context_id=None,
    content="test content",
):
    return MemoryCreate(
        owner_person_id=owner_person_id,
        family_id=family_id,
        platform=platform,
        memory_type=MemoryType.SEMANTIC_FACT,
        visibility=visibility,
        source=SourceKind.ASSERTED,
        context_id=context_id,
        content=content,
        confidence=1.0,
        importance=0.5,
        sensitivity=1,
    )


def _make_settings(**kwargs):
    defaults = {
        "database_url": os.environ.get("AKASHA_TEST_DATABASE_URL", ""),
        "belief_extraction_enabled": False,
        "belief_extractor_endpoint": None,
        "belief_extractor_model": None,
    }
    defaults.update(kwargs)
    return Settings(**defaults)


# ── DB fixture ──

_DB_TRUNCATE = text(
    "TRUNCATE memory_jobs, memories, persons, families,"
    " sentiment_belief_candidate, sentiment_belief_evidence,"
    " sentiment_belief RESTART IDENTITY CASCADE"
)


@pytest.fixture(autouse=True)
def _truncate_job_tables():
    url = os.environ.get("AKASHA_TEST_DATABASE_URL")
    if not url:
        yield
        return
    eng = create_engine(url)
    with eng.begin() as conn:
        conn.execute(_DB_TRUNCATE)
    eng.dispose()
    yield


def _seed_family(session) -> Family:
    family = Family(display_name="Belief Extract Job Test Family")
    session.add(family)
    session.flush()
    return family


def _seed_person(session, family_id) -> Person:
    person = Person(display_name="Belief Extract Job Person", family_id=family_id)
    session.add(person)
    session.flush()
    return person


def _count_jobs(session, job_type="belief.extract") -> int:
    rows = session.scalars(
        select(MemoryJob).where(MemoryJob.job_type == job_type)
    ).all()
    return len(rows)


# ── Test: flag OFF (default) ──


@_DB_SKIP
def test_flag_off_remember_does_not_enqueue():
    """remember_memory does NOT enqueue belief.extract when flag is off."""
    settings = _make_settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        context = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = _make_memory_payload(
            owner_person_id=owner.id,
            family_id=family.id,
            content="genmaicha|thing|taste|positive",
        )
        remember_memory(
            session, context, payload,
            belief_extraction_enabled=False,
        )
        assert _count_jobs(session) == 0
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_flag_off_handler_noop():
    """Handler for belief.extract is a no-op when flag is off (no beliefs)."""
    settings = _make_settings(
        database_url=os.environ["AKASHA_TEST_DATABASE_URL"],
        belief_extraction_enabled=False,
    )
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = Memory(
            owner_person_id=owner.id,
            family_id=family.id,
            platform="cli",
            memory_type=MemoryType.SEMANTIC_FACT,
            status=MemoryStatus.ACTIVE,
            visibility=Visibility.PRIVATE_TO_PERSON,
            source=SourceKind.ASSERTED,
            content="test thing is good",
            confidence=1.0,
            importance=0.5,
            sensitivity=1,
        )
        session.add(memory)
        session.flush()
        mid = memory.id

        # Create a job
        job = MemoryJob(
            job_type="belief.extract",
            idempotency_key=f"belief.extract:{mid}",
            payload_json={"memory_id": str(mid)},
            run_after=now_utc(),
        )
        session.add(job)
        session.flush()

        _run_memory_job_handler(session, job)

        # No beliefs created
        from akasha.models import SentimentBelief

        beliefs = list(session.scalars(select(SentimentBelief)))
        assert len(beliefs) == 0
    factory.kw["bind"].dispose()


# ── Test: flag ON ──


@_DB_SKIP
def test_flag_on_remember_enqueues():
    """remember_memory enqueues belief.extract when flag is on."""
    settings = _make_settings(
        database_url=os.environ["AKASHA_TEST_DATABASE_URL"],
        belief_extraction_enabled=True,
    )
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        context = _make_context(
            surface_context=SurfaceContext.PRIVATE_CLI,
            actor_person_id=owner.id,
            family_id=family.id,
        )
        payload = _make_memory_payload(
            owner_person_id=owner.id,
            family_id=family.id,
            content="genmaicha|thing|taste|positive",
        )
        remember_memory(
            session, context, payload,
            belief_extraction_enabled=True,
        )
        assert _count_jobs(session) == 1
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_flag_on_handler_creates_belief():
    """Handler creates a belief via extract_beliefs_from_memory (mock extractor)."""
    from akasha.belief_extract import ExtractedSentiment

    settings = _make_settings(
        database_url=os.environ["AKASHA_TEST_DATABASE_URL"],
        belief_extraction_enabled=True,
        belief_extractor_endpoint="http://localhost:0/v1/chat/completions",
        belief_extractor_model="test-model",
    )
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = Memory(
            owner_person_id=owner.id,
            family_id=family.id,
            platform="cli",
            memory_type=MemoryType.SEMANTIC_FACT,
            status=MemoryStatus.ACTIVE,
            visibility=Visibility.PRIVATE_TO_PERSON,
            source=SourceKind.ASSERTED,
            content="genmaicha|thing|taste|positive",
            confidence=1.0,
            importance=0.5,
            sensitivity=1,
        )
        session.add(memory)
        session.flush()
        mid = memory.id

        job = MemoryJob(
            job_type="belief.extract",
            idempotency_key=f"belief.extract:{mid}",
            payload_json={"memory_id": str(mid)},
            run_after=now_utc(),
        )
        session.add(job)
        session.flush()

        # Handler uses load_settings() which reads env vars.
        # Set AKASHA_BELIEF_EXTRACTION_ENABLED so it picks up the flag.
        import akasha.service as svc_mod

        original_settings = os.environ.get("AKASHA_BELIEF_EXTRACTION_ENABLED")
        os.environ["AKASHA_BELIEF_EXTRACTION_ENABLED"] = "true"
        # Also set endpoint/model so default_sentiment_extractor doesn't return None
        original_endpoint = os.environ.get("AKASHA_BELIEF_EXTRACTOR_ENDPOINT")
        original_model = os.environ.get("AKASHA_BELIEF_EXTRACTOR_MODEL")
        os.environ["AKASHA_BELIEF_EXTRACTOR_ENDPOINT"] = "http://localhost:0/v1/chat/completions"
        os.environ["AKASHA_BELIEF_EXTRACTOR_MODEL"] = "test-model"

        original_extractor = svc_mod.default_sentiment_extractor

        def mock_builder(_settings):
            def extractor(content: str) -> list[ExtractedSentiment]:
                return [
                    ExtractedSentiment(
                        object="genmaicha",
                        object_type="thing",
                        aspect="taste",
                        polarity="positive",
                    )
                ]

            return extractor

        svc_mod.default_sentiment_extractor = mock_builder
        try:
            _run_memory_job_handler(session, job)
        finally:
            svc_mod.default_sentiment_extractor = original_extractor
            if original_settings is None:
                os.environ.pop("AKASHA_BELIEF_EXTRACTION_ENABLED", None)
            else:
                os.environ["AKASHA_BELIEF_EXTRACTION_ENABLED"] = original_settings
            if original_endpoint is None:
                os.environ.pop("AKASHA_BELIEF_EXTRACTOR_ENDPOINT", None)
            else:
                os.environ["AKASHA_BELIEF_EXTRACTOR_ENDPOINT"] = original_endpoint
            if original_model is None:
                os.environ.pop("AKASHA_BELIEF_EXTRACTOR_MODEL", None)
            else:
                os.environ["AKASHA_BELIEF_EXTRACTOR_MODEL"] = original_model

        # Belief was created
        from akasha.models import SentimentBelief

        beliefs = list(session.scalars(select(SentimentBelief)))
        assert len(beliefs) >= 1
    factory.kw["bind"].dispose()


# ── Test: default_sentiment_extractor PARSING (no network) ──


def test_extractor_none_when_disabled():
    """Returns None when belief_extraction_enabled is False."""
    settings = _make_settings(belief_extraction_enabled=False)
    from akasha.belief_extract import default_sentiment_extractor

    assert default_sentiment_extractor(settings) is None


def test_extractor_none_when_endpoint_missing():
    """Returns None when endpoint or model is missing."""
    settings = _make_settings(
        belief_extraction_enabled=True,
        belief_extractor_endpoint=None,
        belief_extractor_model=None,
    )
    from akasha.belief_extract import default_sentiment_extractor

    assert default_sentiment_extractor(settings) is None

    settings = _make_settings(
        belief_extraction_enabled=True,
        belief_extractor_endpoint="http://localhost:0",
        belief_extractor_model=None,
    )
    assert default_sentiment_extractor(settings) is None

    settings = _make_settings(
        belief_extraction_enabled=True,
        belief_extractor_endpoint=None,
        belief_extractor_model="test",
    )
    assert default_sentiment_extractor(settings) is None


def test_extractor_parses_valid_json():
    """Injected transport returning valid chat-completions JSON → parsed list."""
    from akasha.belief_extract import default_sentiment_extractor

    canned_response = json.dumps({
        "choices": [{
            "message": {
                "content": json.dumps([
                    {
                        "object": "genmaicha", "object_type": "thing",
                        "aspect": "taste", "polarity": "positive",
                    },
                    {
                        "object": "matcha", "object_type": "thing",
                        "aspect": None, "polarity": "neutral",
                    },
                ])
            }
        }]
    })

    def fake_transport(_request, _body):
        return ("ok", canned_response.encode("utf-8"))

    settings = _make_settings(
        belief_extraction_enabled=True,
        belief_extractor_endpoint="http://localhost:0/v1/chat/completions",
        belief_extractor_model="test-model",
        belief_extractor_api_key="test-key",
    )
    extractor = default_sentiment_extractor(settings, transport=fake_transport)
    assert extractor is not None

    results = extractor("some content")
    assert len(results) == 2
    assert results[0].object == "genmaicha"
    assert results[0].object_type == "thing"
    assert results[0].aspect == "taste"
    assert results[0].polarity == "positive"
    assert results[1].object == "matcha"
    assert results[1].object_type == "thing"
    assert results[1].aspect is None
    assert results[1].polarity == "neutral"


def test_extractor_returns_empty_on_malformed_json():
    """Malformed/non-2xx response → [] (no raise)."""
    from akasha.belief_extract import default_sentiment_extractor

    # Non-2xx status
    def fake_transport_fail(_request, _body):
        return ("fail", b"not ok")

    settings = _make_settings(
        belief_extraction_enabled=True,
        belief_extractor_endpoint="http://localhost:0/v1/chat/completions",
        belief_extractor_model="test-model",
    )
    extractor = default_sentiment_extractor(settings, transport=fake_transport_fail)
    assert extractor is not None
    assert extractor("content") == []

    # Malformed JSON body
    def fake_transport_bad_json(_request, _body):
        return ("ok", b"not json")

    extractor2 = default_sentiment_extractor(settings, transport=fake_transport_bad_json)
    assert extractor2 is not None
    assert extractor2("content") == []

    # Valid JSON but no choices
    def fake_transport_no_choices(_request, _body):
        return ("ok", json.dumps({"choices": []}).encode("utf-8"))

    extractor3 = default_sentiment_extractor(settings, transport=fake_transport_no_choices)
    assert extractor3 is not None
    assert extractor3("content") == []

    # Valid JSON but message content is not valid JSON list
    def fake_transport_bad_content(_request, _body):
        return ("ok", json.dumps({
            "choices": [{"message": {"content": "not-a-list"}}]
        }).encode("utf-8"))

    extractor4 = default_sentiment_extractor(settings, transport=fake_transport_bad_content)
    assert extractor4 is not None
    assert extractor4("content") == []

    # Valid JSON but content is a dict not list
    def fake_transport_dict_content(_request, _body):
        return ("ok", json.dumps({
            "choices": [{"message": {"content": json.dumps({"x": 1})}}]
        }).encode("utf-8"))

    extractor5 = default_sentiment_extractor(settings, transport=fake_transport_dict_content)
    assert extractor5 is not None
    assert extractor5("content") == []

    # Missing required fields
    def fake_transport_bad_item(_request, _body):
        return ("ok", json.dumps({
            "choices": [{"message": {
                "content": json.dumps([
                    {"object": "", "object_type": "thing", "aspect": None, "polarity": "positive"},
                ])
            }}]
        }).encode("utf-8"))

    extractor6 = default_sentiment_extractor(settings, transport=fake_transport_bad_item)
    assert extractor6 is not None
    assert extractor6("content") == []


# ── Test: backfill_belief_extraction ──


@_DB_SKIP
def test_backfill_eligible_only():
    """backfill_belief_extraction enqueues exactly eligible memories."""
    settings = _make_settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)

        # Seed memories with varied eligibility
        # Eligible: ACTIVE, indexable visibility, has owner
        m1 = Memory(
            owner_person_id=owner.id, family_id=family.id, platform="cli",
            memory_type=MemoryType.SEMANTIC_FACT, status=MemoryStatus.ACTIVE,
            visibility=Visibility.PRIVATE_TO_PERSON, source=SourceKind.ASSERTED,
            content="eligible 1", confidence=1.0, importance=0.5, sensitivity=1,
        )
        m2 = Memory(
            owner_person_id=owner.id, family_id=family.id, platform="cli",
            memory_type=MemoryType.SEMANTIC_FACT, status=MemoryStatus.ACTIVE,
            visibility=Visibility.VISIBLE_TO_FAMILY, source=SourceKind.ASSERTED,
            content="eligible 2", confidence=1.0, importance=0.5, sensitivity=1,
        )
        # Ineligible: AGENT_ONLY visibility
        m3 = Memory(
            owner_person_id=owner.id, family_id=family.id, platform="cli",
            memory_type=MemoryType.SEMANTIC_FACT, status=MemoryStatus.ACTIVE,
            visibility=Visibility.VISIBLE_TO_AGENT_ONLY, source=SourceKind.ASSERTED,
            content="agent only", confidence=1.0, importance=0.5, sensitivity=1,
        )
        # Ineligible: no owner
        m4 = Memory(
            owner_person_id=None, family_id=family.id, platform="cli",
            memory_type=MemoryType.SEMANTIC_FACT, status=MemoryStatus.ACTIVE,
            visibility=Visibility.PRIVATE_TO_PERSON, source=SourceKind.ASSERTED,
            content="no owner", confidence=1.0, importance=0.5, sensitivity=1,
        )
        # Ineligible: not ACTIVE
        m5 = Memory(
            owner_person_id=owner.id, family_id=family.id, platform="cli",
            memory_type=MemoryType.SEMANTIC_FACT, status=MemoryStatus.DEPRECATED,
            visibility=Visibility.PRIVATE_TO_PERSON, source=SourceKind.ASSERTED,
            content="deprecated", confidence=1.0, importance=0.5, sensitivity=1,
        )
        session.add_all([m1, m2, m3, m4, m5])
        session.flush()

        count = backfill_belief_extraction(session)
        assert count == 2  # m1 and m2 eligible

        # Re-run: no double enqueue
        count2 = backfill_belief_extraction(session)
        assert count2 == 0

        # Verify only 2 jobs exist
        assert _count_jobs(session, "belief.extract") == 2
    factory.kw["bind"].dispose()


@_DB_SKIP
def test_backfill_limit():
    """backfill_belief_extraction respects limit."""
    settings = _make_settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)

        memories = []
        for i in range(5):
            m = Memory(
                owner_person_id=owner.id, family_id=family.id, platform="cli",
                memory_type=MemoryType.SEMANTIC_FACT, status=MemoryStatus.ACTIVE,
                visibility=Visibility.PRIVATE_TO_PERSON, source=SourceKind.ASSERTED,
                content=f"memory {i}", confidence=1.0, importance=0.5, sensitivity=1,
            )
            memories.append(m)
        session.add_all(memories)
        session.flush()

        count = backfill_belief_extraction(session, limit=3)
        assert count == 3
    factory.kw["bind"].dispose()


# ── Test: enqueue_belief_extraction direct ──


@_DB_SKIP
def test_enqueue_belief_extraction_idempotent():
    """enqueue_belief_extraction does not double-enqueue."""
    settings = _make_settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])
    factory = make_session_factory(settings)
    with session_scope(factory) as session:
        family = _seed_family(session)
        owner = _seed_person(session, family.id)
        memory = Memory(
            owner_person_id=owner.id, family_id=family.id, platform="cli",
            memory_type=MemoryType.SEMANTIC_FACT, status=MemoryStatus.ACTIVE,
            visibility=Visibility.PRIVATE_TO_PERSON, source=SourceKind.ASSERTED,
            content="test", confidence=1.0, importance=0.5, sensitivity=1,
        )
        session.add(memory)
        session.flush()

        enqueue_belief_extraction(session, memory)
        assert _count_jobs(session) == 1

        enqueue_belief_extraction(session, memory)
        assert _count_jobs(session) == 1  # idempotent
    factory.kw["bind"].dispose()


# ── Non-DB tests (always run) ──


def test_enqueue_belief_extraction_no_db():
    """enqueue_belief_extraction logic is testable without DB via the
    standalone function; DB tests cover integration."""
    # The function requires a session; covered by DB tests above.
    pass


def test_backfill_belief_extraction_no_db():
    """backfill_belief_extraction requires DB; covered by DB tests."""
    pass


# ── Fix 1: extractor catch-all ──


def test_extractor_catch_all_arbitrary_exception():
    """The extractor callable NEVER raises into the worker. A transport that
    raises an arbitrary Exception → callable returns []."""
    from akasha.belief_extract import default_sentiment_extractor

    settings = _make_settings(
        belief_extraction_enabled=True,
        belief_extractor_endpoint="http://localhost:0/v1/chat/completions",
        belief_extractor_model="test-model",
        belief_extractor_api_key="test-key",
    )

    def exploding_transport(_request, _body):
        raise RuntimeError("transport kaboom")

    extractor = default_sentiment_extractor(settings, transport=exploding_transport)
    assert extractor is not None
    result = extractor("any content")
    assert result == []


# ── Fix 2: enqueue best-effort ──


def test_enqueue_best_effort_connection_raises():
    """enqueue_belief_extraction does NOT propagate when the connection-level
    enqueue path raises (simulated broken session). The entire body is best-effort."""
    from unittest.mock import MagicMock

    from akasha.service import enqueue_belief_extraction

    # MagicMock exposes a connection attribute, so exercise the connection-level
    # savepoint branch used by SQLAlchemy sessions.
    mock_session = MagicMock()
    mock_session.connection.side_effect = RuntimeError("db broken")
    mock_memory = MagicMock()
    mock_memory.id = "00000000-0000-0000-0000-000000000000"

    # Must not raise — add_job_on_conflict swallows any infra error.
    enqueue_belief_extraction(mock_session, mock_memory)
    mock_session.connection.assert_called_once()
