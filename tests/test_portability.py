from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import LargeBinary, create_engine, func, select, text
from sqlalchemy.exc import IntegrityError

from akasha.db import make_session_factory, session_scope
from akasha.enums import (
    BeliefState,
    MemoryStatus,
    MemoryType,
    Polarity,
    SourceKind,
    ValidTimeBasis,
    Visibility,
)
from akasha.models import (
    Episode,
    Family,
    Memory,
    MemoryCandidate,
    MemoryConflict,
    MemoryEntity,
    MemoryEntityMention,
    MemorySource,
    Person,
    PersonIdentity,
    SentimentBelief,
    SentimentBeliefCandidate,
    SentimentBeliefEvidence,
    TemporaryAccessGrant,
)
from akasha.portability import (
    EXPORT_TABLES,
    SCHEMA_VERSION,
    _coerce_row,
    _coerce_value,
    _serialize_value,
    export_database,
    import_database,
)
from akasha.settings import Settings

_DB_SKIP = pytest.mark.skipif(
    not os.environ.get("AKASHA_TEST_DATABASE_URL"),
    reason="AKASHA_TEST_DATABASE_URL is not set",
)

_TRUNCATE_EXPORT_TABLES = text(
    f"TRUNCATE {', '.join(table_name for table_name, _ in EXPORT_TABLES)} "
    "RESTART IDENTITY CASCADE"
)

_NOW = datetime(2026, 2, 3, 4, 5, 6, tzinfo=UTC)


def _id(value: int) -> uuid.UUID:
    return uuid.UUID(int=value)


def _column_type(model_class, column_name: str):
    return model_class.__table__.columns[column_name].type


def _write_dump(path, *, schema_version=SCHEMA_VERSION, tables=None) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": schema_version,
                "exported_at": _NOW.isoformat(),
                "tables": {} if tables is None else tables,
            }
        ),
        encoding="utf-8",
    )


def _read_tables(path):
    return json.loads(path.read_text(encoding="utf-8"))["tables"]


def _make_settings() -> Settings:
    return Settings(database_url=os.environ["AKASHA_TEST_DATABASE_URL"])


def _truncate_export_tables() -> None:
    engine = create_engine(os.environ["AKASHA_TEST_DATABASE_URL"])
    try:
        with engine.begin() as connection:
            connection.execute(_TRUNCATE_EXPORT_TABLES)
    finally:
        engine.dispose()


@pytest.fixture()
def db_factory():
    _truncate_export_tables()
    factory = make_session_factory(_make_settings())
    try:
        yield factory
    finally:
        factory.kw["bind"].dispose()
        _truncate_export_tables()


def _zero_counts() -> dict[str, int]:
    return {table_name: 0 for table_name, _ in EXPORT_TABLES}


def _roundtrip_expected_counts() -> dict[str, int]:
    expected = _zero_counts()
    expected.update(
        {
            "families": 1,
            "persons": 1,
            "person_identities": 1,
            "episodes": 1,
            "memories": 2,
            "memory_sources": 1,
            "memory_entities": 1,
            "memory_entity_mentions": 1,
            "memory_candidates": 1,
            "memory_conflicts": 1,
            "temporary_access_grants": 1,
            "sentiment_belief": 1,
            "sentiment_belief_evidence": 1,
            "sentiment_belief_candidate": 1,
        }
    )
    return expected


def _row_counts(session) -> dict[str, int]:
    return {
        table_name: session.scalar(select(func.count()).select_from(model_class))
        for table_name, model_class in EXPORT_TABLES
    }


def _seed_representative_rows(session) -> dict[str, uuid.UUID]:
    ids = {
        "family": _id(1),
        "person": _id(2),
        "identity": _id(3),
        "episode": _id(4),
        "memory": _id(5),
        "memory_source": _id(6),
        "entity": _id(7),
        "mention": _id(8),
        "belief": _id(9),
        "evidence": _id(10),
        "candidate": _id(11),
        "memory_candidate": _id(12),
        "memory_conflict": _id(13),
        "temporary_access_grant": _id(14),
        "memory2": _id(15),
    }

    family = Family(
        id=ids["family"],
        display_name="Portability Test Family",
        created_at=_NOW,
        updated_at=_NOW,
    )
    person = Person(
        id=ids["person"],
        family_id=family.id,
        display_name="Portability Test Person",
        created_at=_NOW,
        updated_at=_NOW,
    )
    identity = PersonIdentity(
        id=ids["identity"],
        person_id=person.id,
        platform="cli",
        platform_user_id="portability-user",
        display_name="Portability User",
        created_at=_NOW,
    )
    episode = Episode(
        id=ids["episode"],
        actor_person_id=person.id,
        platform="cli",
        context_id="portable-context",
        source_ref="portable-log-1",
        content="Sam said sencha tastes grassy.",
        metadata_json={"source": "unit-test", "sequence": [1, 2]},
        created_at=_NOW,
        expires_at=None,
    )
    memory = Memory(
        id=ids["memory"],
        owner_person_id=person.id,
        family_id=family.id,
        platform="cli",
        memory_type=MemoryType.SEMANTIC_FACT,
        status=MemoryStatus.ACTIVE,
        visibility=Visibility.VISIBLE_TO_FAMILY,
        source=SourceKind.ASSERTED,
        domain="taste",
        context_id="portable-context",
        project_ref="akasha",
        content="Sam likes grassy sencha.",
        confidence=0.9,
        importance=0.7,
        sensitivity=2,
        event_date=_NOW,
        valid_from=_NOW,
        valence=0.75,
        arousal=0.2,
        dominance=0.4,
        salience_weight=0.3,
        unresolved=False,
        metadata_json={"tags": ["tea"], "nested": {"ok": True}},
        created_at=_NOW,
        updated_at=_NOW,
    )
    memory_source = MemorySource(
        id=ids["memory_source"],
        memory_id=memory.id,
        episode_id=episode.id,
        created_at=_NOW,
    )
    entity = MemoryEntity(
        id=ids["entity"],
        entity_type="beverage",
        canonical_name="sencha",
        family_id=family.id,
        aliases_json=["green tea"],
        metadata_json={"caffeinated": True},
        created_at=_NOW,
        updated_at=_NOW,
    )
    mention = MemoryEntityMention(
        id=ids["mention"],
        entity_id=entity.id,
        memory_id=memory.id,
        source_text="sencha",
        created_at=_NOW,
    )
    belief = SentimentBelief(
        id=ids["belief"],
        subject_person_id=person.id,
        object="sencha",
        aspect="taste",
        visibility=Visibility.VISIBLE_TO_FAMILY,
        owner_person_id=None,
        family_id=family.id,
        platform="cli",
        context_id="portable-context",
        project_ref="akasha",
        conf_pos=0.8,
        conf_neg=0.1,
        conf_neu=0.1,
        weight=0.7,
        entropy=0.25,
        object_type="thing",
        summary="likes grassy sencha",
        reason="seeded portability belief",
        state=BeliefState.ACTIVE,
        created_at=_NOW,
        updated_at=_NOW,
    )
    evidence = SentimentBeliefEvidence(
        id=ids["evidence"],
        belief_id=belief.id,
        source_memory_id=memory.id,
        polarity=Polarity.POSITIVE,
        weight=1.25,
        valid_from=_NOW,
        valid_to=None,
        valid_time_basis=ValidTimeBasis.SOURCE_MEMORY_EVENT_DATE,
        created_at=_NOW,
    )
    candidate = SentimentBeliefCandidate(
        id=ids["candidate"],
        subject_person_id=person.id,
        object="sencha",
        aspect="taste",
        source_memory_id=memory.id,
        polarity=Polarity.POSITIVE,
        weight=1.25,
        visibility=Visibility.VISIBLE_TO_FAMILY,
        owner_person_id=None,
        family_id=family.id,
        platform="cli",
        context_id="portable-context",
        project_ref="akasha",
        object_type="thing",
        summary="candidate likes grassy sencha",
        reason="seeded candidate",
        status="pending",
        approved_belief_id=None,
        resolved_at=None,
        created_at=_NOW,
        updated_at=_NOW,
    )
    memory2 = Memory(
        id=ids["memory2"],
        owner_person_id=person.id,
        family_id=family.id,
        platform="cli",
        memory_type=MemoryType.SEMANTIC_FACT,
        status=MemoryStatus.ACTIVE,
        visibility=Visibility.VISIBLE_TO_FAMILY,
        source=SourceKind.ASSERTED,
        content="Sam dislikes bitter sencha.",
        confidence=0.9,
        importance=0.5,
        sensitivity=2,
        valence=-0.5,
        metadata_json={},
        created_at=_NOW,
        updated_at=_NOW,
    )
    memory_candidate = MemoryCandidate(
        id=ids["memory_candidate"],
        owner_person_id=person.id,
        family_id=family.id,
        platform="cli",
        memory_type=MemoryType.SEMANTIC_FACT,
        visibility=Visibility.VISIBLE_TO_FAMILY,
        source=SourceKind.INFERRED,
        content="candidate: Sam drinks sencha in the morning.",
        status="pending",
        created_at=_NOW,
        updated_at=_NOW,
    )
    memory_conflict = MemoryConflict(
        id=ids["memory_conflict"],
        memory_id=memory.id,
        conflicts_with_memory_id=memory2.id,
        status="open",
        reason="seeded conflict",
        created_at=_NOW,
    )
    temporary_access_grant = TemporaryAccessGrant(
        id=ids["temporary_access_grant"],
        subject_agent="codex",
        actor_person_id=person.id,
        memory_scope="visible_to_family",
        memory_type="any",
        purpose="any",
        expires_at=_NOW,
        grantor_person_id=person.id,
        reason="seeded grant",
        created_at=_NOW,
    )

    session.add(family)
    session.flush()
    session.add(person)
    session.flush()
    session.add_all([identity, episode])
    session.flush()
    session.add_all([memory, memory2, entity])
    session.flush()
    session.add_all(
        [memory_source, mention, belief, candidate, memory_candidate,
         temporary_access_grant]
    )
    session.flush()
    session.add_all([evidence, memory_conflict])
    session.flush()
    return ids


def _memory_row(memory_id, **overrides):
    row = {
        "id": str(memory_id),
        "owner_person_id": None,
        "family_id": None,
        "platform": "cli",
        "memory_type": MemoryType.SEMANTIC_FACT.value,
        "status": MemoryStatus.ACTIVE.value,
        "visibility": Visibility.PRIVATE_TO_PERSON.value,
        "source": SourceKind.ASSERTED.value,
        "content": "portable memory",
        "confidence": 1.0,
        "importance": 0.5,
        "sensitivity": 1,
        "access_count": 0,
        "reinforcement_count": 0,
        "salience_weight": 0.0,
        "unresolved": False,
        "metadata_json": {},
        "created_at": _NOW.isoformat(),
        "updated_at": _NOW.isoformat(),
    }
    row.update(overrides)
    return row


def test_serialize_value_json_safe_types_and_unsupported_type():
    uid = _id(100)
    assert _serialize_value(uid) == str(uid)
    assert _serialize_value(_NOW) == _NOW.isoformat()

    passthrough_values = [1, 1.5, "value", True, False, None, {"a": [1]}, ["x"]]
    for value in passthrough_values:
        assert _serialize_value(value) is value

    with pytest.raises(TypeError, match="Unsupported type"):
        _serialize_value({1, 2, 3})

    with pytest.raises(TypeError, match="Unsupported type"):
        _serialize_value(object())


def test_coerce_value_uses_model_column_types():
    uid = _id(101)
    coerced_uuid = _coerce_value(str(uid), _column_type(Memory, "id"))
    assert coerced_uuid == uid
    assert isinstance(coerced_uuid, uuid.UUID)
    assert _coerce_value(uid, _column_type(Memory, "id")) is uid

    z_datetime = _coerce_value("2026-02-03T04:05:06Z", _column_type(Memory, "created_at"))
    assert z_datetime == _NOW
    assert z_datetime.tzinfo is not None

    offset_datetime = _coerce_value(_NOW.isoformat(), _column_type(Memory, "updated_at"))
    assert offset_datetime == _NOW
    assert offset_datetime.tzinfo is not None

    assert _coerce_value({"nested": [1]}, _column_type(Memory, "metadata_json")) == {
        "nested": [1]
    }
    assert _coerce_value(["green tea"], _column_type(MemoryEntity, "aliases_json")) == [
        "green tea"
    ]
    assert _coerce_value("sencha", _column_type(SentimentBelief, "object")) == "sencha"
    assert _coerce_value("content", _column_type(Memory, "content")) == "content"
    assert _coerce_value(2, _column_type(Memory, "sensitivity")) == 2
    assert _coerce_value(0.9, _column_type(Memory, "confidence")) == 0.9
    assert _coerce_value(False, _column_type(Memory, "unresolved")) is False
    assert _coerce_value(None, LargeBinary()) is None

    with pytest.raises(TypeError, match="Unsupported column type"):
        _coerce_value("abc", LargeBinary())


def test_coerce_row_only_present_model_columns():
    uid = _id(102)
    row = {
        "id": str(uid),
        "content": "known content",
        "created_at": _NOW.isoformat(),
        "unknown": "dropped",
    }

    coerced = _coerce_row(Memory, row)

    assert coerced == {
        "id": uid,
        "content": "known content",
        "created_at": _NOW,
    }


def test_import_database_rejects_wrong_schema_version(tmp_path):
    dump_path = tmp_path / "bad-schema.json"
    _write_dump(dump_path, schema_version=SCHEMA_VERSION + 1)

    with pytest.raises(ValueError, match="Unsupported schema_version"):
        import_database(object(), dump_path)


@pytest.mark.parametrize("tables", [None, [], "not-a-mapping"])
def test_import_database_rejects_non_dict_tables(tmp_path, tables):
    dump_path = tmp_path / "bad-tables.json"
    dump_path.write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "tables": tables}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="'tables' must be a mapping"):
        import_database(object(), dump_path)


@_DB_SKIP
def test_export_import_roundtrip_is_deterministic_and_faithful(db_factory, tmp_path):
    first_dump = tmp_path / "first.json"
    second_dump = tmp_path / "second.json"
    expected_counts = _roundtrip_expected_counts()

    with session_scope(db_factory) as session:
        _seed_representative_rows(session)
        first_summary = export_database(session, first_dump)

    first_tables = _read_tables(first_dump)
    assert first_summary == expected_counts

    _truncate_export_tables()

    with session_scope(db_factory) as session:
        import_database(session, first_dump)
        second_summary = export_database(session, second_dump)

    assert second_summary == expected_counts
    assert _read_tables(second_dump) == first_tables


@_DB_SKIP
def test_import_preserves_memory_and_belief_ids(db_factory, tmp_path):
    dump_path = tmp_path / "portable.json"

    with session_scope(db_factory) as session:
        ids = _seed_representative_rows(session)
        export_database(session, dump_path)

    _truncate_export_tables()

    with session_scope(db_factory) as session:
        import_database(session, dump_path)
        assert session.get(Memory, ids["memory"]).id == ids["memory"]
        assert session.get(SentimentBelief, ids["belief"]).id == ids["belief"]
        assert session.get(SentimentBeliefEvidence, ids["evidence"]).id == ids["evidence"]
        assert session.get(SentimentBeliefCandidate, ids["candidate"]).id == ids["candidate"]


@_DB_SKIP
def test_import_is_idempotent_on_existing_rows(db_factory, tmp_path):
    dump_path = tmp_path / "portable.json"
    expected_counts = _roundtrip_expected_counts()

    with session_scope(db_factory) as session:
        _seed_representative_rows(session)
        export_database(session, dump_path)

    _truncate_export_tables()

    with session_scope(db_factory) as session:
        import_database(session, dump_path)
        counts_after_first_import = _row_counts(session)

    with session_scope(db_factory) as session:
        second_summary = import_database(session, dump_path)
        counts_after_second_import = _row_counts(session)

    assert counts_after_first_import == expected_counts
    assert second_summary == _zero_counts()
    assert counts_after_second_import == counts_after_first_import


@_DB_SKIP
def test_memory_self_foreign_keys_roundtrip_in_single_import(db_factory, tmp_path):
    dump_path = tmp_path / "self-fk.json"
    old_id = _id(200)
    new_id = _id(201)

    with session_scope(db_factory) as session:
        old_memory = Memory(
            id=old_id,
            memory_type=MemoryType.SEMANTIC_FACT,
            status=MemoryStatus.DEPRECATED,
            visibility=Visibility.PRIVATE_TO_PERSON,
            source=SourceKind.ASSERTED,
            content="old preference",
            created_at=_NOW,
            updated_at=_NOW,
        )
        new_memory = Memory(
            id=new_id,
            memory_type=MemoryType.SEMANTIC_FACT,
            status=MemoryStatus.ACTIVE,
            visibility=Visibility.PRIVATE_TO_PERSON,
            source=SourceKind.ASSERTED,
            content="new preference",
            supersedes_id=old_id,
            created_at=_NOW,
            updated_at=_NOW,
        )
        session.add_all([old_memory, new_memory])
        session.flush()
        old_memory.superseded_by_id = new_id
        session.flush()
        export_database(session, dump_path)

    _truncate_export_tables()

    with session_scope(db_factory) as session:
        import_database(session, dump_path)
        restored_old = session.get(Memory, old_id)
        restored_new = session.get(Memory, new_id)

    assert restored_old is not None
    assert restored_new is not None
    assert restored_old.superseded_by_id == new_id
    assert restored_new.supersedes_id == old_id


@_DB_SKIP
def test_import_fk_failure_rolls_back_outer_session_scope(db_factory, tmp_path):
    dump_path = tmp_path / "bad-fk.json"
    missing_person_id = _id(300)
    missing_family_id = _id(301)
    _write_dump(
        dump_path,
        tables={
            "episodes": [
                {
                    "id": str(_id(302)),
                    "actor_person_id": None,
                    "platform": "cli",
                    "context_id": "partial-before-failure",
                    "source_ref": "partial",
                    "content": "this row must roll back",
                    "metadata_json": {},
                    "created_at": _NOW.isoformat(),
                    "expires_at": None,
                }
            ],
            "memories": [
                _memory_row(
                    _id(303),
                    owner_person_id=str(missing_person_id),
                    family_id=str(missing_family_id),
                )
            ],
        },
    )

    with pytest.raises(IntegrityError):
        with session_scope(db_factory) as session:
            import_database(session, dump_path)

    with session_scope(db_factory) as session:
        assert _row_counts(session) == _zero_counts()
