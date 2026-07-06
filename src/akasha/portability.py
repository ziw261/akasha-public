"""Deterministic, idempotent, id-preserving export/import of the durable data layer.

SCHEMA_VERSION=1 — JSON format. Exports durable user-state rows regardless of
visibility (ADMIN backup). Derived/transient tables are EXCLUDED (they regenerate on restart):
  memory_embeddings, memory_jobs, memory_audit_log, hindsight_sync, compiled_blocks,
  persona_mood, persona_mood_evidence
Imports use ON CONFLICT DO NOTHING (never overwrite existing rows).
"""

import json
import os
import uuid as _uuid
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import (
    JSON as SA_JSON,
)
from sqlalchemy import (
    Boolean,
    Float,
    Integer,
    Numeric,
    select,
)
from sqlalchemy import (
    DateTime as SA_DateTime,
)
from sqlalchemy import (
    String as SA_String,
)
from sqlalchemy import (
    Text as SA_Text,
)
from sqlalchemy.dialects.postgresql import JSONB as PG_JSONBType
from sqlalchemy.dialects.postgresql import UUID as PG_UUIDType
from sqlalchemy.dialects.postgresql import insert as pg_insert

from akasha.models import (
    ConversationContext,
    Episode,
    Family,
    Memory,
    MemoryAccessPolicy,
    MemoryCandidate,
    MemoryConflict,
    MemoryEntity,
    MemoryEntityMention,
    MemoryRelationship,
    MemorySource,
    Person,
    PersonIdentity,
    SentimentBelief,
    SentimentBeliefCandidate,
    SentimentBeliefEvidence,
    TemporaryAccessGrant,
)

__all__ = [
    "SCHEMA_VERSION",
    "EXPORT_TABLES",
    "export_database",
    "import_database",
]

SCHEMA_VERSION = 1

# Ordered by FK dependency (parents first) so import respects referential integrity.
EXPORT_TABLES: list[tuple[str, type]] = [
    ("families", Family),
    ("persons", Person),
    ("person_identities", PersonIdentity),
    ("conversation_contexts", ConversationContext),
    ("episodes", Episode),
    ("memories", Memory),
    ("memory_sources", MemorySource),
    ("memory_entities", MemoryEntity),
    ("memory_entity_mentions", MemoryEntityMention),
    ("memory_relationships", MemoryRelationship),
    ("memory_access_policies", MemoryAccessPolicy),
    ("memory_candidates", MemoryCandidate),
    ("memory_conflicts", MemoryConflict),
    ("temporary_access_grants", TemporaryAccessGrant),
    ("sentiment_belief", SentimentBelief),
    ("sentiment_belief_evidence", SentimentBeliefEvidence),
    ("sentiment_belief_candidate", SentimentBeliefCandidate),
]


def _serialize_value(value):
    """Convert a Python value to a JSON-safe equivalent.

    Raises TypeError for unsupported types (fail loud).
    """
    if value is None:
        return None
    if isinstance(value, _uuid.UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    # StrEnum is a subclass of str — str() returns the value string.
    if isinstance(value, (int, float, str, bool)):
        return value
    if isinstance(value, (list, dict)):
        return value
    raise TypeError(f"Unsupported type for serialization: {type(value).__name__}")


def _coerce_value(value, column_type):
    """Coerce a deserialized JSON value back to the Python type expected by the column.

    Raises TypeError for unsupported column types (fail loud).
    """
    if value is None:
        return None
    if isinstance(column_type, PG_UUIDType):
        return _uuid.UUID(value) if not isinstance(value, _uuid.UUID) else value
    if isinstance(column_type, SA_DateTime):
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    if isinstance(column_type, (SA_JSON, PG_JSONBType)):
        return value
    if isinstance(column_type, (SA_String, Integer, Float, Boolean, SA_Text, Numeric)):
        return value
    raise TypeError(f"Unsupported column type for coercion: {type(column_type).__name__}")


def _coerce_row(model_class, row_dict):
    """Coerce a raw dict row into proper Python types for a model's columns."""
    cols = model_class.__table__.columns
    return {
        name: _coerce_value(row_dict[name], col.type)
        for name, col in cols.items()
        if name in row_dict
    }


def export_database(session, out_path: Path):
    """Export all durable rows to a JSON file.

    Returns a dict mapping table name → row count.
    Writes atomically via temp-file + os.replace.
    Deterministic: fixed table order, rows ordered by PK.
    """
    doc: dict = {
        "schema_version": SCHEMA_VERSION,
        "exported_at": datetime.now(UTC).isoformat(),
        "tables": OrderedDict(),
    }
    summary: dict[str, int] = {}

    for table_name, model_class in EXPORT_TABLES:
        pk_cols = list(model_class.__table__.primary_key.columns)
        stmt = select(model_class).order_by(*pk_cols)
        rows = session.scalars(stmt).all()
        serialized = []
        for row in rows:
            serialized.append(
                {
                    col.name: _serialize_value(getattr(row, col.name))
                    for col in model_class.__table__.columns
                }
            )
        doc["tables"][table_name] = serialized
        summary[table_name] = len(serialized)

    # Atomic write: temp file → os.replace. The dump contains ALL rows incl. private
    # memories, so create it 0600 from the start (no world-readable window) via os.open
    # with an explicit mode; os.replace preserves the temp file's permissions.
    tmp = out_path.with_suffix(".tmp" + out_path.suffix)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
    os.replace(tmp, out_path)

    return summary


def import_database(session, in_path: Path):
    """Import rows from a previously exported JSON dump.

    Returns a dict mapping table name → number of newly inserted rows.
    Uses ON CONFLICT DO NOTHING — existing rows are never overwritten.
    The caller owns the transaction lifecycle (commit/rollback).
    """
    with open(in_path, encoding="utf-8") as f:
        doc = json.load(f)

    if doc.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version {doc.get('schema_version')}; "
            f"expected {SCHEMA_VERSION}"
        )
    tables_data = doc.get("tables")
    if not isinstance(tables_data, dict):
        raise ValueError("'tables' must be a mapping")

    summary: dict[str, int] = {}

    for table_name, model_class in EXPORT_TABLES:
        rows_raw = tables_data.get(table_name)
        if not rows_raw:
            summary[table_name] = 0
            continue

        coerced_rows = [_coerce_row(model_class, rd) for rd in rows_raw]

        # Untargeted ON CONFLICT DO NOTHING: skip a row that collides on ANY unique
        # constraint (primary key OR a secondary unique, e.g.
        # person_identities(platform, platform_user_id), sentiment_belief scope) so
        # importing/seeding into a POPULATED db never overwrites and never aborts on a
        # pre-existing row. FK violations still (correctly) abort the transaction.
        stmt = (
            pg_insert(model_class.__table__)
            .values(coerced_rows)
            .on_conflict_do_nothing()
        )
        result = session.execute(stmt)
        inserted = result.rowcount if result.rowcount != -1 else 0
        summary[table_name] = inserted

    return summary
