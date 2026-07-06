"""Tests for Hindsight invalidation (Phase 2d) — fake session + fake client.

Default-OFF + best-effort: invalidation must never break or slow a forget.
"""
from uuid import UUID, uuid4

from akasha.hindsight import HindsightConfig, HindsightError
from akasha.hindsight_sync import (
    enqueue_hindsight_invalidate,
    invalidate_memory_in_hindsight,
)
from akasha.models import HindsightSync, MemoryJob

# ---------------------------------------------------------------------------
# Fake HindsightClient — records calls, no network
# ---------------------------------------------------------------------------


class FakeHindsightClient:
    """Records delete_document calls for test assertions."""

    def __init__(self):
        self.delete_document_calls = []

    def delete_document(self, bank_id, doc_id):
        self.delete_document_calls.append({
            "bank_id": bank_id,
            "doc_id": doc_id,
        })

    def ensure_bank(self, bank_id):
        pass

    def upsert_document(self, bank_id, doc_id, content, metadata=None):
        pass


# ---------------------------------------------------------------------------
# Fake session — tracks added MemoryJob rows + HindsightSync rows
# ---------------------------------------------------------------------------


class _FakeScalarResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class _FakeExecuteResult:
    """Mimics session.execute().scalar_one_or_none() / .first()."""

    def __init__(self, row):
        self._row = row

    def scalar_one_or_none(self):
        return self._row

    def first(self):
        return self._row


def _emulate_job_insert(session, stmt):
    """Emulate ``pg_insert(MemoryJob)...on_conflict_do_nothing()...returning(id)``.

    Dedupes on idempotency_key against ``session.added`` (the fake's ON CONFLICT
    DO NOTHING). Returns a result whose ``.first()`` is a row on insert / None on
    conflict — matching ``add_job_on_conflict``'s truthiness check.
    """
    params = {
        getattr(col, "name", str(col)): getattr(bind, "value", bind)
        for col, bind in stmt._values.items()
    }
    key = params.get("idempotency_key")
    for obj in session.added:
        if isinstance(obj, MemoryJob) and obj.idempotency_key == key:
            return _FakeExecuteResult(None)  # ON CONFLICT DO NOTHING
    job = MemoryJob(**params)
    if job.id is None:
        job.id = uuid4()
    session.added.append(job)
    return _FakeExecuteResult((job.id,))


class _RoutingSession:
    """Fake session that tracks added MemoryJob rows and routes HindsightSync lookups."""

    def __init__(self):
        self.added = []
        self._sync_rows: dict[str, HindsightSync] = {}

    def scalars(self, stmt):
        return _FakeScalarResult([])

    def scalar(self, stmt):
        """Route scalar() — detect MemoryJob lookups by idempotency_key."""
        from sqlalchemy.sql import visitors

        desc = stmt.column_descriptions
        if desc and len(desc) > 0:
            entity = desc[0].get("entity")
            if entity is MemoryJob:
                idempotency_key = None
                for visitor in visitors.iterate(stmt):
                    if hasattr(visitor, "right") and hasattr(visitor.right, "value"):
                        idempotency_key = visitor.right.value
                        break
                if idempotency_key:
                    for obj in self.added:
                        if isinstance(obj, MemoryJob) and obj.idempotency_key == idempotency_key:
                            return obj
        return None

    def execute(self, stmt):
        from sqlalchemy import Insert
        from sqlalchemy.sql import visitors

        if isinstance(stmt, Insert):
            return _emulate_job_insert(self, stmt)

        desc = stmt.column_descriptions
        if desc and len(desc) > 0:
            entity = desc[0].get("entity")
            if entity is HindsightSync:
                memory_id = None
                for visitor in visitors.iterate(stmt):
                    if hasattr(visitor, "right") and hasattr(visitor.right, "value"):
                        memory_id = visitor.right.value
                        break
                key = str(memory_id) if memory_id else ""
                row = self._sync_rows.get(key)
                return _FakeExecuteResult(row)
        return _FakeExecuteResult(None)

    def add(self, obj):
        self.added.append(obj)
        if isinstance(obj, HindsightSync):
            self._sync_rows[str(obj.memory_id)] = obj

    @property
    def no_autoflush(self):
        session = self

        class _NoAutoflush:
            def __enter__(self):
                return session

            def __exit__(self, *exc):
                return False

        return _NoAutoflush()

    def delete(self, obj):
        """Remove an object from the fake session tracking."""
        if obj in self.added:
            self.added.remove(obj)
        if isinstance(obj, HindsightSync):
            key = str(obj.memory_id)
            self._sync_rows.pop(key, None)

    def flush(self):
        pass

    def rollback(self):
        pass

    def begin_nested(self):
        # No-op SAVEPOINT context manager for the fake session; adds happen directly.
        session = self

        class _Nested:
            def __enter__(self):
                return session

            def __exit__(self, *exc):
                return False

        return _Nested()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _enabled_config() -> HindsightConfig:
    return HindsightConfig(enabled=True)


def _disabled_config() -> HindsightConfig:
    return HindsightConfig(enabled=False)


def _sync_row(memory_id) -> HindsightSync:
    return HindsightSync(
        memory_id=UUID(memory_id) if isinstance(memory_id, str) else memory_id,
        bank_id="akasha_v1_e5small_testbank",
        doc_id=f"akasha_memory:{memory_id}",
        content_hash="deadbeef",
        status="synced",
    )


# ---------------------------------------------------------------------------
# enqueue_hindsight_invalidate — basic
# ---------------------------------------------------------------------------


def test_enqueue_invalidate_enabled():
    """enqueue_hindsight_invalidate with enabled config inserts one job."""
    config = _enabled_config()
    memory_id = uuid4()
    session = _RoutingSession()
    enqueue_hindsight_invalidate(session, memory_id, config)

    jobs = [obj for obj in session.added if isinstance(obj, MemoryJob)]
    assert len(jobs) == 1
    job = jobs[0]
    assert job.job_type == "hindsight.invalidate"
    assert job.idempotency_key == f"hindsight.invalidate:{memory_id}"
    assert job.payload_json == {"memory_id": str(memory_id)}


def test_enqueue_invalidate_idempotency_key():
    """idempotency_key is 'hindsight.invalidate:<memory_id>' so repeated enqueues coalesce."""
    config = _enabled_config()
    memory_id = uuid4()
    session = _RoutingSession()
    enqueue_hindsight_invalidate(session, memory_id, config)
    job = next(obj for obj in session.added if isinstance(obj, MemoryJob))
    assert job.idempotency_key == f"hindsight.invalidate:{memory_id}"


# ---------------------------------------------------------------------------
# Disabled config — no enqueue
# ---------------------------------------------------------------------------


def test_enqueue_disabled_config():
    """Hindsight disabled → no job enqueued."""
    config = _disabled_config()
    memory_id = uuid4()
    session = _RoutingSession()
    enqueue_hindsight_invalidate(session, memory_id, config)
    jobs = [obj for obj in session.added if isinstance(obj, MemoryJob)]
    assert len(jobs) == 0


# ---------------------------------------------------------------------------
# invalidate_memory_in_hindsight — shared per-memory logic
# ---------------------------------------------------------------------------


def test_invalidate_happy_path():
    """Given a HindsightSync row, invalidate calls delete_document AND removes sync row."""
    memory_id = uuid4()
    row = _sync_row(memory_id)
    session = _RoutingSession()
    session.add(row)  # register the sync row

    client = FakeHindsightClient()
    result = invalidate_memory_in_hindsight(session, client, memory_id)

    assert result == "deleted"

    # Verify delete_document was called with bank_id + doc_id
    assert len(client.delete_document_calls) == 1
    call = client.delete_document_calls[0]
    assert call["bank_id"] == row.bank_id
    assert call["doc_id"] == row.doc_id

    # Verify sync row was removed from tracking
    assert str(memory_id) not in session._sync_rows
    # Also verify the row object was removed from added list
    assert row not in session.added


def test_invalidate_never_synced():
    """No HindsightSync row → returns 'noop', no delete_document call."""
    memory_id = uuid4()
    session = _RoutingSession()
    client = FakeHindsightClient()
    result = invalidate_memory_in_hindsight(session, client, memory_id)

    assert result == "noop"
    assert len(client.delete_document_calls) == 0


def test_invalidate_failure():
    """HindsightError during delete → row.status set to 'delete_failed', row NOT removed."""
    memory_id = uuid4()
    row = _sync_row(memory_id)
    session = _RoutingSession()
    session.add(row)

    class _FailingClient(FakeHindsightClient):
        def delete_document(self, bank_id, doc_id):
            # Record the attempt first, then raise — matches real transport failure
            self.delete_document_calls.append({
                "bank_id": bank_id,
                "doc_id": doc_id,
            })
            raise HindsightError("DELETE", "/v1/banks/x/documents/y", 500, {"error": "test"})

    client = _FailingClient()
    import pytest

    with pytest.raises(HindsightError):
        invalidate_memory_in_hindsight(session, client, memory_id)

    # Verify row still exists and has status 'delete_failed'
    assert str(memory_id) in session._sync_rows
    updated_row = session._sync_rows[str(memory_id)]
    assert updated_row.status == "delete_failed"

    # Verify delete_document was attempted (the call fired before raising)
    assert len(client.delete_document_calls) == 1

    # Verify row was NOT deleted from tracking
    assert row in session.added


# ---------------------------------------------------------------------------
# Savepoint isolation behaves like 2b-iii (regression)
# ---------------------------------------------------------------------------


def test_enqueue_on_conflict_do_nothing():
    """Duplicate idempotency_key is swallowed by ON CONFLICT DO NOTHING — no duplicate row."""
    config = _enabled_config()
    memory_id = uuid4()
    session = _RoutingSession()

    # First enqueue inserts the job
    enqueue_hindsight_invalidate(session, memory_id, config)
    jobs_before = [obj for obj in session.added if isinstance(obj, MemoryJob)]
    assert len(jobs_before) == 1

    # Second enqueue with same memory_id — conflict on the partial unique index,
    # DO NOTHING, no duplicate.
    enqueue_hindsight_invalidate(session, memory_id, config)
    jobs_after = [obj for obj in session.added if isinstance(obj, MemoryJob)]
    assert len(jobs_after) == 1
