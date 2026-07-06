"""Tests for incremental Hindsight sync (Phase 2b-iii) — fake session + fake client.

Privacy-critical: verifies that non-indexable memories are NEVER enqueued and that
sync_memory_to_hindsight skips them even if somehow enqueued.
"""

from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

from akasha.enums import MemoryStatus, MemoryType, SourceKind, Visibility
from akasha.hindsight import (
    HindsightConfig,
    HindsightError,
    memory_doc_id,
)
from akasha.hindsight_sync import (
    _is_memory_current_for_sync,
    enqueue_hindsight_sync,
    sync_memory_to_hindsight,
)
from akasha.models import HindsightSync, Memory, MemoryJob, now_utc

# ---------------------------------------------------------------------------
# Fake HindsightClient — records calls, no network
# ---------------------------------------------------------------------------


class FakeHindsightClient:
    """Records ensure_bank/upsert_document calls for test assertions."""

    def __init__(self):
        self.ensure_bank_calls = []
        self.upsert_document_calls = []

    def ensure_bank(self, bank_id):
        self.ensure_bank_calls.append(bank_id)

    def upsert_document(self, bank_id, doc_id, content, metadata=None):
        self.upsert_document_calls.append({
            "bank_id": bank_id,
            "doc_id": doc_id,
            "content": content,
            "metadata": metadata,
        })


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


class _FakeGetResult:
    """Mimics session.get() — returns None by default, or a pre-configured row."""

    def __init__(self, row=None):
        self._row = row

    def __call__(self, model, pk):
        return self._row


class _RoutingSession:
    """Fake session that tracks added MemoryJob rows and routes HindsightSync lookups."""

    def __init__(self, memories=None):
        self.memories = memories or []
        self.added = []
        self._sync_rows: dict[str, HindsightSync] = {}
        self._get_memory: Memory | None = None
        self._get_result = None

    def scalars(self, stmt):
        return _FakeScalarResult(self.memories)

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

    def get(self, model, pk):
        if self._get_result is not None:
            return self._get_result
        return self._get_memory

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


def _memory(
    *,
    visibility,
    memory_type=MemoryType.SEMANTIC_FACT,
    status=MemoryStatus.ACTIVE,
    owner_person_id=None,
    family_id=None,
    content="test content",
):
    now = now_utc()
    memory = Memory(
        id=uuid4(),
        owner_person_id=owner_person_id,
        family_id=family_id,
        memory_type=memory_type,
        status=status,
        visibility=visibility,
        source=SourceKind.ASSERTED,
        content=content,
    )
    memory.created_at = now
    return memory


def _enabled_config() -> HindsightConfig:
    return HindsightConfig(enabled=True)


def _disabled_config() -> HindsightConfig:
    return HindsightConfig(enabled=False)


# ---------------------------------------------------------------------------
# enqueue_hindsight_sync — basic
# ---------------------------------------------------------------------------


def test_enqueue_indexable_memory():
    """enqueue_hindsight_sync with enabled config + indexable memory inserts one job."""
    config = _enabled_config()
    mem = _memory(visibility=Visibility.VISIBLE_TO_FAMILY, family_id=uuid4(), content="hello")
    session = _RoutingSession()
    enqueue_hindsight_sync(session, mem, config)

    # Should have added exactly one MemoryJob
    jobs = [obj for obj in session.added if isinstance(obj, MemoryJob)]
    assert len(jobs) == 1
    job = jobs[0]
    assert job.job_type == "hindsight.sync"
    assert job.idempotency_key == f"hindsight.sync:{mem.id}"
    assert job.payload_json == {"memory_id": str(mem.id)}


def test_enqueue_idempotency_key():
    """The idempotency_key is 'hindsight.sync:<memory_id>' so repeated enqueues coalesce."""
    config = _enabled_config()
    mem = _memory(visibility=Visibility.VISIBLE_TO_FAMILY, family_id=uuid4(), content="hello")
    session = _RoutingSession()
    enqueue_hindsight_sync(session, mem, config)
    job = next(obj for obj in session.added if isinstance(obj, MemoryJob))
    assert job.idempotency_key == f"hindsight.sync:{mem.id}"


# ---------------------------------------------------------------------------
# Privacy — enqueue must never create jobs for non-indexable memories
# ---------------------------------------------------------------------------


def test_enqueue_private_memory_creates_job():
    """Phase 3b: PRIVATE_TO_PERSON memory → now creates a job."""
    config = _enabled_config()
    mem = _memory(visibility=Visibility.PRIVATE_TO_PERSON, owner_person_id=uuid4())
    session = _RoutingSession()
    enqueue_hindsight_sync(session, mem, config)
    jobs = [obj for obj in session.added if isinstance(obj, MemoryJob)]
    assert len(jobs) == 1


def test_enqueue_agent_only_memory_no_job():
    """PRIVACY: VISIBLE_TO_AGENT_ONLY memory → no job enqueued."""
    config = _enabled_config()
    mem = _memory(visibility=Visibility.VISIBLE_TO_AGENT_ONLY)
    session = _RoutingSession()
    enqueue_hindsight_sync(session, mem, config)
    jobs = [obj for obj in session.added if isinstance(obj, MemoryJob)]
    assert len(jobs) == 0


def test_enqueue_operational_memory_no_job():
    """PRIVACY: OPERATIONAL memory → no job enqueued."""
    config = _enabled_config()
    mem = _memory(visibility=Visibility.OPERATIONAL)
    session = _RoutingSession()
    enqueue_hindsight_sync(session, mem, config)
    jobs = [obj for obj in session.added if isinstance(obj, MemoryJob)]
    assert len(jobs) == 0


# ---------------------------------------------------------------------------
# Disabled config — no enqueue even for indexable
# ---------------------------------------------------------------------------


def test_enqueue_disabled_config():
    """Hindsight disabled → no job enqueued even for indexable memory."""
    config = _disabled_config()
    mem = _memory(visibility=Visibility.VISIBLE_TO_FAMILY, family_id=uuid4())
    session = _RoutingSession()
    enqueue_hindsight_sync(session, mem, config)
    jobs = [obj for obj in session.added if isinstance(obj, MemoryJob)]
    assert len(jobs) == 0


# ---------------------------------------------------------------------------
# sync_memory_to_hindsight — shared per-memory logic
# ---------------------------------------------------------------------------


def test_is_memory_current_for_sync_time_bounds():
    """Current means not expired, not future-valid, and not past valid_until."""
    now = now_utc()

    assert _is_memory_current_for_sync(SimpleNamespace(), now) is True
    assert (
        _is_memory_current_for_sync(SimpleNamespace(expires_at=now), now)
        is False
    )
    assert (
        _is_memory_current_for_sync(
            SimpleNamespace(valid_from=now + timedelta(seconds=1)), now
        )
        is False
    )
    assert (
        _is_memory_current_for_sync(SimpleNamespace(valid_until=now), now)
        is False
    )


def test_sync_indexable_memory_upserts():
    """sync_memory_to_hindsight upserts an indexable memory → returns 'synced'."""
    mem = _memory(visibility=Visibility.VISIBLE_TO_FAMILY, family_id=uuid4(), content="sync me")
    session = _RoutingSession()
    client = FakeHindsightClient()
    result = sync_memory_to_hindsight(session, client, mem)
    assert result == "synced"

    # Verify the upsert call
    assert len(client.upsert_document_calls) == 1
    call = client.upsert_document_calls[0]
    assert call["doc_id"] == memory_doc_id(mem.id)

    # Verify sync row was recorded
    sync_rows = [obj for obj in session.added if isinstance(obj, HindsightSync)]
    assert len(sync_rows) == 1
    assert sync_rows[0].status == "synced"
    assert sync_rows[0].memory_id == mem.id


def test_sync_private_memory_synced():
    """Phase 3b: private_to_person memory → now syncs (returns 'synced')."""
    mem = _memory(visibility=Visibility.PRIVATE_TO_PERSON, owner_person_id=uuid4())
    session = _RoutingSession()
    client = FakeHindsightClient()
    result = sync_memory_to_hindsight(session, client, mem)
    assert result == "synced"
    assert len(client.upsert_document_calls) == 1


def test_sync_indexable_non_current_memory_skipped():
    """A3 guard: indexable but non-current memories are never upserted."""
    now = now_utc()
    expired = _memory(
        visibility=Visibility.VISIBLE_TO_FAMILY,
        family_id=uuid4(),
        content="past valid_until",
    )
    expired.valid_until = now - timedelta(seconds=1)
    session = _RoutingSession()
    client = FakeHindsightClient()

    result = sync_memory_to_hindsight(session, client, expired)

    assert result == "skipped"
    assert client.upsert_document_calls == []

    current = _memory(
        visibility=Visibility.VISIBLE_TO_FAMILY,
        family_id=uuid4(),
        content="still current",
    )
    current.valid_until = now + timedelta(days=1)
    current_session = _RoutingSession()
    current_client = FakeHindsightClient()

    result = sync_memory_to_hindsight(current_session, current_client, current)

    assert result == "synced"
    assert len(current_client.upsert_document_calls) == 1


def test_sync_agent_only_skipped():
    """DEFENSE-IN-DEPTH: VISIBLE_TO_AGENT_ONLY memory → 'skipped', no upsert."""
    mem = _memory(visibility=Visibility.VISIBLE_TO_AGENT_ONLY)
    session = _RoutingSession()
    client = FakeHindsightClient()
    result = sync_memory_to_hindsight(session, client, mem)
    assert result == "skipped"
    assert len(client.upsert_document_calls) == 0


def test_sync_operational_skipped():
    """DEFENSE-IN-DEPTH: OPERATIONAL memory → 'skipped', no upsert."""
    mem = _memory(visibility=Visibility.OPERATIONAL)
    session = _RoutingSession()
    client = FakeHindsightClient()
    result = sync_memory_to_hindsight(session, client, mem)
    assert result == "skipped"
    assert len(client.upsert_document_calls) == 0


def test_sync_idempotent_second_call():
    """Same memory synced twice → second call returns 'skipped' with no upsert."""
    mem = _memory(visibility=Visibility.VISIBLE_TO_FAMILY, family_id=uuid4(), content="steady")
    session = _RoutingSession()
    client = FakeHindsightClient()

    # First call — upserts
    r1 = sync_memory_to_hindsight(session, client, mem)
    assert r1 == "synced"
    assert len(client.upsert_document_calls) == 1

    # Second call — should skip (content_hash + bank match)
    client2 = FakeHindsightClient()
    r2 = sync_memory_to_hindsight(session, client2, mem)
    assert r2 == "skipped"
    assert len(client2.upsert_document_calls) == 0


def test_sync_changed_content_reupserts():
    """Same memory with different content → second call upserts again."""
    mem = _memory(visibility=Visibility.VISIBLE_TO_FAMILY, family_id=uuid4(), content="v1")
    session = _RoutingSession()
    client = FakeHindsightClient()

    r1 = sync_memory_to_hindsight(session, client, mem)
    assert r1 == "synced"

    # Change content
    mem.content = "v2"
    client2 = FakeHindsightClient()
    r2 = sync_memory_to_hindsight(session, client2, mem)
    assert r2 == "synced"
    assert len(client2.upsert_document_calls) == 1


def test_sync_failed_upsert_records_failed():
    """HindsightError during upsert → records 'failed' status and re-raises."""
    mem = _memory(visibility=Visibility.VISIBLE_TO_FAMILY, family_id=uuid4())

    class _FailingClient(FakeHindsightClient):
        def upsert_document(self, bank_id, doc_id, content, metadata=None):
            raise HindsightError("POST", "/v1/banks/x/documents", 500, {"error": "test"})

    session = _RoutingSession()
    client = _FailingClient()
    import pytest

    with pytest.raises(HindsightError):
        sync_memory_to_hindsight(session, client, mem)

    # Verify failed sync row was recorded
    sync_rows = [obj for obj in session.added if isinstance(obj, HindsightSync)]
    assert len(sync_rows) == 1
    assert sync_rows[0].status == "failed"


# ---------------------------------------------------------------------------
# backfill_hindsight still delegates to sync_memory_to_hindsight (regression)
# ---------------------------------------------------------------------------


def test_backfill_delegates_to_sync():
    """backfill_hindsight calls sync_memory_to_hindsight for each candidate."""
    mem = _memory(visibility=Visibility.VISIBLE_TO_FAMILY, family_id=uuid4(), content="backfill")
    session = _RoutingSession([mem])
    client = FakeHindsightClient()
    from akasha.hindsight_sync import backfill_hindsight

    stats = backfill_hindsight(session, client)
    assert stats["synced"] == 1
    assert len(client.upsert_document_calls) == 1
