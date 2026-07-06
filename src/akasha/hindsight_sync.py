"""Hindsight sync module — Phase 2b-ii/iii: idempotent backfill + incremental enqueue.

Privacy-critical: backfill selects and pushes ONLY indexable non-private
memories. A private/agent-only/operational memory must NEVER be upserted to
Hindsight, enforced by SQL filter + Python re-check (defense-in-depth).

Phase 2b-iii adds:
  - sync_memory_to_hindsight(session, client, memory) — shared per-memory logic
  - enqueue_hindsight_sync(session, memory, config) — job-queue enqueue
  - backfill_hindsight now delegates per-memory work to sync_memory_to_hindsight
"""

from __future__ import annotations

import hashlib
import json
import time
from uuid import UUID

from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from akasha.enums import MemoryStatus
from akasha.hindsight import (
    INDEXABLE_VISIBILITIES,
    HindsightClient,
    HindsightConfig,
    HindsightError,
    is_indexable_visibility,
    memory_doc_id,
    scope_bank_id,
    scope_tuple_from_memory,
)
from akasha.models import HindsightSync, Memory, MemoryJob, now_utc

# ---------------------------------------------------------------------------
# Document rendering (deterministic)
# ---------------------------------------------------------------------------


def render_memory_document(memory) -> tuple[str, dict]:
    """Produce a deterministic (content, metadata) pair for a Memory row.

    Same memory -> same content+metadata every call. The content is the memory's
    raw text optionally prefixed with a terse, stable type header. Metadata
    contains only stable fields that aid Hindsight's recall ranking.
    """
    content = f"[{memory.memory_type}] {memory.content}"
    metadata: dict[str, object] = {
        "memory_type": str(memory.memory_type),
        "created_at": memory.created_at.isoformat() if memory.created_at else "",
        "memory_id": str(memory.id),
    }
    return (content, metadata)


# ---------------------------------------------------------------------------
# Fingerprint (for idempotent skip)
# ---------------------------------------------------------------------------


def content_fingerprint(content: str, bank_id: str, metadata: dict | None = None) -> str:
    """SHA-256 hex of content + bank + metadata — idempotent skip key.

    Same content + same bank + same metadata -> same fingerprint.
    Different content, different bank, or different metadata -> different fingerprint.
    """
    meta_json = json.dumps(metadata or {}, sort_keys=True)
    return hashlib.sha256(f"{bank_id}\n{content}\n{meta_json}".encode()).hexdigest()


# ---------------------------------------------------------------------------
# A3: local currentness guard (mirrors service.is_memory_current)
# ---------------------------------------------------------------------------


def _is_memory_current_for_sync(memory, now) -> bool:
    """Mirror of service.is_memory_current, kept local to avoid a circular import
    (service imports hindsight_sync). KEEP IN SYNC with service.is_memory_current."""
    expires_at = getattr(memory, "expires_at", None)
    if expires_at is not None and expires_at <= now:
        return False
    valid_from = getattr(memory, "valid_from", None)
    if valid_from is not None and valid_from > now:
        return False
    valid_until = getattr(memory, "valid_until", None)
    if valid_until is not None and valid_until <= now:
        return False
    return True


# ---------------------------------------------------------------------------
# Shared per-memory sync logic (Phase 2b-iii extraction)
# ---------------------------------------------------------------------------


def sync_memory_to_hindsight(session, client: HindsightClient, memory) -> str:
    """Upsert a single memory into Hindsight if eligible and stale.

    Returns ``"skipped"`` or ``"synced"``. Raises ``HindsightError`` on transport
    failure so the caller/worker can retry.

    Parameters
    ----------
    session : SQLAlchemy session (or fake)
    client : HindsightClient
        HTTP wrapper for Hindsight API calls.
    memory : Memory
        The memory row to sync.

    Returns
    -------
    str
        ``"skipped"`` (ineligible or idempotent) or ``"synced"`` (upserted).
    """
    # DEFENSE-IN-DEPTH: never upsert a non-indexable memory.
    if not is_indexable_visibility(memory.visibility):
        return "skipped"

    # A3: never index a non-current memory (expired / not-yet-valid / past valid_until).
    if not _is_memory_current_for_sync(memory, now_utc()):
        return "skipped"

    scope = scope_tuple_from_memory(memory)
    bank = scope_bank_id(scope)
    doc = memory_doc_id(memory.id)
    content, metadata = render_memory_document(memory)
    fp = content_fingerprint(content, bank, metadata)

    # IDEMPOTENCY: skip if sync row exists and content_hash + bank match
    existing = session.execute(
        select(HindsightSync).where(HindsightSync.memory_id == memory.id)
    ).scalar_one_or_none()

    if (
        existing is not None
        and existing.status == "synced"
        and existing.content_hash == fp
        and existing.bank_id == bank
    ):
        return "skipped"

    # Push to Hindsight
    try:
        client.ensure_bank(bank)
        client.upsert_document(bank, doc, content, metadata)
    except HindsightError:
        _upsert_sync_row(session, memory.id, bank, doc, fp, status="failed")
        raise  # caller/worker marks job failed; retry later

    # Record successful sync
    _upsert_sync_row(session, memory.id, bank, doc, fp, status="synced")
    return "synced"


# ---------------------------------------------------------------------------
# Enqueue helper (Phase 2b-iii)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Invalidation (Phase 2d)
# ---------------------------------------------------------------------------


def invalidate_memory_in_hindsight(session, client: HindsightClient, memory_id) -> str:
    """Delete a memory's Hindsight document and its sync tracking row.

    Returns ``"noop"`` (never synced) or ``"deleted"``. Raises ``HindsightError``
    on transport failure — the caller/worker should retry.

    Parameters
    ----------
    session : SQLAlchemy session (or fake)
    client : HindsightClient
        HTTP wrapper for Hindsight API calls.
    memory_id : UUID (or str-able)
        The memory whose Hindsight document should be deleted.

    Returns
    -------
    str
        ``"noop"`` (no sync row found) or ``"deleted"`` (document deleted + row removed).
    """
    row = session.execute(
        select(HindsightSync).where(HindsightSync.memory_id == memory_id)
    ).scalar_one_or_none()

    if row is None:
        return "noop"

    try:
        client.delete_document(row.bank_id, row.doc_id)
    except HindsightError:
        row.status = "delete_failed"
        row.updated_at = now_utc()
        raise

    session.delete(row)
    return "deleted"


def add_job_on_conflict(
    session, *, job_type: str, idempotency_key: str, payload_json: dict, run_after,
) -> bool:
    """Best-effort idempotent job enqueue via INSERT … ON CONFLICT DO NOTHING.

    Targets the partial unique index ``ux_memory_jobs_idempotency_key``
    (``WHERE idempotency_key IS NOT NULL``) — every caller supplies a non-NULL
    key, so the partial predicate always holds. The DB resolves a duplicate
    silently (DO NOTHING); the connection-level SAVEPOINT is only to contain
    unexpected DB errors so they do not poison the caller's outer transaction.
    ``no_autoflush`` keeps this bookkeeping insert from flushing (or masking
    errors in) the caller's pending write. Best-effort: any infra error is
    swallowed so the originating write is never broken.

    Returns True iff a row was actually inserted (False on conflict/failure) —
    used by the backfill loop for its count.
    """
    stmt = (
        pg_insert(MemoryJob)
        .values(
            job_type=job_type,
            idempotency_key=idempotency_key,
            payload_json=payload_json,
            run_after=run_after,
        )
        .on_conflict_do_nothing(
            index_elements=[MemoryJob.idempotency_key],
            index_where=text("idempotency_key IS NOT NULL"),
        )
        .returning(MemoryJob.id)
    )
    try:
        with session.no_autoflush:
            if not hasattr(session, "connection"):
                return session.execute(stmt).first() is not None
            connection = session.connection()
            with connection.begin_nested():
                return connection.execute(stmt).first() is not None
    except Exception:
        return False


def enqueue_hindsight_invalidate(session, memory_id, config: HindsightConfig) -> None:
    """Enqueue a best-effort job to delete a memory's Hindsight document.

    Non-blocking: returns immediately if Hindsight is disabled or the job already
    exists (idempotency key collision). Never raises on Hindsight being down.

    NOTE: No visibility check here — a downgrade means the memory is now
    non-indexable but the OLD doc must still be deleted; we invalidate regardless
    of current visibility.
    """
    if not config.enabled:
        return

    memory_id_str = str(memory_id)
    key = f"hindsight.invalidate:{memory_id_str}"

    add_job_on_conflict(
        session,
        job_type="hindsight.invalidate",
        idempotency_key=key,
        payload_json={"memory_id": memory_id_str},
        run_after=now_utc(),
    )


def enqueue_hindsight_sync(session, memory, config: HindsightConfig) -> None:
    """Enqueue a best-effort job to sync *memory* into Hindsight.

    Non-blocking: returns immediately if Hindsight is disabled, the memory is
    non-indexable, or the job already exists (idempotency key collision). Never
    raises on Hindsight being down.
    """
    if not config.enabled:
        return
    if not is_indexable_visibility(memory.visibility):
        return

    memory_id_str = str(memory.id)
    key = f"hindsight.sync:{memory_id_str}"

    add_job_on_conflict(
        session,
        job_type="hindsight.sync",
        idempotency_key=key,
        payload_json={"memory_id": memory_id_str},
        run_after=now_utc(),
    )


# ---------------------------------------------------------------------------
# Backfill orchestration
# ---------------------------------------------------------------------------


def backfill_hindsight(
    session,
    client: HindsightClient,
    *,
    batch_size: int = 100,
    sleep_s: float = 0.0,
    limit: int | None = None,
) -> dict[str, int]:
    """Idempotent, resumable backfill of indexable memories into Hindsight.

    Parameters
    ----------
    session : SQLAlchemy session (or fake)
        Used for candidate queries and sync-row lookups/upserts.
    client : HindsightClient
        HTTP wrapper for Hindsight API calls.
    batch_size : int
        Number of memories to process per batch before throttling.
    sleep_s : float
        Seconds to sleep between batches for rate limiting.
    limit : int | None
        Maximum total memories to process (None = no limit).

    Returns
    -------
    dict
        Stats dict with keys ``synced``, ``skipped``, ``failed``, ``scanned``.
    """
    stats: dict[str, int] = {"synced": 0, "skipped": 0, "failed": 0, "scanned": 0}

    # Build candidate query — resumable, ordered by id
    stmt = (
        select(Memory)
        .where(
            Memory.status == MemoryStatus.ACTIVE,
            Memory.visibility.in_(INDEXABLE_VISIBILITIES),
        )
        .order_by(Memory.id)
    )
    if limit is not None:
        stmt = stmt.limit(limit)

    candidates = session.scalars(stmt).all()
    processed = 0

    for memory in candidates:
        if limit is not None and processed >= limit:
            break

        # DEFENSE-IN-DEPTH: Python re-check even though SQL already filtered.
        # Never call upsert for a non-indexable memory.
        if not is_indexable_visibility(memory.visibility):
            continue

        stats["scanned"] += 1

        try:
            result = sync_memory_to_hindsight(session, client, memory)
        except HindsightError:
            stats["failed"] += 1
            continue

        if result == "synced":
            stats["synced"] += 1
        else:
            stats["skipped"] += 1

        processed += 1
        if batch_size > 0 and processed % batch_size == 0:
            if sleep_s > 0:
                time.sleep(sleep_s)

    return stats


def _upsert_sync_row(
    session,
    memory_id: UUID,
    bank_id: str,
    doc_id: str,
    content_hash: str,
    status: str = "synced",
) -> None:
    """Upsert a HindsightSync row — insert or update in-place."""
    now = now_utc()
    existing = session.execute(
        select(HindsightSync).where(HindsightSync.memory_id == memory_id)
    ).scalar_one_or_none()

    if existing is not None:
        existing.bank_id = bank_id
        existing.doc_id = doc_id
        existing.content_hash = content_hash
        existing.status = status
        if status == "synced":
            existing.synced_at = now
        existing.updated_at = now
    else:
        row = HindsightSync(
            memory_id=memory_id,
            bank_id=bank_id,
            doc_id=doc_id,
            content_hash=content_hash,
            status=status,
            synced_at=now if status == "synced" else None,
            created_at=now,
            updated_at=now,
        )
        session.add(row)
