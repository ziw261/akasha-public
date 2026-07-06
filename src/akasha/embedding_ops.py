"""Embedding backfill operations — ADMIN maintenance ops, non-surfacing."""
from __future__ import annotations

from sqlalchemy import exists, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from akasha.models import Memory, MemoryEmbedding, MemoryStatus, now_utc


def backfill_memory_embeddings(
    session,
    embedding_generator,
    *,
    embedding_model_id: str,
    limit: int = 100,
) -> int:
    """Compute + store embeddings for ACTIVE, current memories missing an embedding for
    ``embedding_model_id``.

    This is a NON-SURFACING admin op — it operates by memory id without an actor read-gate.
    Returns the number of embeddings created.
    """
    # Guard: only store under a model the provided generator actually produces, so an
    # arbitrary --model / job payload can't mislabel embeddings (mirrors the
    # generate_memory_embedding guard).
    if embedding_generator.model_id != embedding_model_id:
        raise ValueError(
            f"embedding provider {embedding_generator.model_id!r} does not match "
            f"backfill model {embedding_model_id!r}"
        )

    # Lazy import to avoid circular dependency at module level
    from akasha.service import is_memory_current

    now = now_utc()  # once per call — consistent within this backfill, fresh across calls

    # Select ACTIVE memories with NO MemoryEmbedding row for this model. We stream in
    # deterministic order and stop after `limit` CREATED rows — filtering currentness
    # BEFORE the cap so non-current ACTIVE memories can't starve later current ones.
    subq = (
        exists()
        .where(
            MemoryEmbedding.memory_id == Memory.id,
            MemoryEmbedding.embedding_model_id == embedding_model_id,
        )
        .correlate(Memory)
    )
    stmt = (
        select(Memory)
        .where(
            Memory.status == MemoryStatus.ACTIVE,
            ~subq,
        )
        .order_by(Memory.created_at.asc(), Memory.id.asc())
    )

    created = 0
    for memory in session.scalars(stmt):
        if created >= limit:
            break
        if not is_memory_current(memory, now):
            continue

        stmt = (
            pg_insert(MemoryEmbedding)
            .values(
                memory_id=memory.id,
                embedding_model_id=embedding_model_id,
                embedding=embedding_generator.embed(memory.content),
            )
            .on_conflict_do_nothing(
                constraint="uq_memory_embeddings_memory_model",
            )
            .returning(MemoryEmbedding.id)
        )
        if session.execute(stmt).first() is not None:
            created += 1

    session.flush()
    return created
