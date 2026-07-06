"""Reconciliation v1 — deterministic suggestion detector.

Feature C: automated reconciliation SUGGESTIONS (deterministic, non-mutating).
Flags candidate contradictions for HUMAN review by inserting open MemoryConflict
rows. NEVER resolves/edits memories — only inserts conflict rows.

Design LOCKED per contract. No audit rows, no memory mutation.
"""

from __future__ import annotations

from sqlalchemy import and_, exists, func, or_, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from akasha.enums import MemoryStatus
from akasha.models import Memory, MemoryConflict, MemoryEntityMention, now_utc


def detect_reconciliation_suggestions(
    session: Session,
    *,
    limit: int = 100,
) -> int:
    """Deterministic detector: flag candidate contradictions for human review.

    Parameters
    ----------
    session : SQLAlchemy session (must be inside a transaction).
    limit : maximum number of new MemoryConflict rows to create.

    Returns
    -------
    Number of new conflict rows created (0 if none found or disabled).
    """
    now = now_utc()

    # ── Advisory lock: serialize concurrent detectors ──
    session.execute(
        select(func.pg_advisory_xact_lock(func.hashtext("reconciliation.detect")))
    )

    # ── Candidate pairs via SQL ──
    m1 = Memory.__table__.alias("m1")
    m2 = Memory.__table__.alias("m2")
    mem1 = MemoryEntityMention.__table__.alias("mem1")
    mem2 = MemoryEntityMention.__table__.alias("mem2")

    # Build scope equality: all 6 columns NULL-SAFE via IS NOT DISTINCT FROM
    scope_cols = [
        ("visibility",),
        ("owner_person_id",),
        ("family_id",),
        ("platform",),
        ("context_id",),
        ("project_ref",),
    ]
    scope_conditions = [
        m1.c[col].op("IS NOT DISTINCT FROM")(m2.c[col])
        for (col,) in scope_cols
    ]

    # Exclude pairs that ALREADY have an open MemoryConflict in EITHER ordering
    # IN SQL, so pre-existing (and, together with the currentness filter below, non-current)
    # pairs can't consume the limit and starve later valid pairs.
    conflict_exists = exists().where(
        MemoryConflict.status == "open",
        or_(
            and_(
                MemoryConflict.memory_id == m1.c.id,
                MemoryConflict.conflicts_with_memory_id == m2.c.id,
            ),
            and_(
                MemoryConflict.memory_id == m2.c.id,
                MemoryConflict.conflicts_with_memory_id == m1.c.id,
            ),
        )
    )

    # Join the two mention rows on a shared entity, then their two memories. (Joining
    # mentions first keeps every ON clause referencing an already-joined table.)
    stmt = (
        select(m1.c.id, m2.c.id)
        .select_from(mem1)
        .join(mem2, mem2.c.entity_id == mem1.c.entity_id)  # same entity
        .join(m1, m1.c.id == mem1.c.memory_id)
        .join(m2, m2.c.id == mem2.c.memory_id)
        .where(
            *scope_conditions,  # same exact scope (NULL-safe)
            m1.c.status == MemoryStatus.ACTIVE.value,
            m2.c.status == MemoryStatus.ACTIVE.value,
            # Currentness in SQL (mirrors is_memory_current exactly, NULL = unbounded) so the
            # cap below only ever counts genuinely-current pairs — a hot entity's non-current
            # pairs can't fill the cap in id order and starve later current pairs.
            (m1.c.expires_at.is_(None) | (m1.c.expires_at > now)),
            (m1.c.valid_from.is_(None) | (m1.c.valid_from <= now)),
            (m1.c.valid_until.is_(None) | (m1.c.valid_until > now)),
            (m2.c.expires_at.is_(None) | (m2.c.expires_at > now)),
            (m2.c.valid_from.is_(None) | (m2.c.valid_from <= now)),
            (m2.c.valid_until.is_(None) | (m2.c.valid_until > now)),
            # OPPOSITE valence sign, independent of which id is smaller (the pair is
            # canonicalized by id below, so either memory may be the positive one).
            # NULL valence is excluded because NULL comparisons are not true.
            ((m1.c.valence > 0) & (m2.c.valence < 0))
            | ((m1.c.valence < 0) & (m2.c.valence > 0)),
            m1.c.id < m2.c.id,  # canonical unordered pair
            ~conflict_exists,  # no open conflict for this pair (either ordering)
        )
        .distinct()
        .order_by(m1.c.id, m2.c.id)
        # Bound the worst case: a single hot entity mentioned by many opposite-valence
        # memories in one scope is O(n^2) pairs. Cap generously (50x the insert target) so a
        # run can't monopolize the worker under the advisory lock. Currentness is now enforced
        # in the WHERE clause above, so the cap counts only current, insertable pairs.
        .limit(max(limit, 1) * 50)
    )

    # Stream candidate pairs and insert until `limit` created. Currentness is enforced in SQL
    # above; the Python is_memory_current check is kept as defense-in-depth.
    from akasha.service import is_memory_current  # lazy import: circular

    created = 0
    for id_a, id_b in session.execute(stmt):
        if created >= limit:
            break
        m_a = session.get(Memory, id_a)
        m_b = session.get(Memory, id_b)
        if m_a is None or m_b is None:
            continue
        if not is_memory_current(m_a, now) or not is_memory_current(m_b, now):
            continue
        insert_stmt = (
            pg_insert(MemoryConflict)
            .values(
                memory_id=id_a,
                conflicts_with_memory_id=id_b,
                status="open",
                reason="auto-suggested: opposite affect on shared entity",
            )
            .on_conflict_do_nothing(
                index_elements=[
                    func.least(
                        MemoryConflict.memory_id,
                        MemoryConflict.conflicts_with_memory_id,
                    ),
                    func.greatest(
                        MemoryConflict.memory_id,
                        MemoryConflict.conflicts_with_memory_id,
                    ),
                ],
                index_where=text("status = 'open'"),
            )
            .returning(MemoryConflict.id)
        )
        if session.execute(insert_stmt).first() is not None:
            created += 1
    session.flush()

    return created
