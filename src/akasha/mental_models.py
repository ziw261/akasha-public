"""Pinned mental models (Feature A2).

"Pinning" marks an already-APPROVED, reflect-derived memory as a durable mental model
via a metadata flag on Memory.metadata_json — no new table, no auto-active surface, no
scope widening. Auto-refresh (reflect_ops) re-runs Reflect for the pinned model's scope
so a changed member set produces a fresh CANDIDATE for re-approval. All three operations
go through the full memory read gate.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from akasha.enums import MemoryStatus
from akasha.models import Memory, MemoryCandidate, now_utc
from akasha.schemas import ContextEnvelope


def _require(enabled: bool) -> None:
    from akasha.service import PolicyError

    if not enabled:
        raise PolicyError("mental model pinning is disabled")


def _is_approved_reflect_memory(session: Session, memory: Memory) -> bool:
    """True iff this memory is an APPROVED reflect-derived memory (safe to pin)."""
    md = memory.metadata_json
    if not isinstance(md, dict) or md.get("reflect") is not True:
        return False
    cand_id = md.get("memory_candidate_id")
    if not cand_id:
        return False
    try:
        candidate = session.get(MemoryCandidate, UUID(str(cand_id)))
    except (ValueError, TypeError):
        return False
    return (
        candidate is not None
        and candidate.status == "approved"
        and candidate.approved_memory_id == memory.id
    )


def pin_mental_model(
    session: Session, context: ContextEnvelope, memory_id: UUID, *, enabled: bool,
) -> Memory:
    """Pin an approved reflect-derived memory as a durable mental model. Read-gated."""
    from akasha.service import PolicyError, _get_readable_memory, is_memory_current

    _require(enabled)
    memory = _get_readable_memory(session, context, memory_id)  # full read gate
    now = now_utc()
    if memory.status != MemoryStatus.ACTIVE or not is_memory_current(memory, now):
        raise PolicyError("memory is not active/current")
    if not _is_approved_reflect_memory(session, memory):
        raise PolicyError("not an approved reflect-derived mental model")

    md = dict(memory.metadata_json) if isinstance(memory.metadata_json, dict) else {}
    md["mental_model_pin"] = {
        "pinned": True,
        "pinned_at": now.isoformat(),
        "pinned_by_actor_person_id": (
            str(context.actor_person_id) if context.actor_person_id else None
        ),
    }
    memory.metadata_json = md  # reassign so SQLAlchemy tracks the JSON change
    memory.updated_at = now
    session.flush()
    return memory


def unpin_mental_model(
    session: Session, context: ContextEnvelope, memory_id: UUID, *, enabled: bool,
) -> Memory:
    """Clear the pin (metadata retained, pinned=False). Read-gated. Never deletes."""
    from akasha.service import _get_readable_memory

    _require(enabled)
    memory = _get_readable_memory(session, context, memory_id)  # full read gate
    now = now_utc()
    md = dict(memory.metadata_json) if isinstance(memory.metadata_json, dict) else {}
    pin = dict(md.get("mental_model_pin") or {})
    pin["pinned"] = False
    pin["unpinned_at"] = now.isoformat()
    md["mental_model_pin"] = pin
    memory.metadata_json = md
    memory.updated_at = now
    session.flush()
    return memory


def list_pinned_mental_models(
    session: Session, context: ContextEnvelope, *, limit: int = 100, enabled: bool,
) -> list[Memory]:
    """Return the caller's readable, currently-pinned mental models (read-gated)."""
    if not enabled:
        return []
    from akasha.policy import can_read_memory
    from akasha.service import is_memory_current, policy_allows_memory

    now = now_utc()
    rows = session.scalars(
        select(Memory)
        .where(Memory.status == MemoryStatus.ACTIVE)
        .order_by(Memory.updated_at.desc())
    ).all()

    out: list[Memory] = []
    for m in rows:
        md = m.metadata_json
        if not isinstance(md, dict):
            continue
        pin = md.get("mental_model_pin")
        if not (isinstance(pin, dict) and pin.get("pinned") is True):
            continue
        # Full read gate — same predicates as _get_readable_memory (used by pin/unpin):
        # scope readability + currentness + explicit access policy (deny/sensitivity).
        if not (
            can_read_memory(context, m)
            and is_memory_current(m, now)
            and policy_allows_memory(session, context, m)
        ):
            continue
        out.append(m)
        if len(out) >= limit:
            break
    return out
