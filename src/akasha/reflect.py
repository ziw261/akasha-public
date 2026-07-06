"""Reflect v1 — scope-homogeneous consolidation, candidate-only.

Build item #4 (Phase 4 (A)): default-OFF, operator-gated.
Design LOCKED per the reflect design spec.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from akasha.enums import MemoryStatus, MemoryType, SourceKind, Visibility
from akasha.models import Memory, MemoryCandidate, MemoryEntityMention, now_utc
from akasha.schemas import ReflectWorkItem

# ── Synthesizer ────────────────────────────────────────────────────────────


def _default_synthesizer(entity_id: UUID, member_ids_sorted: list[str]) -> str:
    """Generic deterministic content — NO entity name (P0-1).

    Entity names are NOT scope-bound (entities are family-keyed), so no
    source-derived text goes in content.
    """
    n = len(member_ids_sorted)
    return f"{n} memories in this scope are related through a shared entity."


# ── Scope-exact fence ──────────────────────────────────────────────────────


def _exact_scope_clauses(work_item: ReflectWorkItem) -> list:
    """Return SQLAlchemy where-clauses matching Memory on ALL SIX scope columns.

    Each column is NULL-safe: a None work-item field matches only NULL rows.
    THIS IS THE FENCE — exactly one place; loader + member revalidation both
    call it. Missing any column is a leak.
    """
    clauses = []
    pairs = [
        (Memory.visibility, work_item.visibility),
        (Memory.owner_person_id, work_item.owner_person_id),
        (Memory.family_id, work_item.family_id),
        (Memory.platform, work_item.platform),
        (Memory.context_id, work_item.context_id),
        (Memory.project_ref, work_item.project_ref),
    ]
    for col, val in pairs:
        if val is None:
            clauses.append(col.is_(None))
        else:
            clauses.append(col == val)
    return clauses


# ── Work-item shape validation ─────────────────────────────────────────────


def _validate_work_item(work_item: ReflectWorkItem) -> bool:
    """Shape by visibility (§3.1). Missing required field → refuse."""
    v = work_item.visibility
    if v == Visibility.PRIVATE_TO_PERSON:
        return work_item.owner_person_id is not None
    if v == Visibility.VISIBLE_TO_FAMILY:
        return work_item.family_id is not None
    if v == Visibility.VISIBLE_IN_CHANNEL:
        return work_item.platform is not None and work_item.context_id is not None
    if v == Visibility.PROJECT_SCOPED:
        return work_item.project_ref is not None
    return True  # VISIBLE_TO_AGENT_ONLY / OPERATIONAL need no extra fields


# ── Scope-exact loader ─────────────────────────────────────────────────────


def _reflect_scope_memories(session: Session, work_item: ReflectWorkItem) -> list[Memory]:
    """SELECT Memory WHERE exact scope clauses AND status==ACTIVE, then
    Python-filter is_memory_current."""
    # Lazy import to avoid circular dependency on service
    from akasha.service import is_memory_current

    now = now_utc()
    clauses = _exact_scope_clauses(work_item)
    clauses.append(Memory.status == MemoryStatus.ACTIVE)
    stmt = select(Memory).where(*clauses)
    memories = list(session.scalars(stmt).all())
    return [m for m in memories if is_memory_current(m, now)]


# ── Result container ───────────────────────────────────────────────────────


@dataclass
class ReflectResult:
    clusters_found: int = 0
    candidates_created: int = 0
    skipped: int = 0


# ── Main entry point ───────────────────────────────────────────────────────


def run_reflect(
    session: Session,
    work_item: ReflectWorkItem,
    *,
    settings,
    synthesizer: Callable[[UUID, list[str]], str] | None = None,
) -> ReflectResult:
    """Run Reflect v1 for a single explicit scope work item.

    Parameters
    ----------
    session : SQLAlchemy session (must be inside a transaction).
    work_item : the exact scope tuple to operate on.
    settings : akasha.settings.Settings instance (or any object with
        ``reflect_enabled``).
    synthesizer : optional callable(entity_id, sorted_member_ids) -> str;
        defaults to the generic template (no entity names).
    """
    if not settings.reflect_enabled:
        return ReflectResult()

    if not _validate_work_item(work_item):
        return ReflectResult()

    # ── Serialization per scope (advisory lock) ──
    scope_key = "|".join(str(x) for x in (
        work_item.visibility,
        work_item.owner_person_id,
        work_item.family_id,
        work_item.platform,
        work_item.context_id,
        work_item.project_ref,
    ))
    session.execute(
        select(func.pg_advisory_xact_lock(func.hashtext(scope_key)))
    )

    # ── Load scope memories ──
    members = _reflect_scope_memories(session, work_item)
    member_ids = {m.id for m in members}
    if len(member_ids) < 2:
        return ReflectResult()

    synth = synthesizer or _default_synthesizer

    # ── Build entity_id -> sorted distinct in-scope member ids ──
    mention_stmt = (
        select(MemoryEntityMention)
        .where(MemoryEntityMention.memory_id.in_(member_ids))
    )
    mentions = list(session.scalars(mention_stmt).all())

    entity_to_members: dict[UUID, set[UUID]] = {}
    for m in mentions:
        eid = m.entity_id
        if eid not in entity_to_members:
            entity_to_members[eid] = set()
        entity_to_members[eid].add(m.memory_id)

    result = ReflectResult()

    for entity_id, entity_member_ids in entity_to_members.items():
        if len(entity_member_ids) < 2:
            continue
        result.clusters_found += 1

        # ── Revalidate (F1 / §3.3.3) ──
        cluster_ids = list(entity_member_ids)
        clauses = _exact_scope_clauses(work_item)
        clauses.append(Memory.id.in_(cluster_ids))
        clauses.append(Memory.status == MemoryStatus.ACTIVE)
        revalidated = list(session.scalars(
            select(Memory).where(*clauses)
        ).all())

        # Lazy import for is_memory_current
        from akasha.service import is_memory_current
        now = now_utc()
        surviving = [m for m in revalidated if is_memory_current(m, now)]
        if len(surviving) < 2:
            result.skipped += 1
            continue

        # ── Build fingerprint (F3 idempotency) ──
        member_ids_sorted = sorted(str(m.id) for m in surviving)
        member_fingerprint = hashlib.sha256(
            "|".join(member_ids_sorted).encode()
        ).hexdigest()

        # ── Idempotency / re-emit check (F3) ──
        candidate_scope_clauses = []
        pairs = [
            (MemoryCandidate.visibility, work_item.visibility),
            (MemoryCandidate.owner_person_id, work_item.owner_person_id),
            (MemoryCandidate.family_id, work_item.family_id),
            (MemoryCandidate.platform, work_item.platform),
            (MemoryCandidate.context_id, work_item.context_id),
            (MemoryCandidate.project_ref, work_item.project_ref),
        ]
        for col, val in pairs:
            if val is None:
                candidate_scope_clauses.append(col.is_(None))
            else:
                candidate_scope_clauses.append(col == val)

        existing_stmt = (
            select(MemoryCandidate)
            .where(*candidate_scope_clauses)
            .where(MemoryCandidate.status.in_(["pending", "approved"]))
        )
        existing_candidates = list(session.scalars(existing_stmt).all())

        skip_dup = False
        for ec in existing_candidates:
            md = ec.metadata_json
            if not isinstance(md, dict):
                continue
            if not md.get("reflect"):
                continue
            if md.get("entity_id") != str(entity_id):
                continue
            if md.get("reflect_key") != "related_by_entity":
                continue
            if ec.status == "pending":
                skip_dup = True
                break
            if ec.status == "approved":
                if md.get("member_fingerprint") == member_fingerprint:
                    skip_dup = True
                    break
                # Different fingerprint → may re-open; don't skip

        if skip_dup:
            result.skipped += 1
            continue

        # ── Build candidate ──
        sensitivity = max(m.sensitivity for m in surviving)
        content = synth(entity_id, member_ids_sorted)

        candidate = MemoryCandidate(
            owner_person_id=work_item.owner_person_id,
            family_id=work_item.family_id,
            platform=work_item.platform,
            memory_type=MemoryType.SEMANTIC_FACT,
            visibility=work_item.visibility,
            source=SourceKind.INFERRED,
            context_id=work_item.context_id,
            project_ref=work_item.project_ref,
            content=content,
            confidence=0.5,
            importance=0.5,
            sensitivity=sensitivity,
            reason="reflect:related_by_entity",
            status="pending",
            metadata_json={
                "reflect": True,
                "reflect_key": "related_by_entity",
                "entity_id": str(entity_id),
                "member_memory_ids": member_ids_sorted,
                "member_fingerprint": member_fingerprint,
            },
        )

        # ── Post-build assertion: candidate scope columns == work_item ──
        if not _scope_matches_work_item(candidate, work_item):
            result.skipped += 1
            continue

        # ── Insert with IntegrityError safety ──
        sp = session.begin_nested()
        try:
            session.add(candidate)
            session.flush()
            sp.commit()
        except IntegrityError:
            sp.rollback()
            result.skipped += 1
            continue

        result.candidates_created += 1

    return result


def _scope_matches_work_item(candidate: MemoryCandidate, work_item: ReflectWorkItem) -> bool:
    """Assert candidate scope columns == work_item tuple exactly."""
    return (
        candidate.visibility == work_item.visibility
        and candidate.owner_person_id == work_item.owner_person_id
        and candidate.family_id == work_item.family_id
        and candidate.platform == work_item.platform
        and candidate.context_id == work_item.context_id
        and candidate.project_ref == work_item.project_ref
    )
