"""Reflect auto-refresh (Feature A1).

Enumerates the distinct exact scopes over ACTIVE memories and re-runs Reflect v1 for
each, so consolidation candidates stay current as new memories arrive. Candidate-only
(run_reflect never auto-activates), scope-exact, idempotent — this only schedules the
existing run_reflect across scopes.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from akasha.enums import MemoryStatus
from akasha.models import Memory
from akasha.reflect import run_reflect
from akasha.schemas import ReflectWorkItem

_SCOPE_COLS = (
    Memory.visibility,
    Memory.owner_person_id,
    Memory.family_id,
    Memory.platform,
    Memory.context_id,
    Memory.project_ref,
)


def refresh_reflect_scopes(session: Session, *, settings, limit: int = 100) -> dict:
    """Re-run Reflect for up to ``limit`` distinct ACTIVE-memory scopes.

    Gated by BOTH ``reflect_enabled`` and ``reflect_auto_refresh_enabled`` (returns a
    zeroed summary when either is off). Each distinct 6-column scope is turned into a
    ReflectWorkItem and passed to run_reflect, which owns the scope-exact fence,
    candidate-only output, per-scope advisory lock, and is_memory_current filtering.

    Returns a summary: {"scopes", "clusters_found", "candidates_created", "skipped"}.
    """
    summary = {"scopes": 0, "clusters_found": 0, "candidates_created": 0, "skipped": 0}
    if not (getattr(settings, "reflect_enabled", False)
            and getattr(settings, "reflect_auto_refresh_enabled", False)):
        return summary

    scope_rows = session.execute(
        select(*_SCOPE_COLS)
        .where(Memory.status == MemoryStatus.ACTIVE)
        .distinct()
        .order_by(*_SCOPE_COLS)
        .limit(limit)
    ).all()

    for visibility, owner_person_id, family_id, platform, context_id, project_ref in scope_rows:
        work_item = ReflectWorkItem(
            visibility=visibility,
            owner_person_id=owner_person_id,
            family_id=family_id,
            platform=platform,
            context_id=context_id,
            project_ref=project_ref,
        )
        result = run_reflect(session, work_item, settings=settings)
        summary["scopes"] += 1
        summary["clusters_found"] += result.clusters_found
        summary["candidates_created"] += result.candidates_created
        summary["skipped"] += result.skipped

    return summary
