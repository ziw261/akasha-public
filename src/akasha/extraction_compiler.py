"""Deterministic compiler: envelope → storage rows
(sentiment candidates + entities + relationships).

Phase 4 (A) items #1/#1b: the ONLY writer from an ExtractionEnvelope into DB rows.
Scope/owner derived 100% from the locked source_memory row. Entities, mentions,
and relationships are persisted with identity-only find-or-get (no alias/metadata
merge); visibility is derived from readable mentions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from akasha.belief_extract import ExtractedSentiment, normalize
from akasha.enums import AuditAction, MemoryStatus, Polarity
from akasha.extraction import (
    EntityType,
    ExtractedAssertion,
    ExtractionEnvelope,
    WarningType,
)
from akasha.hindsight import INDEXABLE_VISIBILITIES
from akasha.models import (
    Memory,
    MemoryAuditLog,
    MemoryEntity,
    MemoryEntityMention,
    MemoryRelationship,
    SentimentBelief,
    SentimentBeliefCandidate,
    SentimentBeliefEvidence,
    now_utc,
)

# ── Normalized-key filter helpers (mirror service.py; avoid circular import) ──


def _norm_sql_expr(col):
    """SQL expression mirroring Python normalize() EXACTLY (see service._norm_sql_expr).

    Collapse-all-whitespace FIRST (matches ``strip()`` dropping edge tabs/newlines)
    then btrim; literal regexp args so it matches migration 0011's index. Built
    with ``func`` — NOT a bare ``text()`` clause, whose ``==`` gives ``WHERE false``.
    """
    return func.btrim(
        func.regexp_replace(
            func.lower(col),
            text(r"'\s+'"),
            text("' '"),
            text("'g'"),
        )
    )


def _norm_candidate_filter(
    subject_person_id,
    source_memory_id,
    norm_obj,
    norm_asp,
    polarity,
):
    """Return where-clause list matching migration 0011 expression index."""
    return [
        SentimentBeliefCandidate.subject_person_id == subject_person_id,
        SentimentBeliefCandidate.source_memory_id == source_memory_id,
        _norm_sql_expr(SentimentBeliefCandidate.object) == norm_obj,
        func.coalesce(_norm_sql_expr(SentimentBeliefCandidate.aspect), "")
        == (norm_asp if norm_asp is not None else ""),
        SentimentBeliefCandidate.polarity == polarity,
    ]


def _norm_belief_filter(
    subject_person_id,
    source_memory_id,
    norm_obj,
    norm_asp,
    polarity,
):
    """Return where-clause list for normalized belief/evidence key."""
    return [
        SentimentBelief.subject_person_id == subject_person_id,
        _norm_sql_expr(SentimentBelief.object) == norm_obj,
        func.coalesce(_norm_sql_expr(SentimentBelief.aspect), "")
        == (norm_asp if norm_asp is not None else ""),
        SentimentBeliefEvidence.source_memory_id == source_memory_id,
        SentimentBeliefEvidence.polarity == polarity,
    ]


# Lazy imports to avoid circular import with service.py
# is_memory_current — already imported below in compile_envelope
# _evidence_valid_from — imported below in compile_envelope

# ---------------------------------------------------------------------------
# Parity harness — informational comparison of envelope vs legacy extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParityDiff:
    """Diff between envelope-derived candidates and legacy-sentiment candidates."""

    envelope_only: list[dict] = field(default_factory=list)
    legacy_only: list[dict] = field(default_factory=list)
    common: list[dict] = field(default_factory=list)


def compare_parity(
    envelope_assertions: list[ExtractedAssertion],
    legacy_sentiments: list[ExtractedSentiment],
) -> ParityDiff:
    """Compare envelope-derived assertions vs legacy ``ExtractedSentiment`` output.

    Both are compared by their normalized (object, aspect, polarity) triple.
    ``legacy_sentiments`` are the dataclass instances returned by
    ``default_sentiment_extractor`` (NOT dicts). Informational only — no hard
    threshold in this slice.
    """

    # Build normalized sets
    def _key(obj, aspect, polarity):
        return (normalize(obj), normalize(aspect) if aspect else None, polarity)

    env_set: set[tuple] = set()
    for a in envelope_assertions:
        env_set.add(_key(a.object, a.aspect, str(a.polarity)))

    leg_set: set[tuple] = set()
    for s in legacy_sentiments:
        leg_set.add(_key(s.object, s.aspect, str(s.polarity)))

    common = env_set & leg_set
    env_only = env_set - leg_set
    leg_only = leg_set - env_set

    def _to_dicts(s):
        return [{"object": o, "aspect": a, "polarity": p} for o, a, p in s]

    return ParityDiff(
        envelope_only=_to_dicts(env_only),
        legacy_only=_to_dicts(leg_only),
        common=_to_dicts(common),
    )


@dataclass
class CompileResult:
    """Result of compile_envelope — summary of what was written.

    Mutable: compile_envelope accumulates into it (counts, warnings, ids).
    """

    candidates_created: int = 0
    candidates_skipped: int = 0
    entities_created: int = 0
    mentions_created: int = 0
    relationships_created: int = 0
    warnings: list[tuple[WarningType, str]] = field(default_factory=list)
    audit_candidate_ids: list[str] = field(default_factory=list)


def compile_envelope(
    envelope: ExtractionEnvelope,
    *,
    source_memory_id: UUID,
    session: Session,
) -> CompileResult:
    """Compile an ExtractionEnvelope into sentiment candidates + entity/relationship rows.

    Rules (spec §4.2/#1b):
      1. SELECT … FOR UPDATE re-load source memory; re-check active + current +
         indexable + owner before writing.
      2. Scope/owner derived ONLY from the locked memory row.
      3. Only THING assertions produce candidates.
      4. Idempotent find-or-create under the lock on normalized key.
      5. Persist entities (identity-only, no alias/metadata merge), mentions,
         and relationships from the envelope; scope/family from source_memory.
      6. Best-effort: never raises; per-item error → skip + warn + continue.
      7. Audit log with enum codes + counts + row IDs only (no raw content).

    Parameters
    ----------
    envelope : ExtractionEnvelope
        The parsed envelope (scope keys already stripped in parse).
    source_memory_id : UUID
        The memory id that was the source of extraction.
    session : Session
        Active SQLAlchemy session (caller holds job-level lock).

    Returns
    -------
    CompileResult
        Summary of what was written. Never raises.
    """
    # Lazy imports to avoid circular import (service → extraction_compiler → service)
    from akasha.service import _evidence_valid_from, is_memory_current

    now = now_utc()
    result = CompileResult()

    # ── 1. Row-LOCK + reload for serialized concurrent extraction ──
    memory: Memory | None = session.scalars(
        select(Memory).where(Memory.id == source_memory_id).with_for_update()
    ).first()

    if memory is None:
        result.warnings.append(
            (
                WarningType.MALFORMED_ITEM,
                f"source_memory_id={source_memory_id} not found",
            )
        )
        return result

    # ── Eligibility re-check on the LOCKED row ──
    if memory.status != MemoryStatus.ACTIVE:
        return result  # silently skip — no candidate
    if not is_memory_current(memory, now):
        return result
    if memory.visibility not in INDEXABLE_VISIBILITIES:
        return result
    if memory.owner_person_id is None:
        return result

    # ── 2. Scope/owner derived 100% from memory (envelope values ignored) ──
    subject_person_id = memory.owner_person_id
    scope_owner = memory.owner_person_id
    scope_visibility = memory.visibility
    scope_family_id = memory.family_id
    scope_platform = memory.platform
    scope_context_id = memory.context_id
    scope_project_ref = memory.project_ref

    # ── 3. Process assertions — only THING ──
    for assertion in envelope.assertions:
        # Only THING object_type produces candidates.
        if assertion.object_type != EntityType.THING:
            result.candidates_skipped += 1
            continue

        # Polarity must be valid.
        try:
            Polarity(assertion.polarity)
        except ValueError:
            result.warnings.append(
                (
                    WarningType.MALFORMED_ITEM,
                    "assertion has invalid polarity",
                )
            )
            result.candidates_skipped += 1
            continue

        norm_obj = normalize(assertion.object)
        if not norm_obj:
            result.warnings.append(
                (
                    WarningType.MALFORMED_ITEM,
                    "assertion object normalized to empty",
                )
            )
            result.candidates_skipped += 1
            continue

        # Normalize blank aspect → None
        asp = assertion.aspect
        if asp is not None and not asp.strip():
            asp = None
        norm_asp = normalize(asp) if asp else None
        pol = str(assertion.polarity)

        # ── 4. Idempotent find-or-create under the lock (spec §2.2 precedence) ──
        # Pending/approved conflict check FIRST.
        existing_cand = (
            session.execute(
                select(SentimentBeliefCandidate.id)
                .where(
                    *_norm_candidate_filter(
                        subject_person_id,
                        source_memory_id,
                        norm_obj,
                        norm_asp,
                        pol,
                    ),
                    SentimentBeliefCandidate.status.in_(["pending", "approved"]),
                )
                .limit(1)
            )
            .scalars()
            .first()
        )
        if existing_cand is not None:
            result.candidates_skipped += 1
            continue

        # Rejected-suppression (automated path): existing REJECTED row → skip.
        existing_rejected = (
            session.execute(
                select(SentimentBeliefCandidate.id)
                .where(
                    *_norm_candidate_filter(
                        subject_person_id,
                        source_memory_id,
                        norm_obj,
                        norm_asp,
                        pol,
                    ),
                    SentimentBeliefCandidate.status == "rejected",
                )
                .limit(1)
            )
            .scalars()
            .first()
        )
        if existing_rejected is not None:
            result.candidates_skipped += 1
            continue

        # Check for existing evidence via belief (same dedupe as extract_beliefs_from_memory).
        existing_evidence = (
            session.execute(
                select(SentimentBeliefEvidence.id)
                .join(SentimentBelief)
                .where(
                    *_norm_belief_filter(
                        subject_person_id,
                        source_memory_id,
                        norm_obj,
                        norm_asp,
                        pol,
                    ),
                )
                .limit(1)
            )
            .scalars()
            .first()
        )
        if existing_evidence is not None:
            result.candidates_skipped += 1
            continue

        # ── Create candidate (scope from memory, NEVER from envelope) ──
        candidate = SentimentBeliefCandidate(
            subject_person_id=subject_person_id,
            object=assertion.object,
            aspect=asp,
            source_memory_id=source_memory_id,
            polarity=str(assertion.polarity),
            weight=1.0,
            visibility=scope_visibility,
            owner_person_id=scope_owner,
            family_id=scope_family_id,
            platform=scope_platform,
            context_id=scope_context_id,
            project_ref=scope_project_ref,
            object_type=str(assertion.object_type),
            status="pending",
        )
        sp = session.begin_nested()
        try:
            session.add(candidate)
            session.flush()
            sp.commit()
        except IntegrityError:
            sp.rollback()  # savepoint only; outer tx stays healthy
            result.candidates_skipped += 1
            continue

        result.candidates_created += 1
        result.audit_candidate_ids.append(str(candidate.id))

    # ── 5. Persist entities + mentions + relationships ──

    # Build name→entity_type lookup from envelope entities (subject has no explicit
    # type in ExtractedRelationship — fall back to THING).
    entity_type_map: dict[str, EntityType] = {}
    for ent in envelope.entities:
        entity_type_map[ent.name] = ent.entity_type

    def _entity_type_for(name: str) -> EntityType:
        return entity_type_map.get(name, EntityType.THING)

    # Idempotent mention helper: ensure (entity_id, memory_id) exists.
    # Returns True iff the mention EXISTS after the call (created or already
    # present); False only on a genuine DB failure. Never raises.
    def _ensure_mention(entity_id: UUID) -> bool:
        existing = (
            session.execute(
                select(MemoryEntityMention.id)
                .where(
                    MemoryEntityMention.entity_id == entity_id,
                    MemoryEntityMention.memory_id == source_memory_id,
                )
                .limit(1)
            )
            .scalars()
            .first()
        )
        if existing is not None:
            return True
        mention = MemoryEntityMention(
            entity_id=entity_id,
            memory_id=source_memory_id,
            source_text=None,
        )
        sp = session.begin_nested()
        try:
            session.add(mention)
            session.flush()
            sp.commit()
        except IntegrityError:
            sp.rollback()
            return True  # race lost — the mention already exists
        except SQLAlchemyError:
            sp.rollback()  # genuine per-item DB failure
            return False
        result.mentions_created += 1
        return True

    # Identity-only entity find-or-create (NO alias/metadata merge) that ALSO
    # guarantees a mention to source_memory. A freshly-created entity gets its
    # mention in the SAME savepoint — it can NEVER be left mentionless (the §2.5
    # upsert carve-out relies on "mentionless ⇒ curation vocabulary, not
    # private-derived"). Returns None on any per-item DB failure → caller skips.
    # Never raises (honours compile_envelope's never-raises contract).
    def _find_or_create_entity(name: str, entity_type: EntityType) -> MemoryEntity | None:
        stmt = select(MemoryEntity).where(
            MemoryEntity.entity_type == entity_type,
            func.lower(MemoryEntity.canonical_name) == name.lower(),
            MemoryEntity.family_id.is_(None)
            if scope_family_id is None
            else MemoryEntity.family_id == scope_family_id,
        )
        existing = session.scalar(stmt)
        if existing is not None:
            # Pre-existing shared row (predates this compile) — best-effort mention.
            if not _ensure_mention(existing.id):
                result.warnings.append(
                    (WarningType.MALFORMED_ITEM, "mention not persisted for existing entity")
                )
            return existing
        entity = MemoryEntity(
            entity_type=str(entity_type),
            canonical_name=name,
            family_id=scope_family_id,
            aliases_json=[],
            metadata_json={},
        )
        sp = session.begin_nested()
        try:
            session.add(entity)
            session.flush()
            # Same savepoint: fresh entity + its mention commit or roll back together.
            session.add(MemoryEntityMention(
                entity_id=entity.id, memory_id=source_memory_id, source_text=None,
            ))
            session.flush()
            sp.commit()
        except IntegrityError:
            sp.rollback()
            existing = session.scalar(stmt)  # concurrent create → use the winner
            if existing is not None:
                if not _ensure_mention(existing.id):
                    result.warnings.append(
                        (WarningType.MALFORMED_ITEM, "mention not persisted for existing entity")
                    )
                return existing
            return None
        except SQLAlchemyError:
            sp.rollback()  # e.g. DataError → skip this item (no orphan row)
            return None
        result.entities_created += 1
        result.mentions_created += 1
        return entity

    # ── Entities (each with a guaranteed mention) ──
    for ent in envelope.entities:
        if _find_or_create_entity(ent.name, ent.entity_type) is None:
            result.warnings.append(
                (WarningType.MALFORMED_ITEM, "entity could not be persisted, skipping")
            )

    # ── Relationships ──
    for rel in envelope.relationships:
        # Resolve subject entity (mention guaranteed by the helper)
        subj_type = _entity_type_for(rel.subject)
        subj = _find_or_create_entity(rel.subject, subj_type)
        if subj is None:
            result.warnings.append(
                (WarningType.MALFORMED_ITEM, "relationship subject unpersistable, skipping")
            )
            continue

        # Resolve object (entity XOR value)
        if rel.object_name is not None:
            obj_type = _entity_type_for(rel.object_name)
            obj = _find_or_create_entity(rel.object_name, obj_type)
            if obj is None:
                result.warnings.append(
                    (WarningType.MALFORMED_ITEM, "relationship object unpersistable, skipping")
                )
                continue
            obj_id = obj.id
            obj_value: str | None = None
        elif rel.object_value is not None:
            obj_id = None
            obj_value = rel.object_value
        else:
            result.warnings.append(
                (
                    WarningType.MALFORMED_ITEM,
                    f"relationship subject={rel.subject} predicate={rel.predicate}: "
                    "object_name XOR object_value required, skipping",
                )
            )
            continue

        # Dedupe: skip if same (subject, predicate, object*, source) exists.
        obj_filter = (
            MemoryRelationship.object_entity_id == obj_id
            if obj_id is not None
            else MemoryRelationship.object_value == obj_value
        )
        existing_rel = (
            session.execute(
                select(MemoryRelationship.id)
                .where(
                    MemoryRelationship.subject_entity_id == subj.id,
                    MemoryRelationship.predicate == str(rel.predicate),
                    obj_filter,
                    MemoryRelationship.source_memory_id == source_memory_id,
                )
                .limit(1)
            )
            .scalars()
            .first()
        )
        if existing_rel is not None:
            continue

        valid_from, _ = _evidence_valid_from(memory)

        rel_row = MemoryRelationship(
            subject_entity_id=subj.id,
            predicate=str(rel.predicate),
            object_entity_id=obj_id,
            object_value=obj_value,
            source_memory_id=source_memory_id,
            confidence=rel.confidence,
            valid_from=valid_from,
            valid_until=None,
            metadata_json={},
        )
        sp = session.begin_nested()
        try:
            session.add(rel_row)
            session.flush()
            sp.commit()
        except IntegrityError:
            sp.rollback()
            continue
        except SQLAlchemyError:
            sp.rollback()  # best-effort: skip on any per-item DB failure
            result.warnings.append(
                (WarningType.MALFORMED_ITEM, "relationship could not be persisted, skipping")
            )
            continue
        result.relationships_created += 1

    # ── 7. Audit log ──
    if (
        result.candidates_created > 0
        or result.warnings
        or result.entities_created > 0
        or result.mentions_created > 0
        or result.relationships_created > 0
    ):
        audit_reason = (
            f"envelope_compile:created={result.candidates_created}"
            f";skipped={result.candidates_skipped}"
        )
        if (
            result.entities_created > 0
            or result.mentions_created > 0
            or result.relationships_created > 0
        ):
            audit_reason += (
                f";entities={result.entities_created}"
                f";mentions={result.mentions_created}"
                f";relationships={result.relationships_created}"
            )
        if result.warnings:
            wcodes = ";".join(str(w[0]) for w in result.warnings)
            audit_reason += f";warnings=[{wcodes}]"
        if result.audit_candidate_ids:
            audit_reason += f";candidate_ids={result.audit_candidate_ids}"

        session.add(
            MemoryAuditLog(
                action=AuditAction.BELIEF_CANDIDATE_CREATED,
                memory_id=source_memory_id,
                actor_person_id=None,
                caller_agent="akasha_worker",
                surface_context="worker",
                context_id=None,
                reason=audit_reason,
                metadata_json={"purpose": "ops"},
            )
        )

    return result
