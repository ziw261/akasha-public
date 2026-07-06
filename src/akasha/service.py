import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import String, false, func, or_, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from akasha.belief import (
    DEFAULT_BELIEF_PARAMS,
    BeliefParams,
    project_belief_as_of,
    recompute_belief,
)
from akasha.belief_extract import (
    MemorySentimentExtractor,
    SentimentExtractor,
    default_envelope_extractor,
    default_sentiment_extractor,
    deterministic_affect_extractions,
    normalize,
)
from akasha.embeddings import EmbeddingGenerator
from akasha.enums import (
    AuditAction,
    BeliefState,
    MemoryStatus,
    MemoryType,
    ObjectType,
    Polarity,
    PolicyDecision,
    SourceKind,
    SurfaceContext,
    ValidTimeBasis,
    Visibility,
)
from akasha.extraction_compiler import compile_envelope
from akasha.hindsight import (
    INDEXABLE_VISIBILITIES,
    HindsightClient,
    HindsightConfig,
    HindsightError,
    is_indexable_visibility,
)
from akasha.hindsight_sync import (
    add_job_on_conflict,
    enqueue_hindsight_invalidate,
    enqueue_hindsight_sync,
    invalidate_memory_in_hindsight,
    sync_memory_to_hindsight,
)
from akasha.models import (
    CompiledBlock,
    ConversationContext,
    Episode,
    Family,
    HindsightSync,
    Memory,
    MemoryAccessPolicy,
    MemoryAuditLog,
    MemoryCandidate,
    MemoryConflict,
    MemoryEmbedding,
    MemoryEntity,
    MemoryEntityMention,
    MemoryJob,
    MemoryRelationship,
    MemorySource,
    Person,
    PersonaMood,
    PersonaMoodEvidence,
    PersonIdentity,
    SentimentBelief,
    SentimentBeliefCandidate,
    SentimentBeliefEvidence,
    TemporaryAccessGrant,
    now_utc,
)
from akasha.policy import can_forget_memory, can_read_block, can_read_memory, can_write_memory
from akasha.schemas import (
    BeliefCandidateCreateRequest,
    BeliefCandidateDecisionRequest,
    BeliefCandidateListRequest,
    BeliefCatchupJob,
    CompiledBlockUpsert,
    CompiledBlockUpsertRequest,
    ContextEnvelope,
    ConversationContextCreate,
    EpisodeCreate,
    FamilyCreate,
    MemoryAccessPolicyCreate,
    MemoryAuditLogListRequest,
    MemoryCandidateDecisionRequest,
    MemoryCandidateExtractRequest,
    MemoryCandidateListRequest,
    MemoryConflictCreate,
    MemoryConflictResolve,
    MemoryCreate,
    MemoryEmbeddingBackfillJob,
    MemoryEmbeddingCreate,
    MemoryEmbeddingGenerateJob,
    MemoryEntityCreate,
    MemoryEntityMentionCreate,
    MemoryEntitySearchRequest,
    MemoryExpireDueJob,
    MemoryJobClaimRequest,
    MemoryJobCreate,
    MemoryJobFailRequest,
    MemoryRelationshipCreate,
    MemoryRelationshipSearchRequest,
    PersonaMoodReinforce,
    PersonCreate,
    PersonIdentityCreate,
    PromptPacketRequest,
    ReconciliationDetectJob,
    ReflectRefreshJob,
    SalienceSurfaceRequest,
    SearchRequest,
    TemporaryAccessGrantCreate,
)
from akasha.settings import Settings, load_settings


class PolicyError(Exception):
    pass


def _is_interpersonal(object_type: str) -> bool:
    """Interpersonal = object is a PERSON or PERSON_PROXY."""
    return object_type in (ObjectType.PERSON.value, ObjectType.PERSON_PROXY.value)


def _should_auto_approve(policy: str, *, is_private: bool, is_interpersonal: bool) -> bool:
    """Shared auto-approve decision: interpersonal ALWAYS manual, regardless of policy."""
    if is_interpersonal:
        return False
    return policy == "auto" or (policy == "non_private_auto" and not is_private)


def _open_evidence_tuples(
    evidence_rows: list[SentimentBeliefEvidence], now: datetime,
) -> list[tuple]:
    """Filter evidence rows to currently-OPEN ones and return (polarity, weight, created_at) tuples.

    A row is open iff (valid_from is None OR valid_from <= now) AND
    (valid_to is None OR valid_to > now).  Future-dated valid_from rows are
    excluded; closed (valid_to set) rows are excluded.  Used at ALL recompute
    call sites so the stored current projection is always over open-now evidence.
    """
    kept = []
    for e in evidence_rows:
        if e.valid_from is not None and e.valid_from > now:
            continue
        if e.valid_to is not None and e.valid_to <= now:
            continue
        kept.append((e.polarity, e.weight, e.created_at))
    return kept


def _evidence_valid_from(memory: Memory) -> tuple[datetime, ValidTimeBasis]:
    """Derive valid_from + basis from a source Memory (NOT candidate/LLM/envelope).

    event_date is the memory's factual event time (written only from
    payload.event_date, defaults None). When set, it is the authoritative
    valid_from. Otherwise fall back to created_at.
    """
    if memory.event_date is not None:
        return (memory.event_date, ValidTimeBasis.SOURCE_MEMORY_EVENT_DATE)
    return (memory.created_at, ValidTimeBasis.SOURCE_MEMORY_CREATED_AT)


def _norm_sql_expr(col):
    """SQL expression mirroring Python normalize() EXACTLY.

    Python normalize == ``re.sub(r"\\s+", " ", s.strip().lower())``: strip() drops
    ALL edge whitespace (tabs/newlines too), then inner runs collapse. So we must
    collapse-all-whitespace FIRST, then btrim — ``btrim`` alone only trims spaces
    and would leave edge tabs as literal edge spaces (parity drift).

    Regexp args are SQL literals (via ``text``) so this renders textually
    identical to migration 0011's expression index (planner can use it). Built
    with ``func`` — NOT a bare ``text()`` clause, whose ``==`` collapses to
    ``WHERE false``.
    """
    return func.btrim(
        func.regexp_replace(
            func.lower(col), text(r"'\s+'"), text("' '"), text("'g'"),
        )
    )


def _norm_candidate_filter(
    subject_person_id, source_memory_id, norm_obj, norm_asp, polarity,
):
    """Return SQLAlchemy where-clause list for the normalized candidate key.

    Matches the expression index in migration 0011 exactly (regexp_replace +
    lower + btrim + COALESCE for blank-aspect→'' parity). Used for both
    conflict lookup and rejected-suppression checks.
    """
    return [
        SentimentBeliefCandidate.subject_person_id == subject_person_id,
        SentimentBeliefCandidate.source_memory_id == source_memory_id,
        _norm_sql_expr(SentimentBeliefCandidate.object) == norm_obj,
        func.coalesce(_norm_sql_expr(SentimentBeliefCandidate.aspect), "")
        == (norm_asp if norm_asp is not None else ""),
        SentimentBeliefCandidate.polarity == polarity,
    ]


def _norm_belief_filter(
    subject_person_id, source_memory_id, norm_obj, norm_asp, polarity,
):
    """Return SQLAlchemy where-clause list for normalized belief/evidence key."""
    return [
        SentimentBelief.subject_person_id == subject_person_id,
        _norm_sql_expr(SentimentBelief.object) == norm_obj,
        func.coalesce(_norm_sql_expr(SentimentBelief.aspect), "")
        == (norm_asp if norm_asp is not None else ""),
        SentimentBeliefEvidence.source_memory_id == source_memory_id,
        SentimentBeliefEvidence.polarity == polarity,
    ]


class ConflictError(Exception):
    pass


MEMORY_JOB_TYPES = frozenset(
    {
        "belief.catchup_recompute",
        "belief.extract",
        "compiled_block.upsert",
        "hindsight.invalidate",
        "hindsight.sync",
        "memory.expire_due",
        "memory_embedding.backfill",
        "memory_embedding.upsert",
        "memory_embedding.generate",
        "memory_candidates.extract",
        "reconciliation.detect",
        "reflect.refresh",
    }
)
EMBEDDING_PROVIDER_JOB_TYPES = frozenset(
    {"memory_embedding.backfill", "memory_embedding.generate"}
)
PROVIDERLESS_MEMORY_JOB_TYPES = sorted(MEMORY_JOB_TYPES - EMBEDDING_PROVIDER_JOB_TYPES)


_LEXICAL_TOKEN_RE = re.compile(r"[0-9A-Za-z]+")
_LEXICAL_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "for",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "who",
}


@dataclass(frozen=True)
class AffectParams:
    """Tunable constants behind the single capped affect reweight (C0.4).

    The formula shape and axis names are frozen in docs/phase-1.md; only these
    numbers vary. Defaults mirror Settings defaults.
    """

    salience_halflife_seconds: float = 604800.0
    salience_emotion_factor: float = 2.0
    reweight_cap: float = 0.25
    salience_weight: float = 0.5
    mood_weight: float = 0.5
    mood_halflife_seconds: float = 86400.0

    @classmethod
    def from_settings(cls, settings) -> "AffectParams":
        return cls(
            salience_halflife_seconds=settings.affect_salience_halflife_seconds,
            salience_emotion_factor=settings.affect_salience_emotion_factor,
            reweight_cap=settings.affect_reweight_cap,
            salience_weight=settings.affect_salience_weight,
            mood_weight=settings.affect_mood_weight,
            mood_halflife_seconds=settings.affect_mood_halflife_seconds,
        )


DEFAULT_AFFECT_PARAMS = AffectParams()


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def read_time_salience(memory: Memory, now, params: AffectParams = DEFAULT_AFFECT_PARAMS) -> float:
    """`memory_salience` axis (C): read-time Ebbinghaus decay of `salience_weight`.

    High-emotion memories (high arousal or |valence|) decay slower. Computed purely
    from stored columns and the single request `now` — no background mutator, so
    reads are deterministic. Returns a value in [0, 1].
    """

    weight = memory.salience_weight or 0.0
    if weight <= 0.0:
        return 0.0
    reference = memory.last_reinforced_at or memory.created_at
    if reference is None:
        return _clamp(weight, 0.0, 1.0)
    elapsed = (now - reference).total_seconds()
    if elapsed <= 0.0:
        return _clamp(weight, 0.0, 1.0)
    intensity = max(abs(memory.valence or 0.0), memory.arousal or 0.0)
    half_life = params.salience_halflife_seconds * (
        1.0 + params.salience_emotion_factor * intensity
    )
    if half_life <= 0.0:
        return 0.0
    decay = 0.5 ** (elapsed / half_life)
    return _clamp(weight * decay, 0.0, 1.0)


def _apply_affect_reweight(
    memories: list[Memory],
    now,
    params: AffectParams,
    mood_congruence=None,
) -> list[Memory]:
    """Single capped reweight at pipeline step 4 (C0.4/C0.5).

    Input order is the relevance ranking from step 3. `relevance` is derived from
    0-based rank position (C0-D7) so the cap has identical power under any ranker.
    Affect is a single additive term clamped to ±reweight_cap, applied as a stable
    reorder; it can reorder within the eligible set but never change its membership.
    `mood_congruence`, when given, is a callable memory -> float in [-1, 1] (1c).
    """

    count = len(memories)
    if count <= 1:
        return list(memories)
    scored = []
    for index, memory in enumerate(memories):
        relevance = 1.0 - index / (count - 1)
        salience = read_time_salience(memory, now, params)
        affect_adj = params.salience_weight * (salience - 0.5)
        if mood_congruence is not None:
            affect_adj += params.mood_weight * mood_congruence(memory)
        affect_adj = _clamp(affect_adj, -params.reweight_cap, params.reweight_cap)
        final = relevance + affect_adj
        scored.append((index, final, memory))
    # Stable: highest final first, ties keep prior (relevance) order via the index.
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [memory for _index, _final, memory in scored]


def _order_by_salience(
    memories: list[Memory], now, params: AffectParams
) -> list[Memory]:
    """Order an already-eligible set by read-time `memory_salience`, descending.

    Stable: ties fall back to recency then the unique memory id, so repeated reads
    are structurally deterministic regardless of candidate row order. This is the
    (C) weight-pool ordering for the salience-surfacing recall path.
    """

    scored = []
    for memory in memories:
        salience = read_time_salience(memory, now, params)
        created = memory.created_at.timestamp() if memory.created_at else 0.0
        scored.append((salience, created, memory))
    scored.sort(key=lambda item: (-item[0], -item[1], str(item[2].id)))
    return [memory for _salience, _created, memory in scored]


def read_time_mood_valence(
    mood: "PersonaMood", now, params: AffectParams = DEFAULT_AFFECT_PARAMS
) -> float:
    """Persona mood valence (B-lite) decayed toward `baseline` at read time.

    Computed only from stored columns and the single request `now`; no background
    mutator. Returns a value in [-1, 1].
    """

    baseline = mood.baseline or 0.0
    valence = mood.valence if mood.valence is not None else baseline
    reference = mood.last_updated_at
    if reference is None:
        return _clamp(valence, -1.0, 1.0)
    elapsed = (now - reference).total_seconds()
    if elapsed <= 0.0:
        return _clamp(valence, -1.0, 1.0)
    half_life = params.mood_halflife_seconds
    if half_life <= 0.0:
        return _clamp(baseline, -1.0, 1.0)
    decayed = baseline + (valence - baseline) * (0.5 ** (elapsed / half_life))
    return _clamp(decayed, -1.0, 1.0)


def _mood_scope_key(
    subject_person_id,
    visibility,
    owner_person_id,
    family_id,
    context_id,
    project_ref,
    platform,
):
    return (
        subject_person_id,
        _enum_value(visibility),
        owner_person_id,
        family_id,
        context_id,
        project_ref,
        platform,
    )


def _build_mood_congruence(session: Session, context: ContextEnvelope, now, params: AffectParams):
    """Return a `memory -> mood_congruence` callable per the frozen C0-D8 predicate.

    Mood rows are matched by **exact null-safe equality on every scope column** of
    the candidate (no broader fallback), with the mood subject/owner pinned to the
    candidate's `owner_person_id`. This makes cross-scope mood influence structurally
    impossible: a family-visible candidate can only read a family-scoped mood row.
    """

    persona = _enum_value(context.persona)
    rows = session.scalars(
        select(PersonaMood).where(PersonaMood.persona == persona)
    ).all()
    index: dict[tuple, float] = {}
    for row in rows:
        key = _mood_scope_key(
            row.subject_person_id,
            row.visibility,
            row.owner_person_id,
            row.family_id,
            row.context_id,
            row.project_ref,
            row.platform,
        )
        index[key] = read_time_mood_valence(row, now, params)

    def mood_congruence(memory: Memory) -> float:
        if memory.valence is None:
            return 0.0
        key = _mood_scope_key(
            memory.owner_person_id,
            memory.visibility,
            memory.owner_person_id,
            memory.family_id,
            memory.context_id,
            memory.project_ref,
            memory.platform,
        )
        mood_valence = index.get(key)
        if mood_valence is None:
            return 0.0
        return _clamp(mood_valence * memory.valence, -1.0, 1.0)

    return mood_congruence


def _find_scoped_mood(session: Session, persona: str, memory: Memory) -> PersonaMood | None:
    target_key = _mood_scope_key(
        memory.owner_person_id,
        memory.visibility,
        memory.owner_person_id,
        memory.family_id,
        memory.context_id,
        memory.project_ref,
        memory.platform,
    )
    for row in session.scalars(
        select(PersonaMood).where(PersonaMood.persona == persona)
    ).all():
        key = _mood_scope_key(
            row.subject_person_id,
            row.visibility,
            row.owner_person_id,
            row.family_id,
            row.context_id,
            row.project_ref,
            row.platform,
        )
        if key == target_key:
            return row
    return None


def reinforce_persona_mood(
    session: Session,
    payload: "PersonaMoodReinforce",
    *,
    affect_params: AffectParams | None = None,
) -> PersonaMood:
    """Reinforce the scoped persona mood (B-lite) from one eligible source memory.

    Same-scope rule (C0-D5/meet-of-sources): the mood row inherits the source
    memory's exact scope, and `_get_readable_memory` guarantees the caller is
    eligible for that scope — so a non-private caller can never move a private
    mood row. Decay-to-now then apply the bounded delta; record evidence; bump the
    optimistic version under a row lock (constraint 7).
    """

    resolved = affect_params or DEFAULT_AFFECT_PARAMS
    memory = _get_readable_memory(session, payload.context, payload.source_memory_id)
    now = now_utc()
    persona = _enum_value(payload.context.persona)
    visibility = _enum_value(memory.visibility)

    existing = _find_scoped_mood(session, persona, memory)
    if existing is None:
        mood = PersonaMood(
            persona=persona,
            subject_person_id=memory.owner_person_id,
            visibility=visibility,
            owner_person_id=memory.owner_person_id,
            family_id=memory.family_id,
            context_id=memory.context_id,
            project_ref=memory.project_ref,
            platform=memory.platform,
            surface_context=_enum_value(payload.context.surface_context),
            baseline=payload.baseline,
            valence=_clamp(payload.baseline + payload.valence_delta, -1.0, 1.0),
            last_updated_at=now,
            version=1,
        )
        session.add(mood)
        try:
            session.flush()
        except IntegrityError as exc:
            # A concurrent writer created the same-scope row first; reconcile onto it.
            session.rollback()
            memory = _get_readable_memory(session, payload.context, payload.source_memory_id)
            existing = _find_scoped_mood(session, persona, memory)
            if existing is None:
                raise ConflictError("persona mood reinforcement conflict") from exc
            mood = _reinforce_existing_mood(session, existing, payload, resolved, now)
    else:
        mood = _reinforce_existing_mood(session, existing, payload, resolved, now)

    session.add(
        PersonaMoodEvidence(
            persona_mood_id=mood.id,
            source_memory_id=memory.id,
            valence_delta=payload.valence_delta,
        )
    )
    session.flush()
    return mood


def _reinforce_existing_mood(
    session: Session,
    existing: PersonaMood,
    payload: "PersonaMoodReinforce",
    params: AffectParams,
    now,
) -> PersonaMood:
    # populate_existing forces a fresh SELECT ... FOR UPDATE even though
    # _find_scoped_mood already loaded this row into the identity map, so the row
    # is actually locked before we decay/apply/bump version (constraint 7).
    locked = session.get(
        PersonaMood, existing.id, with_for_update=True, populate_existing=True
    )
    if locked is None:
        return existing
    decayed = read_time_mood_valence(locked, now, params)
    locked.valence = _clamp(decayed + payload.valence_delta, -1.0, 1.0)
    locked.surface_context = _enum_value(payload.context.surface_context)
    locked.last_updated_at = now
    locked.version += 1
    locked.updated_at = now
    return locked


@dataclass(frozen=True)
class _CandidateDefaults:
    owner_person_id: UUID | None
    family_id: UUID | None
    platform: str | None
    visibility: Visibility
    context_id: str | None
    project_ref: str | None


def create_family(session: Session, payload: FamilyCreate) -> Family:
    family = Family(display_name=payload.display_name)
    session.add(family)
    session.flush()
    return family


def list_families(session: Session) -> list[Family]:
    return list(session.scalars(select(Family).order_by(Family.display_name.asc())).all())


def create_person(session: Session, payload: PersonCreate) -> Person:
    if payload.family_id and session.get(Family, payload.family_id) is None:
        raise KeyError(str(payload.family_id))
    person = Person(display_name=payload.display_name, family_id=payload.family_id)
    session.add(person)
    session.flush()
    return person


def list_persons(session: Session) -> list[Person]:
    return list(session.scalars(select(Person).order_by(Person.display_name.asc())).all())


def create_person_identity(session: Session, payload: PersonIdentityCreate) -> PersonIdentity:
    if session.get(Person, payload.person_id) is None:
        raise KeyError(str(payload.person_id))

    identity = PersonIdentity(
        person_id=payload.person_id,
        platform=payload.platform,
        platform_user_id=payload.platform_user_id,
        display_name=payload.display_name,
    )
    session.add(identity)
    try:
        session.flush()
    except IntegrityError as exc:
        raise ConflictError("identity already exists for platform user") from exc
    return identity


def resolve_person_identity(
    session: Session, platform: str, platform_user_id: str
) -> Person | None:
    stmt = (
        select(Person)
        .join(PersonIdentity, PersonIdentity.person_id == Person.id)
        .where(
            PersonIdentity.platform == platform,
            PersonIdentity.platform_user_id == platform_user_id,
        )
    )
    return session.scalar(stmt)


def validate_context_envelope(session: Session, context: ContextEnvelope) -> None:
    person = None
    if context.actor_person_id:
        person = session.get(Person, context.actor_person_id)
        if person is None:
            raise PolicyError("actor person not found")

    if context.platform_user_id:
        identity = session.scalar(
            select(PersonIdentity).where(
                PersonIdentity.platform == context.platform,
                PersonIdentity.platform_user_id == context.platform_user_id,
            )
        )
        if identity is None:
            raise PolicyError("platform identity not found")
        if context.actor_person_id is None:
            raise PolicyError("platform identity requires actor_person_id")
        if identity.person_id != context.actor_person_id:
            raise PolicyError("platform identity does not match actor_person_id")
    elif context.actor_person_id and context.platform != "cli":
        raise PolicyError("platform_user_id is required for non-CLI actor contexts")

    if context.family_id and person is not None and person.family_id != context.family_id:
        raise PolicyError("actor person does not belong to context family")

    if context.context_id and context.surface_context not in {
        SurfaceContext.PRIVATE_CLI,
        SurfaceContext.REPO_CLI,
    }:
        conversation_context = session.scalar(
            select(ConversationContext).where(
                ConversationContext.platform == context.platform,
                ConversationContext.context_id == context.context_id,
            )
        )
        if conversation_context is None:
            raise PolicyError("conversation context not found")
        if conversation_context.context_type != context.surface_context:
            raise PolicyError("conversation context type does not match surface context")
        if context.family_id != conversation_context.family_id:
            raise PolicyError("conversation context family does not match context family")


def upsert_conversation_context(
    session: Session, payload: ConversationContextCreate
) -> ConversationContext:
    if payload.family_id and session.get(Family, payload.family_id) is None:
        raise KeyError(str(payload.family_id))
    stmt = select(ConversationContext).where(
        ConversationContext.platform == payload.platform,
        ConversationContext.context_id == payload.context_id,
    )
    context = session.scalar(stmt)
    if context is None:
        context = ConversationContext(
            platform=payload.platform,
            context_id=payload.context_id,
            context_type=payload.context_type,
            family_id=payload.family_id,
            display_name=payload.display_name,
        )
        session.add(context)
    else:
        context.context_type = payload.context_type
        context.family_id = payload.family_id
        context.display_name = payload.display_name
    session.flush()
    return context


def list_conversation_contexts(session: Session) -> list[ConversationContext]:
    stmt = select(ConversationContext).order_by(
        ConversationContext.platform.asc(), ConversationContext.context_id.asc()
    )
    return list(session.scalars(stmt).all())


def create_episode(session: Session, payload: EpisodeCreate) -> Episode:
    if payload.actor_person_id and session.get(Person, payload.actor_person_id) is None:
        raise KeyError(str(payload.actor_person_id))
    episode = Episode(
        actor_person_id=payload.actor_person_id,
        platform=payload.platform,
        context_id=payload.context_id,
        source_ref=payload.source_ref,
        content=payload.content,
        metadata_json=payload.metadata,
        expires_at=payload.expires_at,
    )
    session.add(episode)
    session.flush()
    return episode


def list_episodes(session: Session, limit: int = 100) -> list[Episode]:
    stmt = select(Episode).order_by(Episode.created_at.desc()).limit(limit)
    return list(session.scalars(stmt).all())


def create_access_policy(
    session: Session, payload: MemoryAccessPolicyCreate
) -> MemoryAccessPolicy:
    policy = MemoryAccessPolicy(
        subject_agent=_enum_value(payload.subject_agent),
        actor_person_id=payload.actor_person_id,
        context_type=_enum_value(payload.context_type),
        memory_scope=_enum_value(payload.memory_scope),
        memory_type=_enum_value(payload.memory_type),
        sensitivity_max=payload.sensitivity_max,
        decision=payload.decision,
        expires_at=payload.expires_at,
        created_by_admin=payload.created_by_admin,
        reason=payload.reason,
    )
    session.add(policy)
    session.flush()
    return policy


def list_access_policies(session: Session) -> list[MemoryAccessPolicy]:
    stmt = select(MemoryAccessPolicy).order_by(MemoryAccessPolicy.created_at.desc())
    return list(session.scalars(stmt).all())


def create_temporary_grant(
    session: Session, payload: TemporaryAccessGrantCreate
) -> TemporaryAccessGrant:
    grant = TemporaryAccessGrant(
        subject_agent=_enum_value(payload.subject_agent),
        actor_person_id=payload.actor_person_id,
        memory_scope=_enum_value(payload.memory_scope),
        memory_type=_enum_value(payload.memory_type),
        context_id=payload.context_id,
        purpose=_enum_value(payload.purpose),
        expires_at=payload.expires_at,
        grantor_person_id=payload.grantor_person_id,
        reason=payload.reason,
    )
    session.add(grant)
    session.flush()
    return grant


def list_temporary_grants(session: Session) -> list[TemporaryAccessGrant]:
    stmt = select(TemporaryAccessGrant).order_by(TemporaryAccessGrant.expires_at.desc())
    return list(session.scalars(stmt).all())


def list_audit_logs(session: Session, payload: MemoryAuditLogListRequest) -> list[MemoryAuditLog]:
    stmt = select(MemoryAuditLog)
    if payload.action:
        stmt = stmt.where(MemoryAuditLog.action == payload.action)
    if payload.memory_id:
        stmt = stmt.where(MemoryAuditLog.memory_id == payload.memory_id)
    stmt = stmt.order_by(MemoryAuditLog.created_at.desc()).limit(payload.limit)
    return list(session.scalars(stmt).all())


def _upsert_visible(session: Session, context: ContextEnvelope, entity: MemoryEntity) -> bool:
    has_any = session.scalar(
        select(MemoryEntityMention.id).where(
            MemoryEntityMention.entity_id == entity.id
        ).limit(1)
    ) is not None
    if not has_any:
        return True  # mentionless curation vocabulary — caller's own input
    return _entity_has_readable_mention(session, context, entity.id)


def upsert_memory_entity(session: Session, payload: MemoryEntityCreate) -> MemoryEntity:
    if payload.family_id and payload.family_id != payload.context.family_id:
        raise PolicyError("entity family does not match context")
    if payload.family_id and session.get(Family, payload.family_id) is None:
        raise KeyError(str(payload.family_id))

    stmt = select(MemoryEntity).where(
        MemoryEntity.entity_type == payload.entity_type,
        func.lower(MemoryEntity.canonical_name) == payload.canonical_name.lower(),
        MemoryEntity.family_id.is_(None)
        if payload.family_id is None
        else MemoryEntity.family_id == payload.family_id,
    )
    entity = session.scalar(stmt)
    if entity is None:
        entity = MemoryEntity(
            entity_type=payload.entity_type,
            canonical_name=payload.canonical_name,
            family_id=payload.family_id,
            aliases_json=payload.aliases,
            metadata_json=payload.metadata,
        )
        session.add(entity)
    else:
        if not _upsert_visible(session, payload.context, entity):
            raise PolicyError("entity access denied")
        entity.aliases_json = _merge_aliases(entity.aliases_json, payload.aliases)
        entity.metadata_json = {**entity.metadata_json, **payload.metadata}
        entity.updated_at = now_utc()
    try:
        session.flush()
    except IntegrityError:
        session.rollback()
        entity = session.scalar(stmt)
        if entity is None:
            raise
        if not _upsert_visible(session, payload.context, entity):
            raise PolicyError("entity access denied") from None
    return entity


def search_memory_entities(
    session: Session, payload: MemoryEntitySearchRequest
) -> list[MemoryEntity]:
    stmt = select(MemoryEntity).order_by(MemoryEntity.canonical_name.asc())
    if payload.entity_type:
        stmt = stmt.where(MemoryEntity.entity_type == payload.entity_type)
    if payload.family_id:
        if payload.family_id != payload.context.family_id:
            raise PolicyError("entity family does not match context")
        stmt = stmt.where(MemoryEntity.family_id == payload.family_id)
    else:
        stmt = stmt.where(
            (MemoryEntity.family_id.is_(None))
            | (MemoryEntity.family_id == payload.context.family_id)
        )
    if not payload.query:
        # No DB limit before the readable-mention filter: limiting first could
        # drop the caller's own visible entities behind non-readable rows in the
        # canonical_name ordering. Filter, THEN slice (entities are family-scale).
        entities = list(session.scalars(stmt).all())
        entities = [
            e for e in entities
            if _entity_has_readable_mention(session, payload.context, e.id)
        ]
        return entities[: payload.limit]

    needle = payload.query.casefold()
    needle_like = f"%{payload.query.lower()}%"
    stmt = stmt.where(
        or_(
            func.lower(MemoryEntity.canonical_name).like(needle_like),
            func.lower(MemoryEntity.aliases_json.cast(String)).like(needle_like),
        )
    )
    entities = list(session.scalars(stmt).all())
    entities = [
        entity
        for entity in entities
        if needle in entity.canonical_name.casefold()
        or any(needle in str(alias).casefold() for alias in (entity.aliases_json or []))
    ]
    entities = [
        e for e in entities
        if _entity_has_readable_mention(session, payload.context, e.id)
    ]
    return entities[: payload.limit]


def create_memory_entity_mention(
    session: Session, payload: MemoryEntityMentionCreate
) -> MemoryEntityMention:
    entity = _get_visible_entity(
        session, payload.context, payload.entity_id,
        require_readable_mention=False,
    )
    _get_readable_memory(session, payload.context, payload.memory_id)
    mention = session.scalar(
        select(MemoryEntityMention).where(
            MemoryEntityMention.entity_id == entity.id,
            MemoryEntityMention.memory_id == payload.memory_id,
        )
    )
    if mention is not None:
        if payload.source_text:
            mention.source_text = payload.source_text
        return mention
    mention = MemoryEntityMention(
        entity_id=entity.id,
        memory_id=payload.memory_id,
        source_text=payload.source_text,
    )
    session.add(mention)
    session.flush()
    return mention


def create_memory_relationship(
    session: Session, payload: MemoryRelationshipCreate
) -> MemoryRelationship:
    _get_visible_entity(session, payload.context, payload.subject_entity_id)
    if payload.object_entity_id:
        _get_visible_entity(session, payload.context, payload.object_entity_id)
    if payload.source_memory_id:
        _get_readable_memory(session, payload.context, payload.source_memory_id)
    relationship = MemoryRelationship(
        subject_entity_id=payload.subject_entity_id,
        predicate=payload.predicate,
        object_entity_id=payload.object_entity_id,
        object_value=payload.object_value,
        source_memory_id=payload.source_memory_id,
        confidence=payload.confidence,
        valid_from=payload.valid_from,
        valid_until=payload.valid_until,
        metadata_json=payload.metadata,
    )
    session.add(relationship)
    session.flush()
    return relationship


def search_memory_relationships(
    session: Session, payload: MemoryRelationshipSearchRequest
) -> list[MemoryRelationship]:
    stmt = select(MemoryRelationship).order_by(MemoryRelationship.created_at.desc())
    if payload.entity_id:
        _get_visible_entity(session, payload.context, payload.entity_id)
        stmt = stmt.where(
            (MemoryRelationship.subject_entity_id == payload.entity_id)
            | (MemoryRelationship.object_entity_id == payload.entity_id)
        )
    if payload.predicate:
        stmt = stmt.where(MemoryRelationship.predicate == payload.predicate)
    relationships = list(session.scalars(stmt.limit(payload.limit * 5)).all())
    visible = [
        relationship
        for relationship in relationships
        if _relationship_visible(session, payload.context, relationship)
    ]
    return visible[: payload.limit]


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def upsert_compiled_block(
    session: Session, context: ContextEnvelope, payload: CompiledBlockUpsert
) -> CompiledBlock:
    platform = payload.platform or context.platform
    memory_like = MemoryCreate(
        owner_person_id=payload.owner_person_id,
        family_id=payload.family_id,
        platform=platform,
        memory_type=MemoryType.SEMANTIC_FACT,
        content=payload.content,
        visibility=payload.block_scope,
        context_id=payload.context_id,
        project_ref=payload.project_ref,
    )
    allowed, reason = can_write_memory(context, memory_like)
    if not allowed:
        raise PolicyError(reason or "compiled block write denied")

    stmt = select(CompiledBlock).where(
        CompiledBlock.block_scope == payload.block_scope,
        CompiledBlock.owner_person_id.is_(payload.owner_person_id)
        if payload.owner_person_id is None
        else CompiledBlock.owner_person_id == payload.owner_person_id,
        CompiledBlock.family_id.is_(payload.family_id)
        if payload.family_id is None
        else CompiledBlock.family_id == payload.family_id,
        CompiledBlock.platform.is_(payload.platform)
        if platform is None
        else CompiledBlock.platform == platform,
        CompiledBlock.context_id.is_(payload.context_id)
        if payload.context_id is None
        else CompiledBlock.context_id == payload.context_id,
        CompiledBlock.project_ref.is_(payload.project_ref)
        if payload.project_ref is None
        else CompiledBlock.project_ref == payload.project_ref,
    )
    block = session.scalar(stmt)
    token_estimate = (
        payload.token_estimate
        if payload.token_estimate is not None
        else estimate_tokens(payload.content)
    )
    if block is None:
        block = CompiledBlock(
            block_scope=payload.block_scope,
            owner_person_id=payload.owner_person_id,
            family_id=payload.family_id,
            platform=platform,
            context_id=payload.context_id,
            project_ref=payload.project_ref,
            content=payload.content,
            source_version=payload.source_version,
            token_estimate=token_estimate,
        )
        session.add(block)
    else:
        block.content = payload.content
        block.platform = platform
        block.source_version = payload.source_version
        block.token_estimate = token_estimate
        block.invalidated_at = None
        block.updated_at = now_utc()
    session.flush()
    return block


def get_prompt_packet(
    session: Session,
    request: PromptPacketRequest,
    *,
    affect_params: AffectParams | None = None,
    hindsight_config: HindsightConfig | None = None,
    settings: Settings | None = None,
) -> tuple[list[CompiledBlock], list[Memory], list[SentimentBelief]]:
    block_stmt = select(CompiledBlock).where(CompiledBlock.invalidated_at.is_(None)).order_by(
        CompiledBlock.updated_at.desc()
    )
    blocks = [
        block
        for block in session.scalars(block_stmt).all()
        if can_read_block(request.context, block)
        and policy_allows_scope(
            session,
            request.context,
            block.block_scope,
            MemoryType.SEMANTIC_FACT,
            sensitivity=0,
            context_id=block.context_id,
        )
    ][: request.block_limit]

    used_tokens = sum(block.token_estimate for block in blocks)
    memories: list[Memory] = []
    if request.memory_limit and used_tokens < request.token_budget:
        memory_response = search_memories(
            session,
            SearchRequest(
                context=request.context,
                query=request.query,
                graph_entity_ids=request.graph_entity_ids,
                graph_query=request.graph_query,
                graph_entity_type=request.graph_entity_type,
                graph_depth=request.graph_depth,
                limit=request.memory_limit,
            ),
            affect_params=affect_params,
            hindsight_config=hindsight_config,
        )
        for memory in memory_response:
            next_estimate = estimate_tokens(memory.content)
            if used_tokens + next_estimate > request.token_budget:
                break
            used_tokens += next_estimate
            memories.append(memory)

    # Belief block — computed AFTER memories are finalized.
    # Belief confidence NEVER influences memory selection/order/truncation.
    # DISABLED-BY-DEFAULT: list_beliefs returns [] when flag is off.
    beliefs: list[SentimentBelief] = []
    if settings is not None:
        beliefs = list_beliefs(
            session, request.context,
            settings=settings,
            limit=getattr(request, "belief_limit", 5),
        )

    return blocks, memories, beliefs


def remember_memory(
    session: Session,
    context: ContextEnvelope,
    payload: MemoryCreate,
    *,
    hindsight_config: HindsightConfig | None = None,
    belief_extraction_enabled: bool = False,
) -> Memory:
    allowed, reason = can_write_memory(context, payload)
    if not allowed:
        raise PolicyError(reason or "memory write denied")
    for episode_id in payload.source_episode_ids:
        if session.get(Episode, episode_id) is None:
            raise KeyError(str(episode_id))

    memory = Memory(
        owner_person_id=payload.owner_person_id,
        family_id=payload.family_id,
        platform=payload.platform or context.platform,
        memory_type=payload.memory_type,
        visibility=payload.visibility,
        source=payload.source,
        domain=payload.domain,
        context_id=payload.context_id,
        project_ref=payload.project_ref,
        content=payload.content,
        confidence=payload.confidence,
        importance=payload.importance,
        sensitivity=payload.sensitivity,
        event_date=payload.event_date,
        valid_from=payload.valid_from,
        valid_until=payload.valid_until,
        expires_at=payload.expires_at,
        valence=payload.valence,
        arousal=payload.arousal,
        dominance=payload.dominance,
        salience_weight=payload.salience_weight,
        unresolved=payload.unresolved,
        last_reinforced_at=payload.last_reinforced_at,
        supersedes_id=payload.supersedes_id,
        derived_from_id=payload.derived_from_id,
        metadata_json=payload.metadata,
    )
    session.add(memory)
    session.flush()
    if payload.supersedes_id:
        superseded = session.get(Memory, payload.supersedes_id)
        if superseded:
            # Authz: the caller must be able to read the memory it supersedes —
            # otherwise a caller could deprecate + close belief evidence on a
            # memory it cannot even see (cross-scope tampering).
            if not can_read_memory(context, superseded):
                raise PolicyError("cannot supersede a memory you cannot read")
            superseded.superseded_by_id = memory.id
            superseded.status = MemoryStatus.DEPRECATED
            superseded.updated_at = now_utc()
            # Close belief evidence derived from the superseded memory — correctness invariant.
            close_belief_evidence_for_superseded_memory(
                session, superseded,
                closed_at=_evidence_valid_from(memory)[0],
            )
    for episode_id in payload.source_episode_ids:
        session.add(MemorySource(memory_id=memory.id, episode_id=episode_id))
    _audit(session, AuditAction.MEMORY_CREATED, context, memory_id=memory.id)
    # Phase 2b-iii: enqueue Hindsight sync (best-effort, non-blocking)
    if hindsight_config is not None:
        enqueue_hindsight_sync(session, memory, hindsight_config)
    # Phase 4 (A)-3 v1f-PLUMBING: enqueue belief extraction (best-effort, disabled-by-default)
    if belief_extraction_enabled:
        enqueue_belief_extraction(session, memory)
    return memory


def enqueue_belief_extraction(session: Session, memory) -> None:
    """Enqueue a best-effort job to extract beliefs from *memory*.

    Non-blocking: returns immediately if the job already exists (idempotency
    key collision). Never raises. Entire body is best-effort — any exception
    (DB/session error, dedupe pre-check failure) is swallowed so the caller
    (remember_memory) is never broken.
    """
    memory_id_str = str(memory.id)
    key = f"belief.extract:{memory_id_str}"

    add_job_on_conflict(
        session,
        job_type="belief.extract",
        idempotency_key=key,
        payload_json={"memory_id": memory_id_str},
        run_after=now_utc(),
    )


def backfill_belief_extraction(
    session: Session, *, limit: int | None = None
) -> int:
    """Enqueue belief.extract for eligible memories (idempotent).

    Selects ACTIVE, current memories whose visibility is in INDEXABLE_VISIBILITIES
    and owner_person_id is not None. Skips ones already enqueued (idempotency_key
    dedupe). Returns count enqueued.
    """
    from akasha.hindsight import INDEXABLE_VISIBILITIES, is_indexable_visibility

    now = now_utc()
    stmt = (
        select(Memory)
        .where(
            Memory.status == MemoryStatus.ACTIVE,
            Memory.visibility.in_(INDEXABLE_VISIBILITIES),
            Memory.owner_person_id.is_not(None),
        )
        .order_by(Memory.id)
    )
    if limit is not None:
        stmt = stmt.limit(limit)

    candidates = session.scalars(stmt).all()
    enqueued = 0

    for memory in candidates:
        # Defense-in-depth: re-check eligibility
        if not is_indexable_visibility(memory.visibility):
            continue
        if memory.owner_person_id is None:
            continue

        key = f"belief.extract:{str(memory.id)}"
        if add_job_on_conflict(
            session,
            job_type="belief.extract",
            idempotency_key=key,
            payload_json={"memory_id": str(memory.id)},
            run_after=now,
        ):
            enqueued += 1

    return enqueued


def create_memory_embedding(
    session: Session, payload: MemoryEmbeddingCreate
) -> MemoryEmbedding:
    _get_readable_memory(session, payload.context, payload.memory_id)
    stmt = (
        pg_insert(MemoryEmbedding)
        .values(
            memory_id=payload.memory_id,
            embedding_model_id=payload.embedding_model_id,
            embedding=payload.embedding,
        )
        .on_conflict_do_nothing(
            constraint="uq_memory_embeddings_memory_model",
        )
        .returning(MemoryEmbedding.id)
    )
    inserted_id = session.execute(stmt).scalar_one_or_none()
    if inserted_id is not None:
        embedding = session.get(MemoryEmbedding, inserted_id)
        if embedding is None:
            raise RuntimeError("inserted memory embedding not found")
        return embedding

    embedding = session.scalar(
        select(MemoryEmbedding).where(
            MemoryEmbedding.memory_id == payload.memory_id,
            MemoryEmbedding.embedding_model_id == payload.embedding_model_id,
        )
    )
    if embedding is None:
        raise RuntimeError("memory embedding insert conflicted but existing row not found")
    return embedding


def extract_memory_candidates(
    session: Session, payload: MemoryCandidateExtractRequest
) -> list[MemoryCandidate]:
    episode = session.get(Episode, payload.episode_id)
    if episode is None:
        raise KeyError(str(payload.episode_id))
    if not _episode_matches_context(episode, payload.context):
        raise PolicyError("episode candidate extraction denied")

    defaults = _candidate_defaults_from_context(payload.context)
    candidates = []
    for content in _extract_candidate_texts(episode.content, payload.limit):
        candidate = MemoryCandidate(
            episode_id=episode.id,
            owner_person_id=defaults.owner_person_id,
            family_id=defaults.family_id,
            platform=defaults.platform,
            memory_type=MemoryType.SEMANTIC_FACT,
            visibility=defaults.visibility,
            source=SourceKind.INFERRED,
            context_id=defaults.context_id,
            project_ref=defaults.project_ref,
            content=content,
            confidence=0.4,
            importance=0.5,
            sensitivity=1,
            reason="rule-based episode extraction",
            metadata_json={"extractor": "line_heuristic"},
        )
        memory_payload = _memory_create_from_candidate(candidate)
        allowed, _reason = can_write_memory(payload.context, memory_payload)
        if not allowed:
            continue
        if _candidate_content_exists(session, episode.id, content):
            continue
        session.add(candidate)
        candidates.append(candidate)
    session.flush()
    return candidates


def list_memory_candidates(
    session: Session, payload: MemoryCandidateListRequest
) -> list[MemoryCandidate]:
    stmt = select(MemoryCandidate).order_by(MemoryCandidate.created_at.desc())
    if payload.status:
        stmt = stmt.where(MemoryCandidate.status == payload.status)
    readable: list[MemoryCandidate] = []
    for candidate in session.scalars(stmt):
        if _can_read_candidate_full(session, payload.context, candidate):
            readable.append(candidate)
            if len(readable) >= payload.limit:
                break
    return readable


def approve_memory_candidate(
    session: Session, candidate_id: UUID, payload: MemoryCandidateDecisionRequest
) -> MemoryCandidate:
    candidate = _get_pending_candidate(session, candidate_id, payload.context)
    memory_payload = _memory_create_from_candidate(candidate)
    memory = remember_memory(session, payload.context, memory_payload)
    now = now_utc()
    candidate.status = "approved"
    candidate.reason = payload.reason or candidate.reason
    candidate.approved_memory_id = memory.id
    candidate.resolved_at = now
    candidate.updated_at = now
    session.flush()
    return candidate


def reject_memory_candidate(
    session: Session, candidate_id: UUID, payload: MemoryCandidateDecisionRequest
) -> MemoryCandidate:
    candidate = _get_pending_candidate(session, candidate_id, payload.context)
    now = now_utc()
    candidate.status = "rejected"
    candidate.reason = payload.reason or candidate.reason
    candidate.resolved_at = now
    candidate.updated_at = now
    session.flush()
    return candidate


# ── Sentiment-belief candidate CRUD ────────────────────────────────────────


def belief_eligibility_clause(context: ContextEnvelope):
    """SQL clause over SentimentBelief columns mirroring memory_eligibility_clause.

    Branch-for-branch copy of memory_eligibility_clause but operating on
    SentimentBelief.* scope columns instead of Memory.*.
    """
    clauses = []
    if context.surface_context in {SurfaceContext.DISCORD_DM, SurfaceContext.PRIVATE_CLI}:
        clauses.append(
            (SentimentBelief.visibility == Visibility.PRIVATE_TO_PERSON)
            & (SentimentBelief.owner_person_id == context.actor_person_id)
            & (SentimentBelief.owner_person_id.is_not(None))
        )

    if context.surface_context in {
        SurfaceContext.DISCORD_DM,
        SurfaceContext.FAMILY_CHANNEL,
        SurfaceContext.PRIVATE_CLI,
    }:
        clauses.append(
            (SentimentBelief.visibility == Visibility.VISIBLE_TO_FAMILY)
            & (SentimentBelief.family_id == context.family_id)
            & (SentimentBelief.family_id.is_not(None))
        )

    if context.context_id:
        clauses.append(
            (SentimentBelief.visibility == Visibility.VISIBLE_IN_CHANNEL)
            & (SentimentBelief.context_id == context.context_id)
            & (SentimentBelief.platform == context.platform)
            & (SentimentBelief.platform.is_not(None))
        )

    if context.surface_context in {SurfaceContext.REPO_CLI, SurfaceContext.PRIVATE_CLI}:
        if context.repo_path:
            clauses.append(
                (SentimentBelief.visibility == Visibility.PROJECT_SCOPED)
                & (SentimentBelief.project_ref == context.repo_path)
            )
        clauses.append(
            (SentimentBelief.visibility == Visibility.VISIBLE_TO_AGENT_ONLY)
            & (
                (SentimentBelief.owner_person_id.is_(None))
                | (SentimentBelief.owner_person_id == context.actor_person_id)
            )
        )
        clauses.append(SentimentBelief.visibility == Visibility.OPERATIONAL)

    if not clauses:
        return false()
    return or_(*clauses)


def can_read_belief(context: ContextEnvelope, belief: SentimentBelief) -> bool:
    """Reuse the proven memory gate by building a phantom Memory from belief scope.

    This ensures belief visibility semantics == memory visibility semantics by
    construction.
    """
    phantom = Memory(
        owner_person_id=belief.owner_person_id,
        family_id=belief.family_id,
        platform=belief.platform,
        memory_type="semantic_fact",
        visibility=belief.visibility,
        source="asserted",
        context_id=belief.context_id,
        project_ref=belief.project_ref,
        content="",
    )
    return can_read_memory(context, phantom)


def list_beliefs(
    session: Session,
    context: ContextEnvelope,
    *,
    settings: Settings,
    subject_person_id: UUID | None = None,
    object: str | None = None,
    aspect: str | None = None,
    limit: int = 20,
    as_of: datetime | None = None,
) -> list[SentimentBelief]:
    """Gated belief surfacing — returns [] when flag is off (DISABLED-BY-DEFAULT).

    Privacy-critical: eligibility SQL clause runs FIRST (never load ineligible rows),
    then per-row defense-in-depth re-check via can_read_belief.

    When as_of is set, projected fields are recomputed ephemerally from
    temporally-eligible evidence only. The stored SentimentBelief row is
    NEVER mutated — transient copies are returned.
    """
    if not getattr(settings, "beliefs_surfacing_enabled", False):
        return []

    stmt = select(SentimentBelief).where(belief_eligibility_clause(context))

    if subject_person_id is not None:
        stmt = stmt.where(SentimentBelief.subject_person_id == subject_person_id)
    if object is not None:
        stmt = stmt.where(SentimentBelief.object == object)
    if aspect is not None:
        stmt = stmt.where(SentimentBelief.aspect == aspect)

    stmt = stmt.order_by(SentimentBelief.updated_at.desc()).limit(limit)

    candidates = list(session.scalars(stmt).all())
    eligible = [c for c in candidates if can_read_belief(context, c)]

    if as_of is None:
        return eligible

    now = now_utc()
    result: list[SentimentBelief] = []
    for belief in eligible:
        evidence_rows = list(
            session.scalars(
                select(SentimentBeliefEvidence).where(
                    SentimentBeliefEvidence.belief_id == belief.id
                )
            ).all()
        )
        evidence = [
            (e.polarity, e.weight, e.created_at, e.valid_from, e.valid_to)
            for e in evidence_rows
        ]
        proj = project_belief_as_of(evidence, as_of, now=now)

        # Build a TRANSIENT copy — NEVER mutate the persistent ORM row.
        transient = SentimentBelief(
            id=belief.id,
            subject_person_id=belief.subject_person_id,
            object=belief.object,
            aspect=belief.aspect,
            visibility=belief.visibility,
            owner_person_id=belief.owner_person_id,
            family_id=belief.family_id,
            platform=belief.platform,
            context_id=belief.context_id,
            project_ref=belief.project_ref,
            object_type=belief.object_type,
            summary=belief.summary,
            reason=belief.reason,
            created_at=belief.created_at,
            updated_at=belief.updated_at,
            conf_pos=proj.conf_pos,
            conf_neg=proj.conf_neg,
            conf_neu=proj.conf_neu,
            weight=proj.weight,
            entropy=proj.entropy,
            state=proj.state,
        )
        result.append(transient)

    return result


def _can_read_belief_candidate(
    context: ContextEnvelope, candidate: SentimentBeliefCandidate,
) -> bool:
    """Same phantom-Memory trick over the CANDIDATE's scope columns."""
    phantom = Memory(
        owner_person_id=candidate.owner_person_id,
        family_id=candidate.family_id,
        platform=candidate.platform,
        memory_type="semantic_fact",
        visibility=candidate.visibility,
        source="asserted",
        context_id=candidate.context_id,
        project_ref=candidate.project_ref,
        content="",
    )
    return can_read_memory(context, phantom)


def _get_pending_belief_candidate(
    session: Session, candidate_id: UUID, context: ContextEnvelope,
) -> SentimentBeliefCandidate:
    candidate = session.get(SentimentBeliefCandidate, candidate_id)
    if candidate is None:
        raise KeyError(str(candidate_id))
    if candidate.status != "pending":
        raise ConflictError("belief candidate is already resolved")
    if not _can_read_belief_candidate(context, candidate):
        raise PolicyError("belief candidate access denied")
    return candidate


def create_belief_candidate(
    session: Session, payload: BeliefCandidateCreateRequest,
) -> SentimentBeliefCandidate:
    context = payload.context

    # ── Validate object_type ──
    try:
        obj_type = ObjectType(payload.object_type)
    except ValueError:
        raise PolicyError("object_type not allowed for a belief") from None
    if obj_type == ObjectType.UNCERTAIN:
        raise PolicyError("object_type not allowed for a belief")

    # GATE: the cited memory must be readable and current.
    memory = _get_readable_memory(session, context, payload.source_memory_id)

    # ── Interpersonal source-privacy check ──
    if _is_interpersonal(payload.object_type) and memory.visibility != Visibility.PRIVATE_TO_PERSON:
        raise PolicyError("interpersonal beliefs require a private source")

    # ── Normalize blank aspect → None ──
    aspect = payload.aspect
    if aspect is not None and not aspect.strip():
        aspect = None

    # ── Normalized key lookup (pending/approved conflict → return existing) ──
    norm_obj = normalize(payload.object)
    norm_asp = normalize(aspect) if aspect else None
    existing = session.execute(
        select(SentimentBeliefCandidate.id).where(
            *_norm_candidate_filter(
                payload.subject_person_id, memory.id, norm_obj, norm_asp, payload.polarity,
            ),
            SentimentBeliefCandidate.status.in_(["pending", "approved"]),
        ).limit(1)
    ).scalars().first()
    if existing is not None:
        # Return the existing row (idempotent-create; caller sees id + status).
        return session.get(SentimentBeliefCandidate, existing)

    # DERIVE the candidate scope FROM the cited memory — never from context.
    candidate = SentimentBeliefCandidate(
        subject_person_id=payload.subject_person_id,
        object=payload.object,
        aspect=aspect,
        source_memory_id=memory.id,
        polarity=payload.polarity,
        weight=payload.weight,
        visibility=memory.visibility,
        owner_person_id=memory.owner_person_id,
        family_id=memory.family_id,
        platform=memory.platform,
        context_id=memory.context_id,
        project_ref=memory.project_ref,
        object_type=payload.object_type,
        summary=payload.summary,
        reason=payload.reason,
        status="pending",
    )
    sp = session.begin_nested()
    try:
        session.add(candidate)
        session.flush()
        sp.commit()
    except IntegrityError:
        sp.rollback()  # roll back only the savepoint; outer tx stays healthy
        # Re-query and return the existing pending/approved row.
        existing2 = session.execute(
            select(SentimentBeliefCandidate.id).where(
                *_norm_candidate_filter(
                    payload.subject_person_id, memory.id, norm_obj, norm_asp, payload.polarity,
                ),
                SentimentBeliefCandidate.status.in_(["pending", "approved"]),
            ).limit(1)
        ).scalars().first()
        if existing2 is not None:
            return session.get(SentimentBeliefCandidate, existing2)
        # Should not happen (index guarantees uniqueness), but raise if it does.
        raise
    _audit(
        session, AuditAction.BELIEF_CANDIDATE_CREATED, context,
        reason="belief candidate created",
    )
    return candidate


def assert_belief(
    session: Session, payload: BeliefCandidateCreateRequest, *,
    settings: Settings,
) -> SentimentBeliefCandidate:
    """Orchestrator: create candidate then auto-approve per policy knob.

    Policy controls ONLY the approval decision — scope derivation, source
    re-validation, and surfacing gates are unchanged. Auto-approval goes
    through the existing approve_belief_candidate pipe (no direct writes).
    """
    candidate = create_belief_candidate(session, payload)
    policy = getattr(settings, "belief_approval_policy", "auto")
    is_private = candidate.visibility == Visibility.PRIVATE_TO_PERSON
    is_interpersonal = _is_interpersonal(candidate.object_type)
    should_auto = _should_auto_approve(
        policy, is_private=is_private, is_interpersonal=is_interpersonal,
    )
    if should_auto:
        approve_belief_candidate(
            session, candidate.id,
            BeliefCandidateDecisionRequest(context=payload.context, reason="auto-approved"),
            auto=True,
        )
    return candidate


def list_belief_candidates(
    session: Session, payload: BeliefCandidateListRequest,
) -> list[SentimentBeliefCandidate]:
    stmt = (
        select(SentimentBeliefCandidate)
        .order_by(SentimentBeliefCandidate.created_at.desc())
    )
    if payload.status:
        stmt = stmt.where(SentimentBeliefCandidate.status == payload.status)
    readable: list[SentimentBeliefCandidate] = []
    for candidate in session.scalars(stmt):
        if _can_read_belief_candidate(payload.context, candidate):
            readable.append(candidate)
            if len(readable) >= payload.limit:
                break
    return readable


def approve_belief_candidate(
    session: Session, candidate_id: UUID, payload: BeliefCandidateDecisionRequest,
    auto: bool = False,
) -> SentimentBelief:
    context = payload.context

    # Fast-path: if candidate is already approved, return the existing belief —
    # but ONLY to a caller eligible to read the candidate. Without this gate, a
    # caller with a known candidate_id could retrieve a private belief by
    # re-"approving" a resolved candidate, bypassing the eligibility check.
    existing = session.get(SentimentBeliefCandidate, candidate_id)
    if existing is not None and existing.approved_belief_id is not None:
        if not _can_read_belief_candidate(context, existing):
            raise PolicyError("belief candidate access denied")
        belief = session.get(SentimentBelief, existing.approved_belief_id)
        if belief is not None:
            return belief

    candidate = _get_pending_belief_candidate(session, candidate_id, context)
    now = now_utc()

    # RE-VALIDATE source memory with row lock (TOCTOU race protection).
    #   - forget_memory sets status→DELETED; without the lock, approve could race
    #     ahead and insert stale evidence from a deleted memory.
    #   - Scope-change (downgrade) would make the memory's current scope tuple
    #     differ from the frozen candidate scope; reject before inserting evidence.
    memory = session.scalars(
        select(Memory).where(Memory.id == candidate.source_memory_id).with_for_update()
    ).first()
    candidate_scope_tuple = (
        candidate.visibility, candidate.owner_person_id, candidate.family_id,
        candidate.platform, candidate.context_id, candidate.project_ref,
    )
    if not (
        memory is not None
        and memory.status == MemoryStatus.ACTIVE
        and is_memory_current(memory, now)
        and (memory.visibility, memory.owner_person_id, memory.family_id,
             memory.platform, memory.context_id, memory.project_ref) == candidate_scope_tuple
    ):
        raise PolicyError("source memory no longer eligible for belief evidence")

    # Scope tuple for find-or-create: (subject_person_id, object, aspect, visibility,
    # owner_person_id, family_id, platform, context_id, project_ref)
    scope_kwargs = {
        "subject_person_id": candidate.subject_person_id,
        "object": candidate.object,
        "aspect": candidate.aspect,
        "visibility": candidate.visibility,
        "owner_person_id": candidate.owner_person_id,
        "family_id": candidate.family_id,
        "platform": candidate.platform,
        "context_id": candidate.context_id,
        "project_ref": candidate.project_ref,
    }

    # Find-or-create the SentimentBelief at exact scope.
    belief = session.execute(
        select(SentimentBelief).where(
            SentimentBelief.subject_person_id == scope_kwargs["subject_person_id"],
            SentimentBelief.object == scope_kwargs["object"],
            (SentimentBelief.aspect.is_(None) if scope_kwargs["aspect"] is None
             else (SentimentBelief.aspect == scope_kwargs["aspect"])),
            SentimentBelief.visibility == scope_kwargs["visibility"],
            (SentimentBelief.owner_person_id.is_(None) if scope_kwargs["owner_person_id"] is None
             else (SentimentBelief.owner_person_id == scope_kwargs["owner_person_id"])),
            (SentimentBelief.family_id.is_(None) if scope_kwargs["family_id"] is None
             else (SentimentBelief.family_id == scope_kwargs["family_id"])),
            (SentimentBelief.platform.is_(None) if scope_kwargs["platform"] is None
             else (SentimentBelief.platform == scope_kwargs["platform"])),
            (SentimentBelief.context_id.is_(None) if scope_kwargs["context_id"] is None
             else (SentimentBelief.context_id == scope_kwargs["context_id"])),
            (SentimentBelief.project_ref.is_(None) if scope_kwargs["project_ref"] is None
             else (SentimentBelief.project_ref == scope_kwargs["project_ref"])),
        )
    ).scalar_one_or_none()

    if belief is None:
        belief = SentimentBelief(
            summary=candidate.summary,
            reason=candidate.reason,
            object_type=candidate.object_type,
            **scope_kwargs,
        )
        session.add(belief)
        session.flush()

    # SAFETY RE-CHECK: belief's scope tuple must match candidate's.
    belief_scope = (
        belief.subject_person_id, belief.object, belief.aspect,
        belief.visibility, belief.owner_person_id, belief.family_id,
        belief.platform, belief.context_id, belief.project_ref,
    )
    candidate_scope = (
        candidate.subject_person_id, candidate.object, candidate.aspect,
        candidate.visibility, candidate.owner_person_id, candidate.family_id,
        candidate.platform, candidate.context_id, candidate.project_ref,
    )
    if belief_scope != candidate_scope:
        raise RuntimeError("belief/candidate scope mismatch")

    # Append evidence — race-safe idempotent via SAVEPOINT + UNIQUE constraint.
    # Fast-path pre-check avoids savepoint overhead in the common case.
    existing_stmt = select(SentimentBeliefEvidence).where(
        SentimentBeliefEvidence.belief_id == belief.id,
        SentimentBeliefEvidence.source_memory_id == candidate.source_memory_id,
        SentimentBeliefEvidence.polarity == candidate.polarity,
    )
    if session.scalar(existing_stmt) is None:
        try:
            with session.begin_nested():
                vf, vtb = _evidence_valid_from(memory)
                session.add(SentimentBeliefEvidence(
                    belief_id=belief.id,
                    source_memory_id=candidate.source_memory_id,
                    polarity=candidate.polarity,
                    weight=candidate.weight,
                    valid_from=vf,
                    valid_time_basis=vtb.value,
                ))
                session.flush()
        except IntegrityError:
            pass  # evidence row already exists (duplicate (belief,memory,polarity)) — idempotent

    # Recompute belief from OPEN evidence only.
    all_evidence = list(
        session.scalars(
            select(SentimentBeliefEvidence).where(
                SentimentBeliefEvidence.belief_id == belief.id
            )
        ).all()
    )
    recompute_belief(
        belief,
        _open_evidence_tuples(all_evidence, now),
        now=now,
    )
    belief.updated_at = now
    session.flush()

    # Mark candidate approved.
    candidate.status = "approved"
    candidate.approved_belief_id = belief.id
    candidate.resolved_at = now
    candidate.updated_at = now
    session.flush()
    audit_action = (
        AuditAction.BELIEF_CANDIDATE_AUTO_APPROVED
        if auto
        else AuditAction.BELIEF_CANDIDATE_APPROVED
    )
    audit_reason = "belief candidate auto-approved" if auto else "belief candidate approved"
    _audit(
        session,
        audit_action,
        context,
        reason=audit_reason,
    )
    return belief


def reject_belief_candidate(
    session: Session, candidate_id: UUID, payload: BeliefCandidateDecisionRequest,
) -> SentimentBeliefCandidate:
    candidate = _get_pending_belief_candidate(session, candidate_id, payload.context)
    now = now_utc()
    candidate.status = "rejected"
    candidate.reason = payload.reason or candidate.reason
    candidate.resolved_at = now
    candidate.updated_at = now
    session.flush()
    _audit(
        session,
        AuditAction.BELIEF_CANDIDATE_REJECTED,
        payload.context,
        reason="belief candidate rejected",
    )
    return candidate


def _approve_belief_candidate_system(
    session: Session, candidate: SentimentBeliefCandidate,
) -> SentimentBelief:
    """INTERNAL system approval — skips the human review check (_can_read_belief_candidate).

    THIS MUST NOT be exposed as an MCP tool or API route. It keeps ALL other
    load-bearing gates: source re-validation (row-locked), scope-match, no
    broadening. It bypasses ONLY the human review check because there is no
    human approver in the system path.
    """
    if candidate.status != "pending":
        raise ConflictError("belief candidate is already resolved")

    now = now_utc()

    # RE-VALIDATE source memory with row lock (TOCTOU race protection).
    memory = session.scalars(
        select(Memory).where(Memory.id == candidate.source_memory_id).with_for_update()
    ).first()
    # Memory scope (6-element — memory has no subject/object/aspect).
    cand_mem_scope = (
        candidate.visibility, candidate.owner_person_id, candidate.family_id,
        candidate.platform, candidate.context_id, candidate.project_ref,
    )
    if not (
        memory is not None
        and memory.status == MemoryStatus.ACTIVE
        and is_memory_current(memory, now)
        and (memory.visibility, memory.owner_person_id, memory.family_id,
             memory.platform, memory.context_id, memory.project_ref) == cand_mem_scope
    ):
        raise PolicyError("source memory no longer eligible for belief evidence")

    # Scope tuple for find-or-create.
    scope_kwargs = {
        "subject_person_id": candidate.subject_person_id,
        "object": candidate.object,
        "aspect": candidate.aspect,
        "visibility": candidate.visibility,
        "owner_person_id": candidate.owner_person_id,
        "family_id": candidate.family_id,
        "platform": candidate.platform,
        "context_id": candidate.context_id,
        "project_ref": candidate.project_ref,
    }

    # Find-or-create the SentimentBelief at exact scope.
    belief = session.execute(
        select(SentimentBelief).where(
            SentimentBelief.subject_person_id == scope_kwargs["subject_person_id"],
            SentimentBelief.object == scope_kwargs["object"],
            (SentimentBelief.aspect.is_(None) if scope_kwargs["aspect"] is None
             else (SentimentBelief.aspect == scope_kwargs["aspect"])),
            SentimentBelief.visibility == scope_kwargs["visibility"],
            (SentimentBelief.owner_person_id.is_(None) if scope_kwargs["owner_person_id"] is None
             else (SentimentBelief.owner_person_id == scope_kwargs["owner_person_id"])),
            (SentimentBelief.family_id.is_(None) if scope_kwargs["family_id"] is None
             else (SentimentBelief.family_id == scope_kwargs["family_id"])),
            (SentimentBelief.platform.is_(None) if scope_kwargs["platform"] is None
             else (SentimentBelief.platform == scope_kwargs["platform"])),
            (SentimentBelief.context_id.is_(None) if scope_kwargs["context_id"] is None
             else (SentimentBelief.context_id == scope_kwargs["context_id"])),
            (SentimentBelief.project_ref.is_(None) if scope_kwargs["project_ref"] is None
             else (SentimentBelief.project_ref == scope_kwargs["project_ref"])),
        )
    ).scalar_one_or_none()

    if belief is None:
        belief = SentimentBelief(
            summary=candidate.reason or "",
            object_type=candidate.object_type,
            **scope_kwargs,
        )
        session.add(belief)
        session.flush()

    # SAFETY RE-CHECK: belief's full scope tuple must match candidate's.
    cand_full_scope = (
        candidate.subject_person_id, candidate.object, candidate.aspect,
        candidate.visibility, candidate.owner_person_id, candidate.family_id,
        candidate.platform, candidate.context_id, candidate.project_ref,
    )
    belief_scope = (
        belief.subject_person_id, belief.object, belief.aspect,
        belief.visibility, belief.owner_person_id, belief.family_id,
        belief.platform, belief.context_id, belief.project_ref,
    )
    if belief_scope != cand_full_scope:
        raise RuntimeError("belief/candidate scope mismatch")

    # Append evidence — race-safe idempotent via SAVEPOINT + UNIQUE constraint.
    existing_stmt = select(SentimentBeliefEvidence).where(
        SentimentBeliefEvidence.belief_id == belief.id,
        SentimentBeliefEvidence.source_memory_id == candidate.source_memory_id,
        SentimentBeliefEvidence.polarity == candidate.polarity,
    )
    if session.scalar(existing_stmt) is None:
        try:
            with session.begin_nested():
                vf, vtb = _evidence_valid_from(memory)
                session.add(SentimentBeliefEvidence(
                    belief_id=belief.id,
                    source_memory_id=candidate.source_memory_id,
                    polarity=candidate.polarity,
                    weight=candidate.weight,
                    valid_from=vf,
                    valid_time_basis=vtb.value,
                ))
                session.flush()
        except IntegrityError:
            pass  # evidence row already exists — idempotent

    # Recompute belief from OPEN evidence only.
    all_evidence = list(
        session.scalars(
            select(SentimentBeliefEvidence).where(
                SentimentBeliefEvidence.belief_id == belief.id
            )
        ).all()
    )
    recompute_belief(
        belief,
        _open_evidence_tuples(all_evidence, now),
        now=now,
    )
    belief.updated_at = now
    session.flush()

    # Mark candidate approved.
    candidate.status = "approved"
    candidate.approved_belief_id = belief.id
    candidate.resolved_at = now
    candidate.updated_at = now
    session.flush()

    _audit_worker(
        session,
        AuditAction.BELIEF_CANDIDATE_AUTO_APPROVED,
        reason="belief candidate auto-approved (system)",
    )
    return belief


def extract_beliefs_from_memory(
    session: Session, memory, *,
    settings,
    extractor: SentimentExtractor | None = None,
    memory_extractor: MemorySentimentExtractor | None = None,
) -> list[SentimentBeliefCandidate]:
    """Extract sentiment beliefs from a memory and auto-approve per policy.

    This is a SYSTEM job (no human actor). The extractor is INJECTABLE —
    this slice does NOT implement the live LLM; tests use a deterministic mock.

    Privacy-critical gates:
      - Eligibility: only ACTIVE, current, indexable-visibility memories with
        an owner produce candidates.
      - object_type: THING proceeds as before; interpersonal (PERSON/PERSON_PROXY)
        requires PRIVATE_TO_PERSON source; UNCERTAIN is always skipped.
      - subject + scope come ONLY from the memory (never from the LLM).
      - Dedupe is transactional (idempotent re-extraction).
      - Auto-approve uses the shared _should_auto_approve (interpersonal → manual).
    """
    now = now_utc()

    # ── Row-LOCK + reload for serialized concurrent extraction ──
    memory = session.scalars(
        select(Memory).where(Memory.id == memory.id).with_for_update()
    ).first()
    if memory is None:
        return []

    # ── Eligibility gates (re-run on the locked row) ──
    if memory.status != MemoryStatus.ACTIVE:
        return []
    if not is_memory_current(memory, now):
        return []
    if memory.visibility not in INDEXABLE_VISIBILITIES:
        return []
    if memory.owner_person_id is None:
        return []

    # ── Validate: exactly one extractor must be provided ──
    if (extractor is not None) == (memory_extractor is not None):
        raise ValueError("provide exactly one of extractor / memory_extractor")

    created: list[SentimentBeliefCandidate] = []
    if memory_extractor is not None:
        extractions = memory_extractor(session, memory)
    else:
        extractions = extractor(memory.content)

    for e in extractions:
        # ── Validate extractor fields before use ──
        # object_type must be a valid ObjectType value.
        try:
            obj_type = ObjectType(e.object_type)
        except ValueError:
            continue
        # polarity must be a valid Polarity value.
        try:
            _ = Polarity(e.polarity)
        except ValueError:
            continue

        # UNCERTAIN is always skipped — never stored.
        if obj_type == ObjectType.UNCERTAIN:
            continue

        # Interpersonal (PERSON/PERSON_PROXY) requires a PRIVATE source.
        if _is_interpersonal(e.object_type):
            if memory.visibility != Visibility.PRIVATE_TO_PERSON:
                continue  # skip — private-source-only

        # THING proceeds for any eligible scope (unchanged).

        norm_obj = normalize(e.object)
        if not norm_obj:
            continue
        # Normalize blank aspect → None
        asp = e.aspect
        if asp is not None and not asp.strip():
            asp = None
        norm_asp = normalize(asp) if asp else None

        # ── Dedupe (spec §2.2 precedence): pending/approved conflict FIRST ──
        existing_cand = session.execute(
            select(SentimentBeliefCandidate.id).where(
                *_norm_candidate_filter(
                    memory.owner_person_id, memory.id, norm_obj, norm_asp, e.polarity,
                ),
                SentimentBeliefCandidate.status.in_(["pending", "approved"]),
            ).limit(1)
        ).scalars().first()
        if existing_cand is not None:
            continue

        # ── Rejected-suppression (automated paths only): skip, no re-nag ──
        existing_rejected = session.execute(
            select(SentimentBeliefCandidate.id).where(
                *_norm_candidate_filter(
                    memory.owner_person_id, memory.id, norm_obj, norm_asp, e.polarity,
                ),
                SentimentBeliefCandidate.status == "rejected",
            ).limit(1)
        ).scalars().first()
        if existing_rejected is not None:
            continue

        # Check for existing evidence via belief (normalized comparison).
        existing_evidence = session.execute(
            select(SentimentBeliefEvidence.id).join(SentimentBelief).where(
                *_norm_belief_filter(
                    memory.owner_person_id, memory.id, norm_obj, norm_asp, e.polarity,
                ),
            ).limit(1)
        ).scalars().first()
        if existing_evidence is not None:
            continue

        # ── Create candidate (scope from memory, NEVER from LLM) ──
        candidate = SentimentBeliefCandidate(
            subject_person_id=memory.owner_person_id,
            object=e.object,
            aspect=asp,
            source_memory_id=memory.id,
            polarity=e.polarity,
            weight=1.0,
            visibility=memory.visibility,
            owner_person_id=memory.owner_person_id,
            family_id=memory.family_id,
            platform=memory.platform,
            context_id=memory.context_id,
            project_ref=memory.project_ref,
            object_type=e.object_type,
            status="pending",
        )
        sp = session.begin_nested()
        try:
            session.add(candidate)
            session.flush()
            sp.commit()
        except IntegrityError:
            sp.rollback()  # savepoint only; outer tx + prior candidates survive
            # Absorb conflict — count as skipped, candidate already exists
            continue

        # ── Auto-approve per policy (shared helper) ──
        policy = getattr(settings, "belief_approval_policy", "auto")
        is_private = candidate.visibility == Visibility.PRIVATE_TO_PERSON
        is_interpersonal = _is_interpersonal(candidate.object_type)
        should_auto = _should_auto_approve(
            policy, is_private=is_private, is_interpersonal=is_interpersonal,
        )
        if should_auto:
            _approve_belief_candidate_system(session, candidate)
        # else leave pending (interpersonal always manual).

        created.append(candidate)

    return created


def _episode_matches_context(episode: Episode, context: ContextEnvelope) -> bool:
    if episode.actor_person_id and context.actor_person_id == episode.actor_person_id:
        return True
    return (
        episode.platform == context.platform
        and episode.context_id is not None
        and episode.context_id == context.context_id
    )


def _candidate_defaults_from_context(context: ContextEnvelope) -> _CandidateDefaults:
    if context.surface_context in {SurfaceContext.DISCORD_DM, SurfaceContext.PRIVATE_CLI}:
        return _CandidateDefaults(
            owner_person_id=context.actor_person_id,
            family_id=context.family_id,
            platform=_enum_value(context.platform),
            visibility=Visibility.PRIVATE_TO_PERSON,
            context_id=context.context_id,
            project_ref=context.repo_path,
        )
    if context.surface_context == SurfaceContext.REPO_CLI and context.repo_path:
        return _CandidateDefaults(
            owner_person_id=context.actor_person_id,
            family_id=context.family_id,
            platform=_enum_value(context.platform),
            visibility=Visibility.PROJECT_SCOPED,
            context_id=context.context_id,
            project_ref=context.repo_path,
        )
    if context.family_id:
        return _CandidateDefaults(
            owner_person_id=context.actor_person_id,
            family_id=context.family_id,
            platform=_enum_value(context.platform),
            visibility=Visibility.VISIBLE_TO_FAMILY,
            context_id=context.context_id,
            project_ref=context.repo_path,
        )
    return _CandidateDefaults(
        owner_person_id=context.actor_person_id,
        family_id=context.family_id,
        platform=_enum_value(context.platform),
        visibility=Visibility.VISIBLE_IN_CHANNEL,
        context_id=context.context_id,
        project_ref=context.repo_path,
    )


def _extract_candidate_texts(content: str, limit: int) -> list[str]:
    candidates = []
    seen = set()
    for raw_line in content.splitlines():
        line = raw_line.strip(" -\t")
        if not line:
            continue
        lowered = line.casefold()
        has_explicit_prefix = False
        for prefix in ("remember:", "memory:", "note:"):
            if lowered.startswith(prefix):
                line = line[len(prefix) :].strip()
                has_explicit_prefix = True
                break
        if not has_explicit_prefix and not any(
            marker in lowered
            for marker in (" remember ", " prefers ", " likes ", " needs ", " wants ")
        ):
            continue
        if len(line) < 8 or line.casefold() in seen:
            continue
        seen.add(line.casefold())
        candidates.append(line[:8000])
        if len(candidates) >= limit:
            break
    return candidates


def _candidate_content_exists(session: Session, episode_id: UUID, content: str) -> bool:
    return (
        session.scalar(
            select(MemoryCandidate.id).where(
                MemoryCandidate.episode_id == episode_id,
                func.lower(MemoryCandidate.content) == content.casefold(),
            )
        )
        is not None
    )


def _memory_create_from_candidate(candidate: MemoryCandidate) -> MemoryCreate:
    source_episode_ids = [candidate.episode_id] if candidate.episode_id else []
    return MemoryCreate(
        owner_person_id=candidate.owner_person_id,
        family_id=candidate.family_id,
        platform=candidate.platform,
        memory_type=candidate.memory_type,
        content=candidate.content,
        visibility=candidate.visibility,
        source=candidate.source,
        domain=candidate.domain,
        context_id=candidate.context_id,
        project_ref=candidate.project_ref,
        confidence=candidate.confidence,
        importance=candidate.importance,
        sensitivity=candidate.sensitivity,
        source_episode_ids=source_episode_ids,
        metadata={
            **candidate.metadata_json,
            "memory_candidate_id": str(candidate.id),
        },
    )


def _reflect_candidate_readable(
    session: Session, context: ContextEnvelope, candidate: MemoryCandidate
) -> bool:
    """§3.5 reflect-candidate READ gate — FAIL-CLOSED.

    A reflect candidate (metadata_json.reflect == true) is readable ONLY IF the
    caller can read EVERY member memory via the full memory gate. Any error or
    malformed lineage → deny.
    """
    md = candidate.metadata_json
    if not isinstance(md, dict):
        return False  # §3.5 fail-closed: cannot verify lineage on non-dict metadata
    if not md.get("reflect"):
        return True  # not a reflect candidate → unaffected

    members = md.get("member_memory_ids")
    if not isinstance(members, list) or not members:
        return False  # FAIL-CLOSED

    for mid_str in members:
        try:
            mid = UUID(mid_str)
        except (ValueError, TypeError):
            return False
        try:
            _get_readable_memory(session, context, mid)
        except (KeyError, PolicyError):
            return False

    return True


def _can_read_candidate_full(
    session: Session, context: ContextEnvelope, candidate: MemoryCandidate
) -> bool:
    """Combined scope check + reflect read gate."""
    return _can_read_candidate(context, candidate) and _reflect_candidate_readable(
        session, context, candidate
    )


def _can_read_candidate(context: ContextEnvelope, candidate: MemoryCandidate) -> bool:
    memory = Memory(
        owner_person_id=candidate.owner_person_id,
        family_id=candidate.family_id,
        platform=candidate.platform,
        memory_type=candidate.memory_type,
        visibility=candidate.visibility,
        source=candidate.source,
        context_id=candidate.context_id,
        project_ref=candidate.project_ref,
        content=candidate.content,
    )
    return can_read_memory(context, memory)


def _get_pending_candidate(
    session: Session, candidate_id: UUID, context: ContextEnvelope
) -> MemoryCandidate:
    candidate = session.get(MemoryCandidate, candidate_id)
    if candidate is None:
        raise KeyError(str(candidate_id))
    if candidate.status != "pending":
        raise ConflictError("candidate is already resolved")
    if not _can_read_candidate_full(session, context, candidate):
        raise PolicyError("memory candidate access denied")
    return candidate


def list_memory_embeddings(
    session: Session, context: ContextEnvelope, memory_id: UUID
) -> list[MemoryEmbedding]:
    _get_readable_memory(session, context, memory_id)
    stmt = (
        select(MemoryEmbedding)
        .where(MemoryEmbedding.memory_id == memory_id)
        .order_by(MemoryEmbedding.created_at.desc())
    )
    return list(session.scalars(stmt).all())


def create_memory_conflict(session: Session, payload: MemoryConflictCreate) -> MemoryConflict:
    if payload.memory_id == payload.conflicts_with_memory_id:
        raise ConflictError("memory cannot conflict with itself")
    _get_readable_memory(session, payload.context, payload.memory_id)
    _get_readable_memory(session, payload.context, payload.conflicts_with_memory_id)

    existing_stmt = select(MemoryConflict).where(
        MemoryConflict.status == "open",
        or_(
            (MemoryConflict.memory_id == payload.memory_id)
            & (MemoryConflict.conflicts_with_memory_id == payload.conflicts_with_memory_id),
            (MemoryConflict.memory_id == payload.conflicts_with_memory_id)
            & (MemoryConflict.conflicts_with_memory_id == payload.memory_id),
        ),
    )
    if session.scalar(existing_stmt) is not None:
        raise ConflictError("open conflict already exists for memory pair")

    stmt = (
        pg_insert(MemoryConflict)
        .values(
            memory_id=payload.memory_id,
            conflicts_with_memory_id=payload.conflicts_with_memory_id,
            status="open",
            reason=payload.reason,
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
    inserted_id = session.execute(stmt).scalar_one_or_none()
    if inserted_id is None:
        raise ConflictError("open conflict already exists for memory pair")

    conflict = session.get(MemoryConflict, inserted_id)
    if conflict is None:
        raise RuntimeError("inserted memory conflict not found")
    return conflict


def list_memory_conflicts(
    session: Session, context: ContextEnvelope, status: str | None = None
) -> list[MemoryConflict]:
    stmt = select(MemoryConflict).order_by(MemoryConflict.created_at.desc())
    if status:
        stmt = stmt.where(MemoryConflict.status == status)
    conflicts = list(session.scalars(stmt).all())
    return [
        conflict
        for conflict in conflicts
        if _can_access_memory_id(session, context, conflict.memory_id)
        and _can_access_memory_id(session, context, conflict.conflicts_with_memory_id)
    ]


def resolve_memory_conflict(
    session: Session, conflict_id: UUID, payload: MemoryConflictResolve
) -> MemoryConflict:
    conflict = session.get(MemoryConflict, conflict_id)
    if conflict is None:
        raise KeyError(str(conflict_id))
    if not _can_access_memory_id(session, payload.context, conflict.memory_id) or not (
        _can_access_memory_id(session, payload.context, conflict.conflicts_with_memory_id)
    ):
        raise PolicyError("memory conflict access denied")
    _apply_conflict_resolution_action(session, conflict, payload)
    conflict.status = payload.status
    if payload.reason:
        conflict.reason = payload.reason
    conflict.resolved_at = now_utc()
    session.flush()
    return conflict


def _apply_conflict_resolution_action(
    session: Session, conflict: MemoryConflict, payload: MemoryConflictResolve
) -> None:
    if payload.resolution_action == "none":
        return

    conflict_memory_ids = {conflict.memory_id, conflict.conflicts_with_memory_id}
    if payload.target_memory_id not in conflict_memory_ids:
        raise PolicyError("target memory is not part of conflict")
    target = session.get(Memory, payload.target_memory_id)
    if target is None:
        raise KeyError(str(payload.target_memory_id))

    now = now_utc()
    previous_status = target.status
    if payload.resolution_action == "mark_contested":
        target.status = MemoryStatus.CONTESTED
    elif payload.resolution_action == "deprecate":
        target.status = MemoryStatus.DEPRECATED
        close_belief_evidence_for_superseded_memory(session, target, closed_at=now)
    elif payload.resolution_action == "invalidate":
        target.status = MemoryStatus.INVALIDATED
        invalidate_belief_evidence_for_memory(session, target)
    elif payload.resolution_action == "supersede":
        if payload.replacement_memory_id not in conflict_memory_ids:
            raise PolicyError("replacement memory is not part of conflict")
        if payload.replacement_memory_id == payload.target_memory_id:
            raise ConflictError("replacement memory must differ from target memory")
        replacement = session.get(Memory, payload.replacement_memory_id)
        if replacement is None:
            raise KeyError(str(payload.replacement_memory_id))
        target.status = MemoryStatus.DEPRECATED
        target.superseded_by_id = replacement.id
        replacement.supersedes_id = target.id
        replacement.updated_at = now
        close_belief_evidence_for_superseded_memory(
            session, target, closed_at=_evidence_valid_from(replacement)[0],
        )
    target.updated_at = now
    _invalidate_related_blocks(session, target, invalidated_at=now)
    _audit(
        session,
        AuditAction.MEMORY_RECONCILED,
        payload.context,
        memory_id=target.id,
        reason=payload.reason,
        metadata={
            "conflict_id": str(conflict.id),
            "resolution_action": payload.resolution_action,
            "previous_status": _enum_value(previous_status),
            "new_status": _enum_value(target.status),
            "replacement_memory_id": (
                str(payload.replacement_memory_id) if payload.replacement_memory_id else None
            ),
        },
    )


def enqueue_memory_job(session: Session, payload: MemoryJobCreate) -> MemoryJob:
    if payload.idempotency_key:
        existing = session.scalar(
            select(MemoryJob).where(MemoryJob.idempotency_key == payload.idempotency_key)
        )
        if existing is not None:
            return existing
    job = MemoryJob(
        job_type=payload.job_type,
        idempotency_key=payload.idempotency_key,
        payload_json=payload.payload,
        run_after=payload.run_after or now_utc(),
    )
    session.add(job)
    try:
        session.flush()
    except IntegrityError:
        session.rollback()
        if payload.idempotency_key:
            existing = session.scalar(
                select(MemoryJob).where(MemoryJob.idempotency_key == payload.idempotency_key)
            )
            if existing is not None:
                return existing
        raise
    return job


def claim_memory_job(session: Session, payload: MemoryJobClaimRequest) -> MemoryJob | None:
    now = now_utc()
    stale_locked_before = now - timedelta(seconds=payload.lease_seconds)
    stmt = (
        select(MemoryJob)
        .where(
            or_(
                (MemoryJob.status == "queued") & (MemoryJob.run_after <= now),
                (MemoryJob.status == "running")
                & ((MemoryJob.locked_at.is_(None)) | (MemoryJob.locked_at < stale_locked_before)),
            )
        )
        .order_by(MemoryJob.run_after.asc(), MemoryJob.created_at.asc())
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    if payload.job_types is not None:
        if not payload.job_types:
            return None
        stmt = stmt.where(MemoryJob.job_type.in_(payload.job_types))
    job = session.scalar(stmt)
    if job is None:
        return None
    job.status = "running"
    job.locked_at = now
    job.locked_by = payload.worker_id
    job.attempts += 1
    job.lease_epoch += 1
    job.updated_at = now
    session.flush()
    return job


def complete_memory_job(
    session: Session, job_id: UUID, worker_id: str, lease_token: int | None = None
) -> MemoryJob:
    job = _get_locked_job(session, job_id, worker_id, lease_token)
    now = now_utc()
    job.status = "completed"
    job.locked_at = None
    job.locked_by = None
    job.updated_at = now
    session.flush()
    return job


def fail_memory_job(session: Session, job_id: UUID, payload: MemoryJobFailRequest) -> MemoryJob:
    job = _get_locked_job(session, job_id, payload.worker_id, payload.lease_token)
    now = now_utc()
    job.status = "queued" if payload.requeue else "failed"
    job.locked_at = None
    job.locked_by = None
    if payload.requeue:
        job.run_after = now + timedelta(seconds=payload.retry_after_seconds)
    job.updated_at = now
    if payload.reason:
        job.payload_json = {**job.payload_json, "last_error": payload.reason}
    session.flush()
    return job


def run_memory_job_once(
    session: Session,
    worker_id: str,
    job_types: list[str] | None = None,
    *,
    requeue_failures: bool = False,
    retry_after_seconds: int = 60,
    embedding_generator: EmbeddingGenerator | None = None,
) -> MemoryJob | None:
    """Claim commit is intentional so a worker crash cannot duplicate in-flight work."""

    job = claim_memory_job(
        session,
        MemoryJobClaimRequest(worker_id=worker_id, job_types=job_types),
    )
    if job is None:
        return None

    job_id = job.id
    lease_token = job.lease_epoch
    session.commit()
    try:
        _run_memory_job_handler(session, job, embedding_generator=embedding_generator)
    except Exception as exc:
        session.rollback()
        try:
            return fail_memory_job(
                session,
                job_id,
                MemoryJobFailRequest(
                    worker_id=worker_id,
                    reason=str(exc),
                    requeue=requeue_failures,
                    retry_after_seconds=retry_after_seconds,
                    lease_token=lease_token,
                ),
            )
        except Exception:
            session.rollback()
            try:
                job = _get_locked_job(session, job_id, worker_id, lease_token)
            except Exception:
                raise exc from None
            job.status = "failed"
            job.locked_at = None
            job.locked_by = None
            job.payload_json = {
                **job.payload_json,
                "last_error": f"{exc}; failed to persist normal failure state",
            }
            job.updated_at = now_utc()
            session.flush()
            return job
    return complete_memory_job(session, job_id, worker_id, lease_token)


def _run_memory_job_handler(
    session: Session, job: MemoryJob, *, embedding_generator: EmbeddingGenerator | None = None
) -> None:
    if job.job_type == "compiled_block.upsert":
        payload = CompiledBlockUpsertRequest.model_validate(job.payload_json)
        upsert_compiled_block(session, payload.context, payload.block)
        return
    if job.job_type == "memory.expire_due":
        payload = MemoryExpireDueJob.model_validate(job.payload_json)
        hindsight_config = HindsightConfig.from_settings(load_settings())
        expire_due_memories(session, limit=payload.limit, hindsight_config=hindsight_config)
        return
    if job.job_type == "belief.catchup_recompute":
        settings = load_settings()
        if not settings.belief_catchup_enabled:
            return
        payload = BeliefCatchupJob.model_validate(job.payload_json)
        params = BeliefParams.from_settings(settings)
        belief_catchup_recompute(session, limit=payload.limit, params=params)
        return
    if job.job_type == "reconciliation.detect":
        settings = load_settings()
        if not settings.reconciliation_detect_enabled:
            return
        from akasha.reconciliation import detect_reconciliation_suggestions
        payload = ReconciliationDetectJob.model_validate(job.payload_json)
        detect_reconciliation_suggestions(session, limit=payload.limit)
        return
    if job.job_type == "reflect.refresh":
        settings = load_settings()
        if not (settings.reflect_enabled and settings.reflect_auto_refresh_enabled):
            return
        from akasha.reflect_ops import refresh_reflect_scopes
        payload = ReflectRefreshJob.model_validate(job.payload_json)
        refresh_reflect_scopes(session, settings=settings, limit=payload.limit)
        return
    if job.job_type == "memory_embedding.upsert":
        payload = MemoryEmbeddingCreate.model_validate(job.payload_json)
        create_memory_embedding(session, payload)
        return
    if job.job_type == "memory_embedding.generate":
        if embedding_generator is None:
            raise ValueError("memory_embedding.generate requires an embedding provider")
        payload = MemoryEmbeddingGenerateJob.model_validate(job.payload_json)
        generate_memory_embedding(session, payload, embedding_generator)
        return
    if job.job_type == "memory_embedding.backfill":
        if embedding_generator is None:
            raise ValueError("memory_embedding.backfill requires an embedding provider")
        from akasha.embedding_ops import backfill_memory_embeddings
        backfill_payload = MemoryEmbeddingBackfillJob.model_validate(job.payload_json)
        backfill_memory_embeddings(
            session,
            embedding_generator,
            embedding_model_id=backfill_payload.embedding_model_id,
            limit=backfill_payload.limit,
        )
        return
    if job.job_type == "memory_candidates.extract":
        payload = MemoryCandidateExtractRequest.model_validate(job.payload_json)
        extract_memory_candidates(session, payload)
        return
    if job.job_type == "hindsight.invalidate":
        memory_id_str = job.payload_json.get("memory_id")
        if not memory_id_str:
            raise ValueError("hindsight.invalidate payload missing memory_id")
        config = HindsightConfig.from_settings(load_settings())
        if not config.enabled:
            return
        client = HindsightClient(config)
        invalidate_memory_in_hindsight(session, client, UUID(memory_id_str))
        return
    if job.job_type == "belief.extract":
        memory_id_str = job.payload_json.get("memory_id")
        if not memory_id_str:
            raise ValueError("belief.extract payload missing memory_id")
        settings = load_settings()
        if not settings.belief_extraction_enabled:
            return
        memory = session.get(Memory, UUID(memory_id_str))
        if memory is None or memory.status != MemoryStatus.ACTIVE:
            return

        # ── LLM sentiment path (existing) — only if an LLM extractor is configured ──
        extractor = default_sentiment_extractor(settings)
        if extractor is not None:
            extract_beliefs_from_memory(
                session, memory, settings=settings, extractor=extractor,
            )

        # ── A2: deterministic affect-aggregation path (independent, default-OFF) ──
        if settings.belief_affect_extraction_enabled:
            extract_beliefs_from_memory(
                session, memory, settings=settings,
                memory_extractor=lambda s, m: deterministic_affect_extractions(
                    s, m, threshold=settings.belief_affect_valence_threshold,
                ),
            )

        # ── Shadow-mode envelope extraction (Phase 4 (A) item #1) ──
        # When extraction_envelope_enabled is ON, ALSO run the envelope extractor
        # + compiler for parity comparison. Candidates stay pending (no auto-approve
        # in this slice). When OFF, zero behavior change.
        if settings.extraction_envelope_enabled:
            envelope_extractor = default_envelope_extractor(settings)
            if envelope_extractor is not None:
                envelope = envelope_extractor(memory.content)
                # Compile envelope → sentiment candidates (pending only).
                compile_envelope(envelope, source_memory_id=memory.id, session=session)
        return
    if job.job_type == "hindsight.sync":
        memory_id_str = job.payload_json.get("memory_id")
        if not memory_id_str:
            raise ValueError("hindsight.sync payload missing memory_id")
        memory = session.get(Memory, UUID(memory_id_str))
        # Missing, not-ACTIVE, or non-indexable → no-op success (invalidation handled in 2d)
        if (
            memory is None
            or memory.status != MemoryStatus.ACTIVE
            or not is_indexable_visibility(memory.visibility)
        ):
            return
        config = HindsightConfig.from_settings(load_settings())
        if not config.enabled:
            return
        client = HindsightClient(config)
        sync_memory_to_hindsight(session, client, memory)
        return
    msg = f"unknown job type: {job.job_type}"
    raise ValueError(msg)


def generate_memory_embedding(
    session: Session,
    payload: MemoryEmbeddingGenerateJob,
    embedding_generator: EmbeddingGenerator,
) -> MemoryEmbedding:
    # Guard: if the job pins a model, the worker's provider must match — otherwise a
    # wrong-provider worker would store an embedding under the wrong model_id.
    if (
        payload.embedding_model_id is not None
        and embedding_generator.model_id != payload.embedding_model_id
    ):
        raise ValueError(
            f"embedding provider {embedding_generator.model_id!r} does not match "
            f"job model {payload.embedding_model_id!r}"
        )
    memory = _get_readable_memory(session, payload.context, payload.memory_id)
    embedding = embedding_generator.embed(memory.content)
    return create_memory_embedding(
        session,
        MemoryEmbeddingCreate(
            context=payload.context,
            memory_id=payload.memory_id,
            embedding_model_id=embedding_generator.model_id,
            embedding=embedding,
        ),
    )


def _get_locked_job(
    session: Session, job_id: UUID, worker_id: str, lease_token: int | None = None
) -> MemoryJob:
    job = session.get(MemoryJob, job_id, with_for_update=True)
    if job is None:
        raise KeyError(str(job_id))
    if job.status != "running" or job.locked_by != worker_id:
        raise PolicyError("job is not locked by worker")
    if job.lease_epoch > 0 and lease_token != job.lease_epoch:
        raise PolicyError("job lease token mismatch")
    return job


def _eligible_candidates(
    session: Session,
    request: SearchRequest,
) -> list[Memory]:
    """SQL-eligible, Python-policy-filtered candidates — single source of eligibility truth.

    Returns candidates in SQL order (importance desc, created_at desc), then applies
    can_read_memory + is_memory_current + policy_allows_memory. Optionally applies
    memory_types filter, graph filters, and embedding ranking — exactly what
    search_memories does today, extracted as a reusable helper.
    """
    stmt = select(Memory).where(
        Memory.status == MemoryStatus.ACTIVE,
        memory_eligibility_clause(request.context),
    )
    if request.memory_types:
        stmt = stmt.where(Memory.memory_type.in_(request.memory_types))

    candidates = session.scalars(
        stmt.order_by(Memory.importance.desc(), Memory.created_at.desc())
    ).all()
    now = now_utc()
    eligible = [
        memory
        for memory in candidates
        if can_read_memory(request.context, memory) and is_memory_current(memory, now)
        and policy_allows_memory(session, request.context, memory)
    ]

    graph_entity_ids = _resolve_graph_entity_ids(session, request)
    if graph_entity_ids:
        for entity_id in graph_entity_ids:
            _get_visible_entity(session, request.context, entity_id)
        graph_memory_ids = _graph_memory_ids_for_entities(
            session, request.context, graph_entity_ids, request.graph_depth
        )
        eligible = [memory for memory in eligible if memory.id in graph_memory_ids]
    elif request.graph_query:
        eligible = []

    if request.embedding_model_id and request.query_embedding:
        eligible = _rank_by_embedding(
            session, eligible, request.embedding_model_id, request.query_embedding
        )

    return eligible


def search_memories(
    session: Session,
    request: SearchRequest,
    *,
    affect_params: AffectParams | None = None,
    hindsight_config: HindsightConfig | None = None,
) -> list[Memory]:
    # Phase 2c: Hindsight-enabled path — delegate to hindsight_search when configured.
    if hindsight_config is not None and hindsight_config.enabled:
        return hindsight_search(
            session, request,
            affect_params=affect_params,
            hindsight_config=hindsight_config,
        )

    # Native path: eligibility + lexical/graph/embedding ranking + affect.
    eligible = _eligible_candidates(session, request)
    params = affect_params or DEFAULT_AFFECT_PARAMS
    now = now_utc()

    if request.query:
        eligible = _rank_by_lexical_query(eligible, request.query)

    # Pipeline step 4 (C0.5): affect reweight runs only here, strictly after
    # eligibility (steps 1-2) and relevance ranking (step 3). Capped, stable.
    # mood_congruence (1c) is matched per-candidate by exact scope (C0-D8), so a
    # private mood row is structurally unreachable from a non-private candidate.
    mood_congruence = _build_mood_congruence(session, request.context, now, params)
    eligible = _apply_affect_reweight(eligible, now, params, mood_congruence=mood_congruence)

    results = eligible[: request.limit]
    for memory in results:
        memory.last_recalled_at = now
        memory.access_count = (memory.access_count or 0) + 1
        _audit(session, AuditAction.MEMORY_RECALLED, request.context, memory_id=memory.id)

    return results


def hindsight_search(
    session: Session,
    request: SearchRequest,
    *,
    affect_params: AffectParams | None = None,
    hindsight_config: HindsightConfig,
    client: HindsightClient | None = None,
) -> list[Memory]:
    """Hindsight-backed recall: eligible candidates → bank selection → RRF → affect.

    Privacy-critical: eligibility-first, Hindsight may only narrow/reorder, never
    expand. Re-runs Akasha policy after Hindsight. Affect reweight runs last.
    """
    params = affect_params or DEFAULT_AFFECT_PARAMS
    now = now_utc()

    # STEP 1 — eligibility (native, authoritative)
    eligible = _eligible_candidates(session, request)
    eligible_by_id: dict[UUID, Memory] = {m.id: m for m in eligible}
    eligible_ids: set[UUID] = set(eligible_by_id)

    # STEP 2 — NO-QUERY fallback: no text query → native ranking
    if not request.query:
        # Hindsight can't rank without a query; fall through to native lexical+affect.
        mood_congruence = _build_mood_congruence(session, request.context, now, params)
        ordered = _apply_affect_reweight(eligible, now, params, mood_congruence=mood_congruence)
        results = ordered[: request.limit]
        for memory in results:
            memory.last_recalled_at = now
            memory.access_count = (memory.access_count or 0) + 1
            _audit(session, AuditAction.MEMORY_RECALLED, request.context, memory_id=memory.id)
        return results

    # STEP 3 — ELIGIBLE BANK SELECTION (Approach B): banks that contain synced,
    # indexable, eligible memories.
    try:
        bank_ids = _eligible_hindsight_banks(session, request)
    except Exception:
        # Any unexpected error in bank selection → native fallback.
        return search_memories(session, request, affect_params=affect_params)

    if not bank_ids:
        # No synced banks for this request scope → native fallback.
        return search_memories(session, request, affect_params=affect_params)

    # STEP 4 — HINDSIGHT RECALL per bank
    per_bank_k = min(max(request.limit * 3, 20), 200)
    if client is None:
        client = HindsightClient(hindsight_config)

    try:
        per_bank_lists: dict[str, list[UUID]] = {}
        for bank_id in bank_ids:
            response = client.recall(bank_id, request.query, k=per_bank_k)
            results_list = response.get("results") or response.get("documents") or []
            memory_ids: list[UUID] = []
            seen: set[UUID] = set()
            for item in results_list:
                doc_id = item.get("document_id") or item.get("id") or ""
                parsed = _parse_hindsight_doc_id(doc_id)
                if parsed is not None and parsed not in seen:
                    memory_ids.append(parsed)
                    seen.add(parsed)
            per_bank_lists[bank_id] = memory_ids
    except HindsightError:
        # Any Hindsight failure → full native fallback.
        return search_memories(session, request, affect_params=affect_params)

    # STEP 5 — RRF merge
    fused: dict[UUID, float] = {}
    best_rank: dict[UUID, int] = {}
    for bank_list in per_bank_lists.values():
        for rank, mid in enumerate(bank_list, start=1):
            rrf_score = 1.0 / (60 + rank)
            fused[mid] = fused.get(mid, 0.0) + rrf_score
            if mid not in best_rank or rank < best_rank[mid]:
                best_rank[mid] = rank

    # Build fused ordering: (fused desc, best_rank asc, created_at desc, str(id) asc)
    def _fused_sort_key(mid: UUID) -> tuple:
        mem = eligible_by_id.get(mid)
        if mem is None:
            return (0.0, 999999, 0.0, str(mid))
        created = mem.created_at.timestamp() if mem.created_at else 0.0
        return (-fused.get(mid, 0.0), best_rank.get(mid, 999999), -created, str(mid))

    fused_ids = sorted(fused, key=_fused_sort_key)

    # STEP 6 — NARROW + RE-CHECK (defense-in-depth)
    narrowed: list[Memory] = []
    for mid in fused_ids:
        if mid not in eligible_ids:
            continue  # Hindsight returned a non-eligible id; drop it.
        mem = eligible_by_id[mid]
        if not (can_read_memory(request.context, mem)
                and is_memory_current(mem, now)
                and policy_allows_memory(session, request.context, mem)):
            continue
        narrowed.append(mem)

    # STEP 7 — AFFECT LAST
    mood_congruence = _build_mood_congruence(session, request.context, now, params)
    ordered = _apply_affect_reweight(narrowed, now, params, mood_congruence=mood_congruence)

    results = ordered[: request.limit]
    for memory in results:
        memory.last_recalled_at = now
        memory.access_count = (memory.access_count or 0) + 1
        _audit(session, AuditAction.MEMORY_RECALLED, request.context, memory_id=memory.id)

    return results


def _eligible_hindsight_banks_stmt(request: SearchRequest):
    """Build the bank-selection statement (privacy-critical filter; testable in isolation).

    Filters: hindsight_sync.status=='synced' + Memory.status ACTIVE +
    Memory.visibility IN INDEXABLE_VISIBILITIES + memory_eligibility_clause + optional
    memory_types. This is what structurally excludes private/agent-only/operational banks.
    """
    stmt = (
        select(HindsightSync.bank_id)
        .join(Memory, Memory.id == HindsightSync.memory_id)
        .where(
            HindsightSync.status == "synced",
            Memory.status == MemoryStatus.ACTIVE,
            Memory.visibility.in_(INDEXABLE_VISIBILITIES),
        )
        .where(memory_eligibility_clause(request.context))
        .distinct()
    )
    if request.memory_types:
        stmt = stmt.where(Memory.memory_type.in_(request.memory_types))
    return stmt.order_by(HindsightSync.bank_id.asc())


def _eligible_hindsight_banks(session: Session, request: SearchRequest) -> list[str]:
    """Return bank_ids that have synced, indexable, eligible memories for *request*."""
    return list(session.scalars(_eligible_hindsight_banks_stmt(request)).all())


def _parse_hindsight_doc_id(doc_id: str) -> UUID | None:
    """Parse ``akasha_memory:<uuid>`` from a Hindsight document id.

    Optionally handles ``:chunk:<n>`` suffix by ignoring it. Returns None for
    unparsable ids.
    """
    prefix = "akasha_memory:"
    if not doc_id.startswith(prefix):
        return None
    tail = doc_id[len(prefix):]
    # Strip optional :chunk:<n> suffix
    chunk_idx = tail.find(":chunk:")
    if chunk_idx != -1:
        tail = tail[:chunk_idx]
    try:
        return UUID(tail)
    except (ValueError, AttributeError):
        return None


def surface_salient_memories(
    session: Session,
    request: "SalienceSurfaceRequest",
    *,
    affect_params: AffectParams | None = None,
) -> list[Memory]:
    """(C) weight-pool surfacing: a parallel recall path, not part of ranking.

    Reuses the identical eligibility filter as `search_memories` (SQL eligibility +
    Python policy re-check), then orders the eligible set by read-time
    `memory_salience` (optionally requiring `unresolved`), caps the count, and audits
    each as a normal recall. Because it runs through the same policy filter, a private
    salient memory is invisible as content and exerts zero pressure on selection,
    ordering, latency, or tone in any other-scope context. It exposes no counts or
    scores — only the capped, eligible memories themselves.
    """

    params = affect_params or DEFAULT_AFFECT_PARAMS
    stmt = select(Memory).where(
        Memory.status == MemoryStatus.ACTIVE,
        memory_eligibility_clause(request.context),
    )
    candidates = session.scalars(
        stmt.order_by(Memory.created_at.desc(), Memory.id.asc())
    ).all()
    now = now_utc()
    eligible = [
        memory
        for memory in candidates
        if can_read_memory(request.context, memory)
        and is_memory_current(memory, now)
        and policy_allows_memory(session, request.context, memory)
    ]
    if request.unresolved_only:
        eligible = [memory for memory in eligible if memory.unresolved]

    ranked = _order_by_salience(eligible, now, params)
    results = ranked[: request.limit]
    for memory in results:
        memory.last_recalled_at = now
        memory.access_count += 1
        _audit(session, AuditAction.MEMORY_RECALLED, request.context, memory_id=memory.id)

    return results


def _resolve_graph_entity_ids(session: Session, request: SearchRequest) -> list[UUID]:
    resolved = list(request.graph_entity_ids or [])
    if request.graph_query:
        entities = search_memory_entities(
            session,
            MemoryEntitySearchRequest(
                context=request.context,
                query=request.graph_query,
                entity_type=request.graph_entity_type,
                limit=20,
            ),
        )
        resolved.extend(entity.id for entity in entities)
    deduped = []
    seen = set()
    for entity_id in resolved:
        if entity_id in seen:
            continue
        seen.add(entity_id)
        deduped.append(entity_id)
    return deduped


def _graph_memory_ids_for_entities(
    session: Session, context: ContextEnvelope, entity_ids: list[UUID], depth: int
) -> set[UUID]:
    visited = set(entity_ids)
    frontier = set(entity_ids)
    memory_ids: set[UUID] = set()

    for _ in range(depth + 1):
        if not frontier:
            break
        mentions = session.scalars(
            select(MemoryEntityMention).where(MemoryEntityMention.entity_id.in_(frontier))
        ).all()
        memory_ids.update(mention.memory_id for mention in mentions)

        relationships = [
            relationship
            for relationship in session.scalars(
                select(MemoryRelationship).where(
                    (MemoryRelationship.subject_entity_id.in_(frontier))
                    | (MemoryRelationship.object_entity_id.in_(frontier))
                )
            ).all()
            if _relationship_visible(session, context, relationship)
        ]
        for relationship in relationships:
            if relationship.source_memory_id:
                memory_ids.add(relationship.source_memory_id)

        next_frontier = set()
        for relationship in relationships:
            if relationship.subject_entity_id in frontier and relationship.object_entity_id:
                next_frontier.add(relationship.object_entity_id)
            if relationship.object_entity_id in frontier:
                next_frontier.add(relationship.subject_entity_id)
        next_frontier -= visited
        visited.update(next_frontier)
        frontier = next_frontier

    return memory_ids


def _rank_by_embedding(
    session: Session,
    memories: list[Memory],
    embedding_model_id: str,
    query_embedding: list[float],
) -> list[Memory]:
    if not memories:
        return []
    memory_ids = [memory.id for memory in memories]
    stmt = (
        select(MemoryEmbedding)
        .where(
            MemoryEmbedding.memory_id.in_(memory_ids),
            MemoryEmbedding.embedding_model_id == embedding_model_id,
        )
        .order_by(MemoryEmbedding.created_at.desc())
    )
    latest_by_memory_id = {}
    for embedding in session.scalars(stmt).all():
        latest_by_memory_id.setdefault(embedding.memory_id, embedding)

    scored = []
    for memory in memories:
        embedding = latest_by_memory_id.get(memory.id)
        if embedding is None or embedding.embedding is None:
            continue
        distance = _squared_l2_distance(query_embedding, embedding.embedding)
        if distance is None:
            continue
        scored.append((distance, -memory.importance, -memory.created_at.timestamp(), memory))
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return [memory for *_unused, memory in scored]


def _rank_by_lexical_query(memories: list[Memory], query: str) -> list[Memory]:
    query_sequence = _filtered_lexical_tokens(query)
    query_terms = _dedupe_terms(query_sequence)
    if not query_terms:
        return []
    scored = []
    for memory in memories:
        content = memory.content.casefold()
        content_terms = _filtered_lexical_tokens(content)
        term_counts = Counter(content_terms)
        exact_match = _has_consecutive_terms(query_sequence, content_terms)
        matched_terms = [term for term in query_terms if term_counts.get(term, 0) > 0]
        if not exact_match and not matched_terms:
            continue
        coverage = len(matched_terms) / len(query_terms)
        frequency = sum(term_counts[term] for term in matched_terms)
        importance = memory.importance or 0
        created_at = memory.created_at.timestamp() if memory.created_at else 0
        scored.append(
            (
                not exact_match,
                -coverage,
                -importance,
                -frequency,
                -created_at,
                memory,
            )
        )
    scored.sort(key=lambda item: item[:-1])
    return [memory for *_unused, memory in scored]


def _has_consecutive_terms(query_terms: list[str], content_terms: list[str]) -> bool:
    if not query_terms or len(query_terms) > len(content_terms):
        return False
    query_length = len(query_terms)
    for index in range(len(content_terms) - query_length + 1):
        if content_terms[index : index + query_length] == query_terms:
            return True
    return False


def _filtered_lexical_tokens(text: str) -> list[str]:
    return [
        token
        for token in _LEXICAL_TOKEN_RE.findall(text.casefold())
        if len(token) >= 2 and token not in _LEXICAL_STOPWORDS
    ]


def _dedupe_terms(tokens: list[str]) -> list[str]:
    seen = set()
    terms = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        terms.append(token)
    return terms


def _squared_l2_distance(
    query_embedding: list[float], memory_embedding: list[float]
) -> float | None:
    if len(query_embedding) != len(memory_embedding):
        return None
    return sum(
        (left - right) ** 2
        for left, right in zip(query_embedding, memory_embedding, strict=True)
    )


def _merge_aliases(existing: list, new_aliases: list[str]) -> list[str]:
    merged = []
    seen = set()
    for alias in [*existing, *new_aliases]:
        normalized = str(alias).casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        merged.append(str(alias))
    return merged


def _entity_has_readable_mention(
    session: Session, context: ContextEnvelope, entity_id: UUID
) -> bool:
    memory_ids = session.scalars(
        select(MemoryEntityMention.memory_id).where(
            MemoryEntityMention.entity_id == entity_id
        )
    ).all()
    return any(_can_access_memory_id(session, context, mid) for mid in memory_ids)


def _get_visible_entity(
    session: Session, context: ContextEnvelope, entity_id: UUID,
    *, require_readable_mention: bool = True,
) -> MemoryEntity:
    entity = session.get(MemoryEntity, entity_id)
    if entity is None:
        raise KeyError(str(entity_id))
    if entity.family_id is not None and entity.family_id != context.family_id:
        raise PolicyError("entity access denied")
    if require_readable_mention and not _entity_has_readable_mention(session, context, entity_id):
        raise PolicyError("entity access denied")
    return entity


def _relationship_current(relationship: MemoryRelationship, now) -> bool:
    if relationship.valid_from is not None and relationship.valid_from > now:
        return False
    if relationship.valid_until is not None and relationship.valid_until <= now:
        return False
    return True


def _relationship_visible(
    session: Session, context: ContextEnvelope, relationship: MemoryRelationship
) -> bool:
    try:
        if not _relationship_current(relationship, now_utc()):
            return False
        _get_visible_entity(session, context, relationship.subject_entity_id)
        if relationship.object_entity_id:
            _get_visible_entity(session, context, relationship.object_entity_id)
        if relationship.source_memory_id:
            _get_readable_memory(session, context, relationship.source_memory_id)
    except (KeyError, PolicyError):
        return False
    return True


def _get_readable_memory(session: Session, context: ContextEnvelope, memory_id: UUID) -> Memory:
    memory = session.get(Memory, memory_id)
    if memory is None:
        raise KeyError(str(memory_id))
    if not (
        memory.status == MemoryStatus.ACTIVE
        and can_read_memory(context, memory)
        and is_memory_current(memory, now_utc())
        and policy_allows_memory(session, context, memory)
    ):
        raise PolicyError("memory access denied")
    return memory


def _can_access_memory_id(session: Session, context: ContextEnvelope, memory_id: UUID) -> bool:
    try:
        _get_readable_memory(session, context, memory_id)
    except (KeyError, PolicyError):
        return False
    return True


def memory_eligibility_clause(context: ContextEnvelope):
    clauses = []
    if context.surface_context in {SurfaceContext.DISCORD_DM, SurfaceContext.PRIVATE_CLI}:
        clauses.append(
            (Memory.visibility == Visibility.PRIVATE_TO_PERSON)
            & (Memory.owner_person_id == context.actor_person_id)
            & (Memory.owner_person_id.is_not(None))
        )

    if context.surface_context in {
        SurfaceContext.DISCORD_DM,
        SurfaceContext.FAMILY_CHANNEL,
        SurfaceContext.PRIVATE_CLI,
    }:
        clauses.append(
            (Memory.visibility == Visibility.VISIBLE_TO_FAMILY)
            & (Memory.family_id == context.family_id)
            & (Memory.family_id.is_not(None))
        )

    if context.context_id:
        clauses.append(
            (Memory.visibility == Visibility.VISIBLE_IN_CHANNEL)
            & (Memory.context_id == context.context_id)
            & (Memory.platform == context.platform)
            & (Memory.platform.is_not(None))
        )

    if context.surface_context in {SurfaceContext.REPO_CLI, SurfaceContext.PRIVATE_CLI}:
        if context.repo_path:
            clauses.append(
                (Memory.visibility == Visibility.PROJECT_SCOPED)
                & (Memory.project_ref == context.repo_path)
            )
        clauses.append(
            (Memory.visibility == Visibility.VISIBLE_TO_AGENT_ONLY)
            & (
                (Memory.owner_person_id.is_(None))
                | (Memory.owner_person_id == context.actor_person_id)
            )
        )
        clauses.append(Memory.visibility == Visibility.OPERATIONAL)

    if not clauses:
        return false()
    return or_(*clauses)


def policy_allows_memory(session: Session, context: ContextEnvelope, memory: Memory) -> bool:
    return policy_allows_scope(
        session,
        context,
        memory.visibility,
        memory.memory_type,
        sensitivity=memory.sensitivity,
        context_id=memory.context_id,
    )


def policy_allows_scope(
    session: Session,
    context: ContextEnvelope,
    visibility: str,
    memory_type: str,
    sensitivity: int,
    context_id: str | None,
) -> bool:
    now = now_utc()
    policies = list(
        session.scalars(
            select(MemoryAccessPolicy).where(
                (MemoryAccessPolicy.expires_at.is_(None))
                | (MemoryAccessPolicy.expires_at > now)
            )
        ).all()
    )
    matching_policies = [
        policy
        for policy in policies
        if _policy_matches(policy, context, visibility, memory_type, sensitivity)
    ]
    if any(policy.decision == PolicyDecision.DENY for policy in matching_policies):
        return False

    grants = list(
        session.scalars(
            select(TemporaryAccessGrant).where(TemporaryAccessGrant.expires_at > now)
        ).all()
    )
    if any(_grant_matches(grant, context, visibility, memory_type, context_id) for grant in grants):
        return True

    if any(policy.decision == PolicyDecision.ALLOW for policy in matching_policies):
        return True

    return True


def _policy_matches(
    policy: MemoryAccessPolicy,
    context: ContextEnvelope,
    visibility: str,
    memory_type: str,
    sensitivity: int,
) -> bool:
    return (
        _matches_any(policy.subject_agent, context.caller_agent)
        and (policy.actor_person_id is None or policy.actor_person_id == context.actor_person_id)
        and _matches_any(policy.context_type, context.surface_context)
        and _matches_any(policy.memory_scope, visibility)
        and _matches_any(policy.memory_type, memory_type)
        and (policy.sensitivity_max is None or sensitivity <= policy.sensitivity_max)
    )


def _grant_matches(
    grant: TemporaryAccessGrant,
    context: ContextEnvelope,
    visibility: str,
    memory_type: str,
    context_id: str | None,
) -> bool:
    return (
        _matches_any(grant.subject_agent, context.caller_agent)
        and (grant.actor_person_id is None or grant.actor_person_id == context.actor_person_id)
        and _matches_any(grant.memory_scope, visibility)
        and _matches_any(grant.memory_type, memory_type)
        and (grant.context_id is None or grant.context_id == context_id)
        and _matches_any(grant.purpose, context.purpose)
    )


def _matches_any(rule_value: str, actual_value) -> bool:
    return rule_value == "any" or rule_value == _enum_value(actual_value)


def _enum_value(value) -> str:
    return getattr(value, "value", value)


def is_memory_current(memory: Memory, now) -> bool:
    if memory.expires_at is not None and memory.expires_at <= now:
        return False
    if memory.valid_from is not None and memory.valid_from > now:
        return False
    if memory.valid_until is not None and memory.valid_until <= now:
        return False
    return True


def belief_catchup_recompute(
    session: Session,
    *,
    now: datetime | None = None,
    limit: int = 100,
    params: BeliefParams | None = None,
) -> list[UUID]:
    """C1+C2: recompute beliefs whose stored projection has silently gone stale.

    A belief's stored projection is exact at each recompute but can lag when time passes
    with no belief touch. This catch-up covers BOTH staleness sources and recomputes each
    affected belief in place from its OWN open evidence as-of now — same-scope,
    recompute-only (no candidates, no deletion), idempotent:

    - C1 (temporal edge): evidence valid_from/valid_to derive from a possibly-future
      event_date; a future edge that has now passed (without a belief touch since) means
      the projection over-/under-counts that evidence.
    - C2 (stale aging): a belief whose newest OPEN evidence has aged past
      ``stale_after_days`` should be BeliefState.STALE, but nothing recomputes it until
      touched. Detected via a grouped open-evidence rollup (MAX(created_at), SUM(weight));
      the SQL crossover uses ceil(stale_after_days) days to mirror belief_state's whole-day
      floor. The same ``params`` drive both detection and recompute so selection and result
      stay consistent.

    Idempotent: a second run finds nothing — C1 edges no longer satisfy the predicate, and
    C2-aged beliefs are now state == STALE.
    """
    now = now or now_utc()
    params = params or DEFAULT_BELIEF_PARAMS

    # C1: belief ids with a temporal edge that has passed since the belief was last
    # recomputed (updated_at == "projection last recomputed").
    edge_ids = list(
        session.scalars(
            select(SentimentBeliefEvidence.belief_id)
            .join(SentimentBelief, SentimentBelief.id == SentimentBeliefEvidence.belief_id)
            .where(
                or_(
                    (SentimentBeliefEvidence.valid_from <= now)
                    & (SentimentBelief.updated_at < SentimentBeliefEvidence.valid_from),
                    (SentimentBeliefEvidence.valid_to.is_not(None))
                    & (SentimentBeliefEvidence.valid_to <= now)
                    & (SentimentBelief.updated_at < SentimentBeliefEvidence.valid_to),
                )
            )
            .distinct()
            .order_by(SentimentBeliefEvidence.belief_id)
            .limit(limit)
        ).all()
    )

    # C2: belief ids whose newest OPEN-as-of-now evidence has aged past stale_after_days
    # and are not already STALE. Rollup over open evidence only (matches _open_evidence_tuples).
    open_cond = (
        (SentimentBeliefEvidence.valid_from.is_(None) | (SentimentBeliefEvidence.valid_from <= now))
        & (SentimentBeliefEvidence.valid_to.is_(None) | (SentimentBeliefEvidence.valid_to > now))
    )
    rollup = (
        select(
            SentimentBeliefEvidence.belief_id.label("belief_id"),
            func.max(SentimentBeliefEvidence.created_at).label("last_ev"),
            func.sum(SentimentBeliefEvidence.weight).label("open_weight"),
        )
        .where(open_cond)
        .group_by(SentimentBeliefEvidence.belief_id)
        .subquery()
    )
    stale_delta = timedelta(days=math.ceil(params.stale_after_days))
    aging_ids = list(
        session.scalars(
            select(SentimentBelief.id)
            .join(rollup, rollup.c.belief_id == SentimentBelief.id)
            .where(
                rollup.c.last_ev.is_not(None),
                rollup.c.last_ev + stale_delta <= now,
                rollup.c.open_weight >= params.min_weight,
                SentimentBelief.state != BeliefState.STALE.value,
            )
            .order_by(SentimentBelief.id)
            .limit(limit)
        ).all()
    )

    # Combine both staleness sources, dedupe preserving order, cap at limit.
    stale_ids = list(dict.fromkeys([*edge_ids, *aging_ids]))[:limit]

    recomputed: list[UUID] = []
    for belief_id in stale_ids:
        # P0: lock the belief row — foreground approve/invalidate/close recomputes are NOT
        # serialized by the worker queue. Recompute is idempotent, so a redundant recompute
        # after a concurrent touch is harmless.
        belief = session.scalars(
            select(SentimentBelief).where(SentimentBelief.id == belief_id).with_for_update()
        ).first()
        if belief is None:
            continue
        all_evidence = list(
            session.scalars(
                select(SentimentBeliefEvidence).where(
                    SentimentBeliefEvidence.belief_id == belief.id
                )
            ).all()
        )
        recompute_belief(belief, _open_evidence_tuples(all_evidence, now), now=now, params=params)
        belief.updated_at = now
        _audit_worker(
            session,
            AuditAction.BELIEF_CATCHUP_RECOMPUTED,
            memory_id=None,
            reason="belief catch-up recompute (temporal-edge / stale-aging)",
            metadata_json={"belief_id": str(belief.id), "as_of": now.isoformat()},
        )
        recomputed.append(belief.id)

    session.flush()
    return recomputed


def expire_due_memories(
    session: Session, *, limit: int = 100,
    hindsight_config: "HindsightConfig | None" = None,
) -> list[Memory]:
    now = now_utc()
    memories = list(
        session.scalars(
            select(Memory)
            .where(
                Memory.status == MemoryStatus.ACTIVE,
                Memory.expires_at.is_not(None),
                Memory.expires_at <= now,
            )
            .order_by(Memory.expires_at.asc(), Memory.created_at.asc())
            .limit(limit)
        ).all()
    )
    for memory in memories:
        memory.status = MemoryStatus.EXPIRED
        memory.updated_at = now
        _invalidate_related_blocks(session, memory, invalidated_at=now)
        _audit_worker(
            session,
            AuditAction.MEMORY_EXPIRED,
            memory_id=memory.id,
            reason="memory expires_at reached",
        )
        # A3: expiry, like forget, invalidates belief evidence derived from this
        # now-non-ACTIVE memory (invalidate_belief_evidence_for_memory treats
        # non-ACTIVE source evidence as invalid) and removes its Hindsight doc.
        invalidate_belief_evidence_for_memory(session, memory)
        if hindsight_config is not None:
            enqueue_hindsight_invalidate(session, memory.id, hindsight_config)
    session.flush()
    return memories


def invalidate_belief_evidence_for_memory(
    session: Session, memory: Memory,
) -> list[UUID]:
    """Remove SentimentBeliefEvidence rows that are invalidated by a memory change.

    An evidence row is invalid if EITHER:
      (i)  memory.status != MemoryStatus.ACTIVE (forget/delete), OR
      (ii) the memory's current scope tuple (visibility, owner_person_id,
           family_id, platform, context_id, project_ref) != the belief's
           scope tuple (future downgrade/scope-mutation).

    Removes invalid evidence and recomputes the affected beliefs synchronously.
    If no evidence exists for the memory, this is a no-op.

    Returns the list of affected belief_ids (empty = no beliefs affected).
    Raises on error — caller must treat this as a correctness invariant.
    """
    evidence_rows = list(
        session.scalars(
            select(SentimentBeliefEvidence)
            .where(SentimentBeliefEvidence.source_memory_id == memory.id)
        ).all()
    )
    if not evidence_rows:
        return []

    memory_scope = (
        memory.visibility, memory.owner_person_id, memory.family_id,
        memory.platform, memory.context_id, memory.project_ref,
    )
    memory_is_active = memory.status == MemoryStatus.ACTIVE

    affected_belief_ids: set[UUID] = set()
    invalid_evidence_ids: list[UUID] = []

    for ev in evidence_rows:
        belief = session.get(SentimentBelief, ev.belief_id)
        if belief is None:
            # Orphan evidence — remove regardless.
            invalid_evidence_ids.append(ev.id)
            continue

        belief_scope = (
            belief.visibility, belief.owner_person_id, belief.family_id,
            belief.platform, belief.context_id, belief.project_ref,
        )
        is_invalid = not memory_is_active or memory_scope != belief_scope
        if is_invalid:
            invalid_evidence_ids.append(ev.id)
            affected_belief_ids.add(ev.belief_id)

    if invalid_evidence_ids:
        # Bulk-delete invalid evidence rows.
        delete_stmt = (
            SentimentBeliefEvidence.__table__.delete()
            .where(SentimentBeliefEvidence.id.in_(invalid_evidence_ids))
        )
        session.execute(delete_stmt)
        session.flush()

    # Recompute each affected belief from its REMAINING evidence.
    now = now_utc()
    for belief_id in affected_belief_ids:
        belief = session.get(SentimentBelief, belief_id)
        if belief is None:
            continue

        remaining = list(
            session.scalars(
                select(SentimentBeliefEvidence)
                .where(SentimentBeliefEvidence.belief_id == belief_id)
            ).all()
        )
        recompute_belief(
            belief,
            _open_evidence_tuples(remaining, now),
            now=now,
        )
        belief.updated_at = now
        session.flush()

        # Audit — record the specific affected belief (not just the source memory).
        _audit_worker(
            session,
            AuditAction.BELIEF_EVIDENCE_INVALIDATED,
            memory_id=memory.id,
            reason=(
                f"belief evidence invalidated: belief {belief_id} "
                f"memory {memory.id} status={memory.status.value}"
            ),
            metadata_json={"belief_id": str(belief_id)},
        )

    return list(affected_belief_ids)


def close_belief_evidence_for_superseded_memory(
    session: Session, superseded: Memory, *, closed_at: datetime,
) -> list[UUID]:
    """Close OPEN belief-evidence rows for a superseded memory and recompute beliefs.

    Selects evidence rows source_memory_id == superseded.id AND valid_to IS NULL
    (only OPEN evidence — idempotent on re-run).  Sets valid_to = closed_at on
    each row; if closed_at < evidence.valid_from, clamps to valid_from (empty
    half-open interval).  Recomputes each affected belief over its remaining OPEN
    evidence.  Audits one BELIEF_EVIDENCE_CLOSED row per call.

    Synchronous, raises on error, no-op when no evidence exists.
    Returns sorted affected belief ids.
    """
    # FOR UPDATE serializes concurrent closers of the same memory: the second
    # closer blocks, then re-evaluates the WHERE against the committed rows,
    # finds valid_to already set (no longer NULL), and no-ops — closure stays
    # monotonic (earliest supersession wins, never reopened by a later racer).
    evidence_rows = list(
        session.scalars(
            select(SentimentBeliefEvidence)
            .where(
                SentimentBeliefEvidence.source_memory_id == superseded.id,
                SentimentBeliefEvidence.valid_to.is_(None),
            )
            .with_for_update()
        ).all()
    )
    if not evidence_rows:
        return []

    affected_belief_ids: set[UUID] = set()
    for ev in evidence_rows:
        affected_belief_ids.add(ev.belief_id)
        if ev.valid_from is not None and closed_at < ev.valid_from:
            ev.valid_to = ev.valid_from  # empty half-open interval (clamp inverted)
        else:
            ev.valid_to = closed_at

    session.flush()

    now = now_utc()
    for belief_id in affected_belief_ids:
        belief = session.get(SentimentBelief, belief_id)
        if belief is None:
            continue

        remaining = list(
            session.scalars(
                select(SentimentBeliefEvidence)
                .where(SentimentBeliefEvidence.belief_id == belief_id)
            ).all()
        )
        recompute_belief(
            belief,
            _open_evidence_tuples(remaining, now),
            now=now,
        )
        belief.updated_at = now
        session.flush()

    # One audit log per call — metadata has belief ids + counts only (no content).
    belief_id_strings = sorted(str(bid) for bid in affected_belief_ids)
    _audit_worker(
        session,
        AuditAction.BELIEF_EVIDENCE_CLOSED,
        memory_id=superseded.id,
        reason=(
            f"belief evidence closed for superseded memory {superseded.id}: "
            f"{len(evidence_rows)} evidence rows, {len(affected_belief_ids)} beliefs affected"
        ),
        metadata_json={
            "belief_ids": belief_id_strings,
            "evidence_count": len(evidence_rows),
        },
    )

    return sorted(affected_belief_ids)


def forget_memory(
    session: Session,
    context: ContextEnvelope,
    memory_id: UUID,
    reason: str,
    *,
    hindsight_config: HindsightConfig | None = None,
) -> Memory:
    memory = session.get(Memory, memory_id)
    if memory is None:
        raise KeyError(str(memory_id))
    if not can_forget_memory(context, memory):
        raise PolicyError("memory forget denied")

    memory.status = MemoryStatus.DELETED
    memory.updated_at = now_utc()
    _invalidate_related_blocks(session, memory)
    _audit(session, AuditAction.MEMORY_FORGOTTEN, context, memory_id=memory_id, reason=reason)

    # SYNCHRONOUS belief-evidence invalidation — correctness invariant.
    # Must happen inside the same transaction as the status change.
    invalidate_belief_evidence_for_memory(session, memory)

    if hindsight_config is not None:
        enqueue_hindsight_invalidate(session, memory.id, hindsight_config)

    return memory


def _invalidate_related_blocks(session: Session, memory: Memory, *, invalidated_at=None) -> None:
    now = invalidated_at or now_utc()
    stmt = select(CompiledBlock)
    for block in session.scalars(stmt).all():
        if block.invalidated_at is not None:
            continue
        if memory.owner_person_id and block.owner_person_id == memory.owner_person_id:
            block.invalidated_at = now
        elif memory.family_id and block.family_id == memory.family_id:
            block.invalidated_at = now
        elif memory.context_id and block.context_id == memory.context_id:
            block.invalidated_at = now
        elif memory.project_ref and block.project_ref == memory.project_ref:
            block.invalidated_at = now
        elif (
            memory.owner_person_id is None
            and memory.family_id is None
            and memory.context_id is None
            and memory.project_ref is None
            and block.block_scope == memory.visibility
        ):
            block.invalidated_at = now


def _audit_worker(
    session: Session,
    action: AuditAction,
    memory_id: UUID | None = None,
    reason: str | None = None,
    metadata_json: dict | None = None,
) -> None:
    merged = {"purpose": "ops"}
    if metadata_json:
        merged.update(metadata_json)
    session.add(
        MemoryAuditLog(
            action=action,
            memory_id=memory_id,
            actor_person_id=None,
            caller_agent="akasha_worker",
            surface_context="worker",
            context_id=None,
            reason=reason,
            metadata_json=merged,
        )
    )


def record_denial(
    session: Session,
    context: ContextEnvelope,
    reason: str,
    memory_id: UUID | None = None,
) -> None:
    session.rollback()
    _audit(session, AuditAction.READ_DENIED, context, memory_id=memory_id, reason=reason)
    session.commit()


def _audit(
    session: Session,
    action: AuditAction,
    context: ContextEnvelope,
    memory_id: UUID | None = None,
    reason: str | None = None,
    metadata: dict | None = None,
) -> None:
    metadata_json = {
        "persona": context.persona,
        "platform": context.platform,
        "family_id": str(context.family_id) if context.family_id else None,
        "purpose": context.purpose,
        "repo_path": context.repo_path,
    }
    if metadata:
        metadata_json.update(metadata)
    session.add(
        MemoryAuditLog(
            action=action,
            memory_id=memory_id,
            actor_person_id=context.actor_person_id,
            caller_agent=context.caller_agent,
            surface_context=context.surface_context,
            context_id=context.context_id,
            reason=reason,
            metadata_json=metadata_json,
        )
    )
