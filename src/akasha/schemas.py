from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from akasha.enums import (
    BeliefState,
    CallerAgent,
    MemoryStatus,
    MemoryType,
    Persona,
    Platform,
    PolicyDecision,
    Purpose,
    SourceKind,
    SurfaceContext,
    Visibility,
)


class ContextEnvelope(BaseModel):
    caller_agent: CallerAgent
    persona: Persona
    platform: Platform
    platform_user_id: str | None = Field(default=None, max_length=512)
    actor_person_id: UUID | None = None
    family_id: UUID | None = None
    surface_context: SurfaceContext
    context_id: str | None = None
    purpose: Purpose
    repo_path: str | None = None


class FamilyCreate(BaseModel):
    display_name: str = Field(min_length=1, max_length=200)


class FamilyRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    display_name: str
    created_at: datetime
    updated_at: datetime


class PersonCreate(BaseModel):
    display_name: str = Field(min_length=1, max_length=200)
    family_id: UUID | None = None


class PersonRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    family_id: UUID | None
    display_name: str
    created_at: datetime
    updated_at: datetime


class PersonIdentityCreate(BaseModel):
    person_id: UUID
    platform: Platform
    platform_user_id: str = Field(min_length=1, max_length=512)
    display_name: str | None = Field(default=None, max_length=200)


class PersonIdentityRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    person_id: UUID
    platform: Platform
    platform_user_id: str
    display_name: str | None
    created_at: datetime


class ConversationContextCreate(BaseModel):
    platform: Platform
    context_id: str = Field(min_length=1, max_length=512)
    context_type: SurfaceContext
    family_id: UUID | None = None
    display_name: str | None = Field(default=None, max_length=200)


class ConversationContextRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    platform: Platform
    context_id: str
    context_type: SurfaceContext
    family_id: UUID | None
    display_name: str | None
    created_at: datetime


class EpisodeCreate(BaseModel):
    actor_person_id: UUID | None = None
    platform: Platform
    context_id: str | None = Field(default=None, max_length=512)
    source_ref: str | None = Field(default=None, max_length=512)
    content: str = Field(min_length=1, max_length=12000)
    metadata: dict = Field(default_factory=dict)
    expires_at: datetime | None = None


class EpisodeRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    actor_person_id: UUID | None
    platform: Platform
    context_id: str | None
    source_ref: str | None
    content: str
    metadata_json: dict
    created_at: datetime
    expires_at: datetime | None


class MemoryCreate(BaseModel):
    owner_person_id: UUID | None = None
    family_id: UUID | None = None
    platform: Platform | None = None
    memory_type: MemoryType
    content: str = Field(min_length=1, max_length=8000)
    visibility: Visibility
    source: SourceKind = SourceKind.ASSERTED
    domain: str | None = Field(default=None, max_length=80)
    context_id: str | None = Field(default=None, max_length=512)
    project_ref: str | None = Field(default=None, max_length=512)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    sensitivity: int = Field(default=1, ge=0, le=5)
    event_date: datetime | None = None
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    expires_at: datetime | None = None
    valence: float | None = Field(default=None, ge=-1.0, le=1.0)
    arousal: float | None = Field(default=None, ge=0.0, le=1.0)
    dominance: float | None = Field(default=None, ge=0.0, le=1.0)
    salience_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    unresolved: bool = False
    last_reinforced_at: datetime | None = None
    source_episode_ids: list[UUID] = Field(default_factory=list)
    supersedes_id: UUID | None = None
    derived_from_id: UUID | None = None
    metadata: dict = Field(default_factory=dict)


class MemoryRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    owner_person_id: UUID | None
    family_id: UUID | None
    platform: Platform | None
    memory_type: MemoryType
    status: MemoryStatus
    visibility: Visibility
    source: SourceKind
    domain: str | None
    context_id: str | None
    project_ref: str | None
    content: str
    confidence: float
    importance: float
    sensitivity: int
    event_date: datetime | None
    valid_from: datetime | None
    valid_until: datetime | None
    expires_at: datetime | None
    valence: float | None
    arousal: float | None
    dominance: float | None
    salience_weight: float
    unresolved: bool
    last_reinforced_at: datetime | None
    supersedes_id: UUID | None
    superseded_by_id: UUID | None
    derived_from_id: UUID | None
    metadata_json: dict
    created_at: datetime
    updated_at: datetime


class MemoryEmbeddingCreate(BaseModel):
    context: ContextEnvelope
    memory_id: UUID
    embedding_model_id: str = Field(min_length=1, max_length=200)
    embedding: list[float] = Field(min_length=1, max_length=4096)


class MemoryEmbeddingListRequest(BaseModel):
    context: ContextEnvelope
    memory_id: UUID


class MemoryEmbeddingGenerateJob(BaseModel):
    context: ContextEnvelope
    memory_id: UUID
    # Optional guard: if set, the handler requires the worker's embedding provider
    # model_id to match, so a wrong-provider worker can't fill a model-specific slot.
    embedding_model_id: str | None = None


class MemoryEmbeddingBackfillJob(BaseModel):
    embedding_model_id: str = Field(min_length=1, max_length=200)
    limit: int = Field(default=100, ge=1, le=1000)


class MemoryEmbeddingRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    memory_id: UUID
    embedding_model_id: str
    dimensions: int
    created_at: datetime


class MemoryCandidateExtractRequest(BaseModel):
    context: ContextEnvelope
    episode_id: UUID
    limit: int = Field(default=10, ge=1, le=50)


class MemoryCandidateListRequest(BaseModel):
    context: ContextEnvelope
    status: Literal["pending", "approved", "rejected"] | None = None
    limit: int = Field(default=100, ge=1, le=500)


class MemoryCandidateDecisionRequest(BaseModel):
    context: ContextEnvelope
    reason: str | None = Field(default=None, max_length=1000)


class MemoryCandidateRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    episode_id: UUID | None
    status: str
    owner_person_id: UUID | None
    family_id: UUID | None
    platform: Platform | None
    memory_type: MemoryType
    visibility: Visibility
    source: SourceKind
    domain: str | None
    context_id: str | None
    project_ref: str | None
    content: str
    confidence: float
    importance: float
    sensitivity: int
    reason: str | None
    metadata_json: dict
    approved_memory_id: UUID | None
    created_at: datetime
    updated_at: datetime
    resolved_at: datetime | None


class MemoryConflictCreate(BaseModel):
    context: ContextEnvelope
    memory_id: UUID
    conflicts_with_memory_id: UUID
    reason: str | None = Field(default=None, max_length=1000)


class MemoryConflictResolve(BaseModel):
    context: ContextEnvelope
    status: Literal["resolved", "dismissed"]
    resolution_action: Literal["none", "mark_contested", "deprecate", "invalidate", "supersede"] = (
        "none"
    )
    target_memory_id: UUID | None = None
    replacement_memory_id: UUID | None = None
    reason: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def validate_resolution_action(self):
        if self.resolution_action == "none":
            if self.target_memory_id is not None or self.replacement_memory_id is not None:
                msg = "memory ids require a resolution_action"
                raise ValueError(msg)
            return self
        if self.status != "resolved":
            msg = "resolution_action requires status resolved"
            raise ValueError(msg)
        if self.target_memory_id is None:
            msg = "target_memory_id is required for resolution_action"
            raise ValueError(msg)
        if self.resolution_action == "supersede" and self.replacement_memory_id is None:
            msg = "replacement_memory_id is required for supersede"
            raise ValueError(msg)
        if self.resolution_action != "supersede" and self.replacement_memory_id is not None:
            msg = "replacement_memory_id is only valid for supersede"
            raise ValueError(msg)
        return self


class MemoryConflictListRequest(BaseModel):
    context: ContextEnvelope
    status: str | None = Field(default=None, max_length=80)


class MemoryConflictRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    memory_id: UUID
    conflicts_with_memory_id: UUID
    status: str
    reason: str | None
    created_at: datetime
    resolved_at: datetime | None


class MemoryJobCreate(BaseModel):
    job_type: str = Field(min_length=1, max_length=120)
    payload: dict = Field(default_factory=dict)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=512)
    run_after: datetime | None = None


class MemoryExpireDueJob(BaseModel):
    limit: int = Field(default=100, ge=1, le=1000)


class BeliefCatchupJob(BaseModel):
    limit: int = Field(default=100, ge=1, le=1000)


class ReconciliationDetectJob(BaseModel):
    limit: int = Field(default=100, ge=1, le=1000)


class ReflectRefreshJob(BaseModel):
    limit: int = Field(default=100, ge=1, le=1000)


class MentalModelPinRequest(BaseModel):
    context: ContextEnvelope


class MentalModelListRequest(BaseModel):
    context: ContextEnvelope
    limit: int = Field(default=100, ge=1, le=500)


class MemoryJobClaimRequest(BaseModel):
    worker_id: str = Field(min_length=1, max_length=200)
    job_types: list[str] | None = Field(default=None, max_length=20)
    lease_seconds: int = Field(default=300, ge=1, le=86400)


class MemoryJobCompleteRequest(BaseModel):
    worker_id: str = Field(min_length=1, max_length=200)
    lease_token: int | None = Field(default=None, ge=0)


class MemoryJobFailRequest(BaseModel):
    worker_id: str = Field(min_length=1, max_length=200)
    reason: str | None = Field(default=None, max_length=1000)
    requeue: bool = False
    retry_after_seconds: int = Field(default=60, ge=0, le=86400)
    lease_token: int | None = Field(default=None, ge=0)


class MemoryJobRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    job_type: str
    status: str
    idempotency_key: str | None
    payload_json: dict
    attempts: int
    lease_epoch: int
    run_after: datetime
    locked_at: datetime | None
    locked_by: str | None
    created_at: datetime
    updated_at: datetime


class MemoryAuditLogListRequest(BaseModel):
    action: str | None = Field(default=None, max_length=80)
    memory_id: UUID | None = None
    limit: int = Field(default=100, ge=1, le=500)


class MemoryAuditLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    action: str
    memory_id: UUID | None
    actor_person_id: UUID | None
    caller_agent: str
    surface_context: str
    context_id: str | None
    reason: str | None
    metadata_json: dict
    created_at: datetime


class MemoryEntityCreate(BaseModel):
    context: ContextEnvelope
    entity_type: str = Field(min_length=1, max_length=120)
    canonical_name: str = Field(min_length=1, max_length=512)
    family_id: UUID | None = None
    aliases: list[str] = Field(default_factory=list, max_length=50)
    metadata: dict = Field(default_factory=dict)


class MemoryEntitySearchRequest(BaseModel):
    context: ContextEnvelope
    query: str | None = Field(default=None, max_length=512)
    entity_type: str | None = Field(default=None, max_length=120)
    family_id: UUID | None = None
    limit: int = Field(default=20, ge=1, le=100)


class MemoryEntityRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    entity_type: str
    canonical_name: str
    family_id: UUID | None
    aliases_json: list
    metadata_json: dict
    created_at: datetime
    updated_at: datetime


class MemoryEntityMentionCreate(BaseModel):
    context: ContextEnvelope
    entity_id: UUID
    memory_id: UUID
    source_text: str | None = Field(default=None, max_length=1000)


class MemoryEntityMentionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    entity_id: UUID
    memory_id: UUID
    source_text: str | None
    created_at: datetime


class MemoryRelationshipCreate(BaseModel):
    context: ContextEnvelope
    subject_entity_id: UUID
    predicate: str = Field(min_length=1, max_length=200)
    object_entity_id: UUID | None = None
    object_value: str | None = Field(default=None, max_length=2000)
    source_memory_id: UUID | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    metadata: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_object(self):
        if (self.object_entity_id is None) == (self.object_value is None):
            msg = "exactly one of object_entity_id or object_value is required"
            raise ValueError(msg)
        return self


class MemoryRelationshipSearchRequest(BaseModel):
    context: ContextEnvelope
    entity_id: UUID | None = None
    predicate: str | None = Field(default=None, max_length=200)
    limit: int = Field(default=50, ge=1, le=200)


class MemoryRelationshipRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    subject_entity_id: UUID
    predicate: str
    object_entity_id: UUID | None
    object_value: str | None
    source_memory_id: UUID | None
    confidence: float
    valid_from: datetime | None
    valid_until: datetime | None
    metadata_json: dict
    created_at: datetime
    updated_at: datetime


class RememberRequest(BaseModel):
    context: ContextEnvelope
    memory: MemoryCreate


class RememberResponse(BaseModel):
    memory: MemoryRead


class SearchRequest(BaseModel):
    context: ContextEnvelope
    query: str | None = Field(default=None, max_length=2000)
    embedding_model_id: str | None = Field(default=None, min_length=1, max_length=200)
    query_embedding: list[float] | None = Field(default=None, min_length=1, max_length=4096)
    graph_entity_ids: list[UUID] | None = Field(default=None, max_length=20)
    graph_query: str | None = Field(default=None, max_length=512)
    graph_entity_type: str | None = Field(default=None, max_length=120)
    graph_depth: int = Field(default=1, ge=0, le=2)
    memory_types: list[MemoryType] | None = None
    limit: int = Field(default=8, ge=1, le=50)

    @model_validator(mode="after")
    def validate_embedding_query(self):
        if (self.embedding_model_id is None) != (self.query_embedding is None):
            msg = "embedding_model_id and query_embedding must be provided together"
            raise ValueError(msg)
        return self


class SearchResponse(BaseModel):
    memories: list[MemoryRead]


class CompiledBlockUpsert(BaseModel):
    block_scope: Visibility
    content: str = Field(min_length=1, max_length=12000)
    owner_person_id: UUID | None = None
    family_id: UUID | None = None
    platform: Platform | None = None
    context_id: str | None = Field(default=None, max_length=512)
    project_ref: str | None = Field(default=None, max_length=512)
    source_version: int = Field(default=1, ge=1)
    token_estimate: int | None = Field(default=None, ge=0)


class CompiledBlockUpsertRequest(BaseModel):
    context: ContextEnvelope
    block: CompiledBlockUpsert


class CompiledBlockRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    block_scope: Visibility
    owner_person_id: UUID | None
    family_id: UUID | None
    platform: Platform | None
    context_id: str | None
    project_ref: str | None
    content: str
    source_version: int
    token_estimate: int
    invalidated_at: datetime | None
    created_at: datetime
    updated_at: datetime


class SentimentBeliefRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    subject_person_id: UUID
    object: str
    aspect: str | None
    visibility: Visibility
    owner_person_id: UUID | None
    family_id: UUID | None
    platform: str | None
    context_id: str | None
    project_ref: str | None
    conf_pos: float
    conf_neg: float
    conf_neu: float
    weight: float
    entropy: float
    object_type: str
    summary: str
    reason: str
    state: BeliefState
    created_at: datetime
    updated_at: datetime


class PromptPacketRequest(BaseModel):
    context: ContextEnvelope
    query: str | None = Field(default=None, max_length=2000)
    graph_entity_ids: list[UUID] | None = Field(default=None, max_length=20)
    graph_query: str | None = Field(default=None, max_length=512)
    graph_entity_type: str | None = Field(default=None, max_length=120)
    graph_depth: int = Field(default=1, ge=0, le=2)
    memory_limit: int = Field(default=6, ge=0, le=20)
    block_limit: int = Field(default=4, ge=0, le=20)
    token_budget: int = Field(default=3000, ge=100, le=12000)
    belief_limit: int = Field(default=5, ge=0, le=50)


class PromptPacketResponse(BaseModel):
    blocks: list[CompiledBlockRead]
    memories: list[MemoryRead]
    beliefs: list[SentimentBeliefRead] = []
    token_estimate: int


class MemoryAccessPolicyCreate(BaseModel):
    subject_agent: CallerAgent | str = "any"
    actor_person_id: UUID | None = None
    context_type: SurfaceContext | str = "any"
    memory_scope: Visibility | str = "any"
    memory_type: MemoryType | str = "any"
    sensitivity_max: int | None = Field(default=None, ge=0, le=5)
    decision: PolicyDecision
    expires_at: datetime | None = None
    created_by_admin: str | None = Field(default=None, max_length=200)
    reason: str | None = Field(default=None, max_length=1000)


class MemoryAccessPolicyRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    subject_agent: str
    actor_person_id: UUID | None
    context_type: str
    memory_scope: str
    memory_type: str
    sensitivity_max: int | None
    decision: PolicyDecision
    expires_at: datetime | None
    created_by_admin: str | None
    reason: str | None
    created_at: datetime


class TemporaryAccessGrantCreate(BaseModel):
    subject_agent: CallerAgent
    actor_person_id: UUID | None = None
    memory_scope: Visibility
    memory_type: MemoryType | str = "any"
    context_id: str | None = Field(default=None, max_length=512)
    purpose: Purpose | str = "any"
    expires_at: datetime
    grantor_person_id: UUID | None = None
    reason: str | None = Field(default=None, max_length=1000)


class TemporaryAccessGrantRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    subject_agent: str
    actor_person_id: UUID | None
    memory_scope: str
    memory_type: str
    context_id: str | None
    purpose: str
    expires_at: datetime
    grantor_person_id: UUID | None
    reason: str | None
    created_at: datetime


class BeliefCandidateCreateRequest(BaseModel):
    context: ContextEnvelope
    subject_person_id: UUID
    object: str = Field(min_length=1, max_length=512)
    aspect: str | None = Field(default=None, max_length=512)
    source_memory_id: UUID
    polarity: str = Field(min_length=1, max_length=40)
    weight: float = Field(default=1.0, ge=0.0, le=10.0)
    summary: str = Field(default="", max_length=2000)
    reason: str = Field(default="", max_length=2000)
    object_type: str = "thing"


class BeliefCandidateListRequest(BaseModel):
    context: ContextEnvelope
    status: Literal["pending", "approved", "rejected"] | None = None
    limit: int = Field(default=100, ge=1, le=500)


class BeliefCandidateDecisionRequest(BaseModel):
    context: ContextEnvelope
    reason: str | None = Field(default=None, max_length=1000)


class SentimentBeliefCandidateRead(BaseModel):
    """Read model for sentiment-belief candidates (ORM→JSON)."""
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    subject_person_id: UUID
    object: str
    aspect: str | None
    source_memory_id: UUID
    polarity: str
    weight: float
    visibility: Visibility
    owner_person_id: UUID | None
    family_id: UUID | None
    platform: Platform | None
    context_id: str | None
    project_ref: str | None
    object_type: str
    summary: str
    reason: str
    status: str
    approved_belief_id: UUID | None
    resolved_at: datetime | None
    created_at: datetime
    updated_at: datetime


class BeliefCandidateRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    subject_person_id: UUID
    object: str
    aspect: str | None
    source_memory_id: UUID
    polarity: str
    weight: float
    visibility: Visibility
    owner_person_id: UUID | None
    family_id: UUID | None
    platform: Platform | None
    context_id: str | None
    project_ref: str | None
    summary: str
    reason: str
    status: str
    approved_belief_id: UUID | None
    resolved_at: datetime | None
    created_at: datetime
    updated_at: datetime


class ForgetRequest(BaseModel):
    context: ContextEnvelope
    reason: str = Field(min_length=1, max_length=1000)


class ForgetResponse(BaseModel):
    id: UUID
    status: MemoryStatus


class ResolveIdentityResponse(BaseModel):
    person: PersonRead | None


class PersonaMoodReinforce(BaseModel):
    context: ContextEnvelope
    source_memory_id: UUID
    valence_delta: float = Field(ge=-2.0, le=2.0)
    baseline: float = Field(default=0.0, ge=-1.0, le=1.0)


class PersonaMoodRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    persona: str
    subject_person_id: UUID | None
    visibility: Visibility
    owner_person_id: UUID | None
    family_id: UUID | None
    context_id: str | None
    project_ref: str | None
    platform: str | None
    surface_context: str | None
    valence: float
    arousal: float | None
    dominance: float | None
    baseline: float
    version: int
    last_updated_at: datetime
    created_at: datetime
    updated_at: datetime


class SalienceSurfaceRequest(BaseModel):
    context: ContextEnvelope
    limit: int = Field(default=5, ge=1, le=50)
    unresolved_only: bool = False


class ReflectWorkItem(BaseModel):
    visibility: Visibility
    owner_person_id: UUID | None = None
    family_id: UUID | None = None
    platform: str | None = None
    context_id: str | None = None
    project_ref: str | None = None


class BeliefListRequest(BaseModel):
    context: ContextEnvelope
    subject_person_id: UUID | None = None
    object: str | None = Field(default=None, max_length=512)
    aspect: str | None = Field(default=None, max_length=512)
    limit: int = Field(default=20, ge=1, le=500)
    as_of: datetime | None = None
