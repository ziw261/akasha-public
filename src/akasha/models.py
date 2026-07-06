from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import UserDefinedType

from akasha.db import Base
from akasha.enums import (
    AuditAction,
    BeliefState,
    MemoryStatus,
    MemoryType,
    Polarity,
    PolicyDecision,
    SourceKind,
    Visibility,
)


class Vector(UserDefinedType):
    cache_ok = True

    def get_col_spec(self, **_kw) -> str:
        return "vector"

    def bind_processor(self, _dialect):
        def process(value):
            if value is None:
                return None
            return "[" + ",".join(str(float(item)) for item in value) + "]"

        return process

    def result_processor(self, _dialect, _coltype):
        def process(value):
            if value is None:
                return None
            if isinstance(value, str):
                return [float(item) for item in value.strip("[]").split(",") if item]
            return value

        return process


def now_utc() -> datetime:
    return datetime.now(UTC)


class Family(Base):
    __tablename__ = "families"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    display_name: Mapped[str] = mapped_column(String(200), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now_utc, onupdate=now_utc
    )


class Person(Base):
    __tablename__ = "persons"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    family_id: Mapped[UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("families.id"))
    display_name: Mapped[str] = mapped_column(String(200), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now_utc, onupdate=now_utc
    )

    identities: Mapped[list["PersonIdentity"]] = relationship(back_populates="person")


class PersonIdentity(Base):
    __tablename__ = "person_identities"
    __table_args__ = (
        UniqueConstraint("platform", "platform_user_id", name="uq_person_identity_platform_user"),
    )

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    person_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id", ondelete="CASCADE"), nullable=False
    )
    platform: Mapped[str] = mapped_column(String(80), nullable=False)
    platform_user_id: Mapped[str] = mapped_column(String(512), nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)

    person: Mapped[Person] = relationship(back_populates="identities")


class ConversationContext(Base):
    __tablename__ = "conversation_contexts"
    __table_args__ = (
        UniqueConstraint("platform", "context_id", name="uq_conversation_context_platform_id"),
    )

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    platform: Mapped[str] = mapped_column(String(80), nullable=False)
    context_id: Mapped[str] = mapped_column(String(512), nullable=False)
    context_type: Mapped[str] = mapped_column(String(80), nullable=False)
    family_id: Mapped[UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("families.id"))
    display_name: Mapped[str | None] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class Episode(Base):
    __tablename__ = "episodes"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    actor_person_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id")
    )
    platform: Mapped[str] = mapped_column(String(80), nullable=False)
    context_id: Mapped[str | None] = mapped_column(String(512))
    source_ref: Mapped[str | None] = mapped_column(String(512))
    content: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Memory(Base):
    __tablename__ = "memories"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    owner_person_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id")
    )
    family_id: Mapped[UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("families.id"))
    platform: Mapped[str | None] = mapped_column(String(80))
    memory_type: Mapped[MemoryType] = mapped_column(String(80), nullable=False)
    status: Mapped[MemoryStatus] = mapped_column(String(80), default=MemoryStatus.ACTIVE)
    visibility: Mapped[Visibility] = mapped_column(String(80), nullable=False)
    source: Mapped[SourceKind] = mapped_column(String(80), nullable=False)
    domain: Mapped[str | None] = mapped_column(String(80))
    context_id: Mapped[str | None] = mapped_column(String(512))
    project_ref: Mapped[str | None] = mapped_column(String(512))
    content: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    importance: Mapped[float] = mapped_column(Float, default=0.5)
    sensitivity: Mapped[int] = mapped_column(Integer, default=1)
    event_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    valid_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    valid_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_recalled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    access_count: Mapped[int] = mapped_column(Integer, default=0)
    reinforcement_count: Mapped[int] = mapped_column(Integer, default=0)
    valence: Mapped[float | None] = mapped_column(Float)
    arousal: Mapped[float | None] = mapped_column(Float)
    dominance: Mapped[float | None] = mapped_column(Float)
    salience_weight: Mapped[float] = mapped_column(Float, default=0.0)
    unresolved: Mapped[bool] = mapped_column(Boolean, default=False)
    last_reinforced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    supersedes_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memories.id")
    )
    superseded_by_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memories.id")
    )
    derived_from_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memories.id")
    )
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now_utc, onupdate=now_utc
    )


class MemorySource(Base):
    __tablename__ = "memory_sources"
    __table_args__ = (UniqueConstraint("memory_id", "episode_id", name="uq_memory_source_pair"),)

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    memory_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memories.id", ondelete="CASCADE"), nullable=False
    )
    episode_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("episodes.id", ondelete="CASCADE"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class MemoryEmbedding(Base):
    __tablename__ = "memory_embeddings"
    __table_args__ = (
        UniqueConstraint(
            "memory_id",
            "embedding_model_id",
            name="uq_memory_embeddings_memory_model",
        ),
    )

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    memory_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memories.id", ondelete="CASCADE"), nullable=False
    )
    embedding_model_id: Mapped[str] = mapped_column(String(200), nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(Vector())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)

    @property
    def dimensions(self) -> int:
        return len(self.embedding or [])


class MemoryCandidate(Base):
    __tablename__ = "memory_candidates"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    episode_id: Mapped[UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("episodes.id"))
    status: Mapped[str] = mapped_column(String(40), default="pending")
    owner_person_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id")
    )
    family_id: Mapped[UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("families.id"))
    platform: Mapped[str | None] = mapped_column(String(80))
    memory_type: Mapped[MemoryType] = mapped_column(String(80), nullable=False)
    visibility: Mapped[Visibility] = mapped_column(String(80), nullable=False)
    source: Mapped[SourceKind] = mapped_column(String(80), default=SourceKind.INFERRED)
    domain: Mapped[str | None] = mapped_column(String(80))
    context_id: Mapped[str | None] = mapped_column(String(512))
    project_ref: Mapped[str | None] = mapped_column(String(512))
    content: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    importance: Mapped[float] = mapped_column(Float, default=0.5)
    sensitivity: Mapped[int] = mapped_column(Integer, default=1)
    reason: Mapped[str | None] = mapped_column(Text)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    approved_memory_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memories.id")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now_utc, onupdate=now_utc
    )
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class MemoryAccessPolicy(Base):
    __tablename__ = "memory_access_policies"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    subject_agent: Mapped[str] = mapped_column(String(80), default="any")
    actor_person_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id")
    )
    context_type: Mapped[str] = mapped_column(String(80), default="any")
    memory_scope: Mapped[str] = mapped_column(String(80), default="any")
    memory_type: Mapped[str] = mapped_column(String(80), default="any")
    sensitivity_max: Mapped[int | None] = mapped_column(Integer)
    decision: Mapped[PolicyDecision] = mapped_column(String(20), nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by_admin: Mapped[str | None] = mapped_column(String(200))
    reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class TemporaryAccessGrant(Base):
    __tablename__ = "temporary_access_grants"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    subject_agent: Mapped[str] = mapped_column(String(80), nullable=False)
    actor_person_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id")
    )
    memory_scope: Mapped[str] = mapped_column(String(80), nullable=False)
    memory_type: Mapped[str] = mapped_column(String(80), default="any")
    context_id: Mapped[str | None] = mapped_column(String(512))
    purpose: Mapped[str] = mapped_column(String(80), default="any")
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    grantor_person_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id")
    )
    reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class MemoryConflict(Base):
    __tablename__ = "memory_conflicts"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    memory_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memories.id", ondelete="CASCADE"), nullable=False
    )
    conflicts_with_memory_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memories.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(80), default="open")
    reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


Index(
    "ux_memory_conflicts_open_unordered_pair",
    func.least(MemoryConflict.memory_id, MemoryConflict.conflicts_with_memory_id),
    func.greatest(MemoryConflict.memory_id, MemoryConflict.conflicts_with_memory_id),
    unique=True,
    postgresql_where=text("status = 'open'"),
)


class MemoryEntity(Base):
    __tablename__ = "memory_entities"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    entity_type: Mapped[str] = mapped_column(String(120), nullable=False)
    canonical_name: Mapped[str] = mapped_column(String(512), nullable=False)
    family_id: Mapped[UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("families.id"))
    aliases_json: Mapped[list] = mapped_column(JSON, default=list)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now_utc, onupdate=now_utc
    )


Index(
    "ux_memory_entities_identity",
    MemoryEntity.entity_type,
    func.lower(MemoryEntity.canonical_name),
    MemoryEntity.family_id,
    unique=True,
    postgresql_nulls_not_distinct=True,
)
Index("ix_memory_entities_family_type", MemoryEntity.family_id, MemoryEntity.entity_type)


class MemoryEntityMention(Base):
    __tablename__ = "memory_entity_mentions"
    __table_args__ = (
        UniqueConstraint("entity_id", "memory_id", name="uq_memory_entity_mention"),
    )

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    entity_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memory_entities.id", ondelete="CASCADE"), nullable=False
    )
    memory_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memories.id", ondelete="CASCADE"), nullable=False
    )
    source_text: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class MemoryRelationship(Base):
    __tablename__ = "memory_relationships"
    __table_args__ = (
        CheckConstraint(
            "(object_entity_id IS NOT NULL) <> (object_value IS NOT NULL)",
            name="ck_memory_relationships_object",
        ),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1",
            name="ck_memory_relationships_confidence",
        ),
        Index("ix_memory_relationships_subject", "subject_entity_id", "predicate"),
        Index("ix_memory_relationships_object", "object_entity_id", "predicate"),
        Index("ix_memory_relationships_source_memory", "source_memory_id"),
    )

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    subject_entity_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memory_entities.id", ondelete="CASCADE"), nullable=False
    )
    predicate: Mapped[str] = mapped_column(String(200), nullable=False)
    object_entity_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memory_entities.id", ondelete="CASCADE")
    )
    object_value: Mapped[str | None] = mapped_column(Text)
    source_memory_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memories.id", ondelete="SET NULL")
    )
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    valid_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    valid_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now_utc, onupdate=now_utc
    )


class CompiledBlock(Base):
    __tablename__ = "compiled_blocks"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    block_scope: Mapped[Visibility] = mapped_column(String(80), nullable=False)
    owner_person_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id")
    )
    family_id: Mapped[UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("families.id"))
    platform: Mapped[str | None] = mapped_column(String(80))
    context_id: Mapped[str | None] = mapped_column(String(512))
    project_ref: Mapped[str | None] = mapped_column(String(512))
    content: Mapped[str] = mapped_column(Text, nullable=False)
    source_version: Mapped[int] = mapped_column(Integer, default=1)
    token_estimate: Mapped[int] = mapped_column(Integer, default=0)
    invalidated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now_utc, onupdate=now_utc
    )


class MemoryJob(Base):
    __tablename__ = "memory_jobs"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    job_type: Mapped[str] = mapped_column(String(120), nullable=False)
    status: Mapped[str] = mapped_column(String(80), default="queued")
    idempotency_key: Mapped[str | None] = mapped_column(String(512), unique=True)
    payload_json: Mapped[dict] = mapped_column(JSON, default=dict)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    lease_epoch: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    run_after: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    locked_by: Mapped[str | None] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now_utc, onupdate=now_utc
    )


class PersonaMood(Base):
    __tablename__ = "persona_mood"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    persona: Mapped[str] = mapped_column(String(80), nullable=False)
    subject_person_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id")
    )
    visibility: Mapped[Visibility] = mapped_column(String(80), nullable=False)
    owner_person_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id")
    )
    family_id: Mapped[UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("families.id"))
    context_id: Mapped[str | None] = mapped_column(String(512))
    project_ref: Mapped[str | None] = mapped_column(String(512))
    platform: Mapped[str | None] = mapped_column(String(80))
    surface_context: Mapped[str | None] = mapped_column(String(80))
    valence: Mapped[float] = mapped_column(Float, default=0.0)
    arousal: Mapped[float | None] = mapped_column(Float)
    dominance: Mapped[float | None] = mapped_column(Float)
    baseline: Mapped[float] = mapped_column(Float, default=0.0)
    last_updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    version: Mapped[int] = mapped_column(Integer, default=1)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now_utc, onupdate=now_utc
    )


Index(
    "ux_persona_mood_scope",
    PersonaMood.persona,
    PersonaMood.subject_person_id,
    PersonaMood.visibility,
    PersonaMood.owner_person_id,
    PersonaMood.family_id,
    PersonaMood.context_id,
    PersonaMood.project_ref,
    PersonaMood.platform,
    unique=True,
    postgresql_nulls_not_distinct=True,
)
Index("ix_persona_mood_lookup", PersonaMood.persona, PersonaMood.visibility)


class PersonaMoodEvidence(Base):
    __tablename__ = "persona_mood_evidence"
    __table_args__ = (
        Index("ix_persona_mood_evidence_mood", "persona_mood_id"),
        Index("ix_persona_mood_evidence_source", "source_memory_id"),
    )

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    persona_mood_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("persona_mood.id", ondelete="CASCADE"),
        nullable=False,
    )
    source_memory_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("memories.id", ondelete="CASCADE"),
        nullable=False,
    )
    valence_delta: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class HindsightSync(Base):
    __tablename__ = "hindsight_sync"

    memory_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memories.id", ondelete="CASCADE"), primary_key=True
    )
    bank_id: Mapped[str] = mapped_column(String, nullable=False)
    doc_id: Mapped[str] = mapped_column(String, nullable=False)
    content_hash: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, default="synced")
    synced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now_utc, onupdate=now_utc
    )


class SentimentBelief(Base):
    __tablename__ = "sentiment_belief"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    subject_person_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id", ondelete="CASCADE"), nullable=False
    )
    object: Mapped[str] = mapped_column(String, nullable=False)
    aspect: Mapped[str | None] = mapped_column(String)
    visibility: Mapped[Visibility] = mapped_column(String(80), nullable=False)
    owner_person_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id")
    )
    family_id: Mapped[UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("families.id"))
    platform: Mapped[str | None] = mapped_column(String(80))
    context_id: Mapped[str | None] = mapped_column(String(512))
    project_ref: Mapped[str | None] = mapped_column(String(512))
    conf_pos: Mapped[float] = mapped_column(Float, default=0.0)
    conf_neg: Mapped[float] = mapped_column(Float, default=0.0)
    conf_neu: Mapped[float] = mapped_column(Float, default=1.0)
    weight: Mapped[float] = mapped_column(Float, default=0.0)
    entropy: Mapped[float] = mapped_column(Float, default=0.0)
    object_type: Mapped[str] = mapped_column(String(40), default="thing")
    summary: Mapped[str] = mapped_column(Text, default="")
    reason: Mapped[str] = mapped_column(Text, default="")
    state: Mapped[BeliefState] = mapped_column(String(40), default=BeliefState.ACTIVE)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now_utc, onupdate=now_utc
    )


Index(
    "ux_sentiment_belief_scope",
    SentimentBelief.subject_person_id,
    SentimentBelief.object,
    SentimentBelief.aspect,
    SentimentBelief.visibility,
    SentimentBelief.owner_person_id,
    SentimentBelief.family_id,
    SentimentBelief.platform,
    SentimentBelief.context_id,
    SentimentBelief.project_ref,
    unique=True,
    postgresql_nulls_not_distinct=True,
)
Index("ix_sentiment_belief_subject", SentimentBelief.subject_person_id, SentimentBelief.visibility)


class SentimentBeliefEvidence(Base):
    __tablename__ = "sentiment_belief_evidence"
    __table_args__ = (
        Index("ix_sentiment_belief_evidence_belief", "belief_id"),
        Index("ix_sentiment_belief_evidence_source", "source_memory_id"),
        UniqueConstraint(
            "belief_id", "source_memory_id", "polarity",
            name="ux_sentiment_belief_evidence_unique",
        ),
    )

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    belief_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("sentiment_belief.id", ondelete="CASCADE"),
        nullable=False,
    )
    source_memory_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("memories.id", ondelete="CASCADE"),
        nullable=False,
    )
    polarity: Mapped[Polarity] = mapped_column(String(40), nullable=False)
    weight: Mapped[float] = mapped_column(Float, default=1.0)
    valid_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    valid_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    valid_time_basis: Mapped[str | None] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class SentimentBeliefCandidate(Base):
    __tablename__ = "sentiment_belief_candidate"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    subject_person_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id", ondelete="CASCADE"), nullable=False
    )
    object: Mapped[str] = mapped_column(String, nullable=False)
    aspect: Mapped[str | None] = mapped_column(String)
    source_memory_id: Mapped[UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("memories.id", ondelete="CASCADE"), nullable=False
    )
    polarity: Mapped[Polarity] = mapped_column(String(40), nullable=False)
    weight: Mapped[float] = mapped_column(Float, default=1.0)
    visibility: Mapped[Visibility] = mapped_column(String(80), nullable=False)
    owner_person_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id")
    )
    family_id: Mapped[UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("families.id"))
    platform: Mapped[str | None] = mapped_column(String(80))
    context_id: Mapped[str | None] = mapped_column(String(512))
    project_ref: Mapped[str | None] = mapped_column(String(512))
    object_type: Mapped[str] = mapped_column(String(40), default="thing")
    summary: Mapped[str] = mapped_column(Text, default="")
    reason: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(40), default="pending")
    approved_belief_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("sentiment_belief.id")
    )
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now_utc, onupdate=now_utc
    )


# Partial unique expression index on the normalized candidate key (Build #3).
# Mirrors the SQL migration 0011 exactly — same name, same expression, same partial.
Index(
    "ux_sentiment_belief_candidate_norm",
    SentimentBeliefCandidate.subject_person_id,
    SentimentBeliefCandidate.source_memory_id,
    text("btrim(regexp_replace(lower(object), '\\s+', ' ', 'g'))"),
    text("COALESCE(btrim(regexp_replace(lower(aspect), '\\s+', ' ', 'g')), '')"),
    SentimentBeliefCandidate.polarity,
    unique=True,
    postgresql_where=text("status IN ('pending', 'approved')"),
)


class MemoryAuditLog(Base):
    __tablename__ = "memory_audit_log"

    id: Mapped[UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    action: Mapped[AuditAction] = mapped_column(String(80), nullable=False)
    memory_id: Mapped[UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("memories.id"))
    actor_person_id: Mapped[UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("persons.id")
    )
    caller_agent: Mapped[str] = mapped_column(String(80), nullable=False)
    surface_context: Mapped[str] = mapped_column(String(80), nullable=False)
    context_id: Mapped[str | None] = mapped_column(String(512))
    reason: Mapped[str | None] = mapped_column(Text)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
