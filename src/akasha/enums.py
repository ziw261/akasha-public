from enum import StrEnum


class CallerAgent(StrEnum):
    HERMES = "hermes"
    CLAUDE = "claude"
    CODEX = "codex"
    FUTURE_WEIXIN = "future_weixin"
    OTHER = "other"


class Persona(StrEnum):
    NANAMI = "nanami"
    CLAUDE_WORKER = "claude_worker"
    CODEX_WORKER = "codex_worker"
    OTHER = "other"


class Platform(StrEnum):
    DISCORD = "discord"
    CLI = "cli"
    WEIXIN = "weixin"
    OBSIDIAN = "obsidian"
    OTHER = "other"


class SurfaceContext(StrEnum):
    DISCORD_DM = "discord_dm"
    FAMILY_CHANNEL = "family_channel"
    PRIVATE_CLI = "private_cli"
    REPO_CLI = "repo_cli"
    GROUP_CHAT = "group_chat"
    OTHER = "other"


class Purpose(StrEnum):
    CHAT = "chat"
    CODING = "coding"
    OPS = "ops"
    NOTE = "note"
    CALENDAR = "calendar"
    TRAVEL_PLANNING = "travel_planning"
    OTHER = "other"


class MemoryType(StrEnum):
    IDENTITY = "identity"
    PREFERENCE = "preference"
    RELATIONSHIP = "relationship"
    SEMANTIC_FACT = "semantic_fact"
    EPISODIC_EVENT = "episodic_event"
    PROCEDURAL_RULE = "procedural_rule"
    PROJECT_MEMORY = "project_memory"
    COMMITMENT = "commitment"
    POLICY_GRANT = "policy_grant"


class MemoryStatus(StrEnum):
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    CONTESTED = "contested"
    INVALIDATED = "invalidated"
    EXPIRED = "expired"
    DELETED = "deleted"


class Visibility(StrEnum):
    PRIVATE_TO_PERSON = "private_to_person"
    VISIBLE_TO_FAMILY = "visible_to_family"
    VISIBLE_IN_CHANNEL = "visible_in_channel"
    PROJECT_SCOPED = "project_scoped"
    VISIBLE_TO_AGENT_ONLY = "visible_to_agent_only"
    OPERATIONAL = "operational"


class SourceKind(StrEnum):
    ASSERTED = "asserted"
    OBSERVED = "observed"
    INFERRED = "inferred"
    LEARNED_FROM_OUTCOME = "learned_from_outcome"


class AuditAction(StrEnum):
    MEMORY_CREATED = "memory_created"
    MEMORY_RECALLED = "memory_recalled"
    MEMORY_FORGOTTEN = "memory_forgotten"
    MEMORY_EXPIRED = "memory_expired"
    MEMORY_RECONCILED = "memory_reconciled"
    READ_DENIED = "read_denied"
    READ_ALLOWED = "read_allowed"
    BELIEF_CANDIDATE_CREATED = "belief_candidate_created"
    BELIEF_CANDIDATE_APPROVED = "belief_candidate_approved"
    BELIEF_CANDIDATE_AUTO_APPROVED = "belief_candidate_auto_approved"
    BELIEF_CANDIDATE_REJECTED = "belief_candidate_rejected"
    BELIEF_EVIDENCE_INVALIDATED = "belief_evidence_invalidated"
    BELIEF_EVIDENCE_CLOSED = "belief_evidence_closed"
    BELIEF_CATCHUP_RECOMPUTED = "belief_catchup_recomputed"


class BeliefApprovalPolicy(StrEnum):
    AUTO = "auto"
    NON_PRIVATE_AUTO = "non_private_auto"
    MANUAL = "manual"


class PolicyDecision(StrEnum):
    ALLOW = "allow"
    DENY = "deny"


class BeliefState(StrEnum):
    ACTIVE = "active"
    STALE = "stale"
    BELOW_THRESHOLD = "below_threshold"
    SUPERSEDED = "superseded"


class Polarity(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class ObjectType(StrEnum):
    THING = "thing"
    PERSON = "person"
    PERSON_PROXY = "person_proxy"
    UNCERTAIN = "uncertain"


class ValidTimeBasis(StrEnum):
    SOURCE_MEMORY_EVENT_DATE = "source_memory_event_date"
    SOURCE_MEMORY_CREATED_AT = "source_memory_created_at"
    INFERRED = "inferred"
