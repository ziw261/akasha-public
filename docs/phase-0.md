# Phase 0 Scope

Phase 0 builds the durable foundation for explicit memory without enabling
automatic extraction.

Included:

- canonical persons and platform identities
- conversation context records
- explicit memory writes
- soft delete through `status = deleted`
- audit rows for writes, recalls, forgets, and denied access
- bounded text search after eligibility filtering
- optional stored-vector ranking after eligibility and policy filtering
- entity and relationship graph recall after eligibility and policy filtering
- durable internal job queue for trusted local workers
- built-in workers for compiled prompt-block upserts, embedding ingestion,
  embedding generation, candidate extraction, and due memory expiry
- reviewable memory candidate extraction from source episodes
- explicit conflict reconciliation actions for contested, deprecated,
  invalidated, and superseded memories

Design direction:

- Akasha should not become a vector-only memory system. The current direction is
  hybrid retrieval: apply hard visibility and temporal filters first, then use
  relationship graph expansion, lexical recall, optional stored-vector ranking,
  and later reranking to build prompt packets.
- Relationship graph recall is a first-class path for identity, relationships,
  provenance, contradictions, and temporal facts. Vector search is a supporting
  signal for fuzzy semantic recall, not the source of truth for long-term memory.

Excluded until later phases:

- rich or LLM-backed candidate extraction
- embedding generation in the foreground request path
- automated conflict resolution without explicit adapter approval
- HNSW or other approximate vector indexes
- real family seed data in the repository

Privacy regression cases:

- a private DM memory is not eligible in a family channel
- a family-channel memory is eligible in that family context
- a channel-scoped memory requires the same channel ID
- a project-scoped memory requires the repo context
- unknown identities do not receive private personal memory
- forget/delete marks the memory deleted before future search

Trust boundary:

- Phase 0 treats `actor_person_id`, `family_id`, caller agent, and context IDs as
  assertions from a trusted local adapter such as Hermes or a private CLI
  wrapper.
- Akasha enforces policy against the envelope it receives. If
  `AKASHA_STRICT_CONTEXT_VALIDATION=true`, it first verifies registered platform
  identities and conversation contexts against the asserted person/family.
- `AKASHA_API_KEY_BINDINGS` can bind configured API keys to expected
  `caller_agent` values; richer adapter identities are still future work.
- Do not expose the HTTP service directly to untrusted networks or clients.
- Set `AKASHA_API_KEY` for a single shared local key, or `AKASHA_API_KEYS` for
  comma-separated per-adapter or rotated keys, when multiple local clients can
  reach the service.
