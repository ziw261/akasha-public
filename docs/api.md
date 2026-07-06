# API Overview

Akasha exposes a local HTTP API intended for trusted adapters such as Hermes,
Codex, Claude, or a private CLI wrapper.

By default the API assumes trusted local adapters. Bind it to loopback and do
not expose it directly to untrusted clients. Set `AKASHA_API_KEY` or
comma-separated `AKASHA_API_KEYS` to require either
`Authorization: Bearer <key>` or `X-Akasha-Key: <key>` on all endpoints except
`/healthz` and `/readyz`. `AKASHA_API_KEYS` supports per-adapter keys and key
rotation while preserving the single-key `AKASHA_API_KEY` setting.

Set `AKASHA_STRICT_CONTEXT_VALIDATION=true` after adapters have registered
their platform identities and conversation contexts. In strict mode, memory API
requests that carry a context envelope must bind `platform_user_id` to the
claimed `actor_person_id`, and registered channel contexts must match the
claimed platform, surface context, and family before policy evaluation runs.
Set `AKASHA_API_KEY_BINDINGS` to comma-separated `key:caller_agent` pairs to
restrict specific API keys to matching `context.caller_agent` values on memory
API requests, for example `hermes-key:hermes,codex-key:codex`.

## Bootstrap

- `GET /healthz`
- `GET /readyz`
- `POST /v1/families`
- `GET /v1/families`
- `POST /v1/persons`
- `GET /v1/persons`
- `POST /v1/person-identities`
- `GET /v1/person-identities/resolve`
- `PUT /v1/conversation-contexts`
- `GET /v1/conversation-contexts`

## Access Policy

- `POST /v1/access-policies`
- `GET /v1/access-policies`
- `POST /v1/temporary-grants`
- `GET /v1/temporary-grants`
- `POST /v1/audit-log/list`
- `POST /v1/graph/entities`
- `POST /v1/graph/entities/search`
- `POST /v1/graph/mentions`
- `POST /v1/graph/relationships`
- `POST /v1/graph/relationships/search`
- `POST /v1/jobs`
- `POST /v1/jobs/claim`
- `POST /v1/jobs/{job_id}/complete`
- `POST /v1/jobs/{job_id}/fail`

Access policies are admin-managed allow/deny rules. Explicit denies are applied
after hard safety rules and before temporary grants or persistent allows.
Temporary grants are time-bound records for a specific caller/actor/scope.

Phase 0 grants and policies refine access inside the default eligibility model;
they do not bypass hard safety rules such as private personal memories in group
or family-visible contexts.

Jobs are an internal durable queue for trusted local workers. Claim uses
database row locking so multiple workers can safely compete for ready jobs.
The built-in `akasha work-once` worker handles `compiled_block.upsert` jobs
whose payload matches `PUT /v1/compiled-blocks`, `memory_embedding.upsert` jobs
whose payload matches `POST /v1/memory-embeddings`, `memory_candidates.extract`
jobs whose payload matches `POST /v1/memory-candidates/extract`,
`memory_embedding.generate` jobs with `context` and `memory_id`, plus
`memory.expire_due` jobs with optional payload `{"limit": 100}`. Expiry jobs
mark active memories whose `expires_at` is due as `expired`, write
`memory_expired` audit rows, and invalidate affected compiled blocks.
Running jobs can be reclaimed after the claim lease expires. `work-once` exits
non-zero for failed jobs and can requeue failures with `--requeue-failures`.
Use `akasha work` for a long-running worker loop, or `--max-jobs` for bounded
batch execution.

## Source Episodes

- `POST /v1/episodes`
- `GET /v1/episodes`

Episodes are provenance records. Phase 0 should store them only when they are
memory-relevant: explicit save, correction, source for a derived memory, or an
audit/debug event with an intentional retention policy.

## Memories

- `POST /v1/memories`
- `POST /v1/memories/search`
- `POST /v1/memory-embeddings`
- `POST /v1/memory-candidates/extract`
- `POST /v1/memory-candidates/list`
- `POST /v1/memory-candidates/{candidate_id}/approve`
- `POST /v1/memory-candidates/{candidate_id}/reject`
- `POST /v1/memory-embeddings/list`
- `POST /v1/memory-conflicts`
- `POST /v1/memory-conflicts/list`
- `POST /v1/memory-conflicts/{conflict_id}/resolve`
- `POST /v1/memories/{memory_id}/forget`
- `DELETE /v1/memories/{memory_id}`

`POST /v1/memories/search` applies SQL visibility filters before lexical,
graph, or vector ranking, then applies the Python policy check again before
returning records. If `query` is provided, Akasha ranks the already-eligible
candidates by exact phrase and token matches. If `embedding_model_id` and
`query_embedding` are provided, Akasha ranks the already-eligible candidates by
vector distance and excludes candidates without a matching stored embedding.

If `graph_entity_ids` or `graph_query` are provided, Akasha resolves visible
entities by ID, canonical name, or alias, then traverses entity mentions and
relationships. Graph recall narrows the already-eligible memory set; it does
not bypass memory visibility, temporal validity, or access policy checks.

Embedding responses expose vector dimensions but not raw vector values. Treat
embeddings as content-derived data and keep access checks tied to the source
memory. Conflict records track contradictory memory pairs without changing
recall behavior until an explicit resolution policy is applied.
Embedding generation runs in workers through the configured provider. The
offline `hash` provider is deterministic and useful for local testing; the
`openai_compatible` provider calls the configured embeddings endpoint with the
configured model and API key. Generated embeddings are stored under the
worker provider's configured model ID. Start `memory_embedding.generate` workers
only with an embedding provider configured; providerless workers skip generate
jobs unless explicitly routed to them.

Graph entities may be global or family-scoped. Family-scoped entities and
relationships are visible only when the request context carries the same
`family_id`. Mentions and source-backed relationships require the source memory
to be readable by the request context.

Memory candidates are review records produced from source episodes. Candidate
extraction does not write real memories; candidates remain pending until an
adapter explicitly approves them. Approval creates a memory through the same
write-policy path as `POST /v1/memories`, with the source episode attached as
provenance. Rejection marks the candidate resolved without creating memory.

Conflict records track contested memory pairs. Resolving a conflict can leave
memories unchanged, or use `resolution_action` to `mark_contested`,
`deprecate`, `invalidate`, or `supersede` a target memory from the conflict
pair. `supersede` also requires `replacement_memory_id` from the same pair and
links the deprecated target to its replacement. Any memory status change
invalidates related compiled blocks and writes a `memory_reconciled` audit row
with the conflict ID, action, previous status, new status, and replacement
memory ID when present.

## Prompt Packets

- `PUT /v1/compiled-blocks`
- `POST /v1/prompt-packet`

Compiled blocks are cache artifacts. They are not the source of truth and must
be invalidated when source memories are forgotten or visibility is downgraded.
Prompt packets accept the same `graph_entity_ids`, `graph_query`,
`graph_entity_type`, and `graph_depth` memory recall fields as memory search.

## Context Envelope

Every read/write request that can expose memory includes a context envelope:

```json
{
  "caller_agent": "hermes",
  "persona": "nanami",
  "platform": "discord",
  "platform_user_id": "discord-user-id",
  "actor_person_id": "00000000-0000-0000-0000-000000000000",
  "family_id": "00000000-0000-0000-0000-000000000000",
  "surface_context": "family_channel",
  "context_id": "discord-channel-id",
  "purpose": "chat",
  "repo_path": null
}
```

By default Phase 0 trusts these fields as adapter assertions. With
`AKASHA_STRICT_CONTEXT_VALIDATION=true`, Akasha verifies known platform identity
and conversation context bindings before the request reaches memory policy
evaluation. Future adapter auth should also bind the caller key/token to a
specific adapter identity beyond the caller-agent claim.

## MCP

`akasha-mcp` starts a stdio MCP server exposing:

- `memory_remember`
- `memory_search`
- `memory_forget`
- `memory_get_prompt_block`
- `memory_resolve_identity`
- `memory_graph_upsert_entity`
- `memory_graph_search_entities`
- `memory_graph_add_mention`
- `memory_graph_create_relationship`
- `memory_graph_search_relationships`

The MCP server uses the same `AKASHA_*` environment settings as the HTTP service.
