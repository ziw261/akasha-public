# Akasha

**Akasha is a privacy-first memory-*governance* service for multi-agent systems.**
It is not a retrieval engine — it is the **access-control and policy layer** that
sits *over* agent memory and decides what each actor is allowed to recall, in
which context, before any ranking or vector search runs.

The field (mem0, Zep, Letta, Cognee, Hindsight) has strong retrieval but no
built-in contextual access control. Akasha fills exactly that gap:
**policy-first eligibility, not retrieval-first filtering.** Memory is selected
by *who is asking and where* first; relevance ranking and affect only ever
reorder an already-eligible set.

---

## The non-negotiable invariant

> A `private_to_person` memory — or anything derived from it (a belief, a mood,
> a compiled block, a count, an audit line) — is eligible **only** when its owner
> is the active actor in a private-safe context (a DM or a CLI). Family, channel,
> and project contexts must never receive it through **any** path: not recall,
> not vector search, not summaries, not ranking signals, not tags, not counts,
> not logs, not affect surfacing, not belief surfacing.

This rule is load-bearing. It is enforced by a SQL eligibility clause **before**
any retrieval or ranking, re-checked per-row in Python (defense-in-depth), and no
downstream component (Hindsight, affect, beliefs) can widen it. A dedicated
**privacy-regression suite** (`tests/test_privacy_regression.py`, GROUP A
"durable invariants") proves it holds across every surface and must stay green
for any privacy-touching change.

---

## Architecture (four parts)

**1. The Akasha spine** — the authoritative governance API and the *only* write
path. Policy-first eligibility (`policy.py` + the SQL `memory_eligibility_clause`),
audit logging, reconciliation, a relationship graph, a durable job queue, memory
candidates (review-gated writes), compiled prompt blocks, and expiry. Everything
else is derived from and gated by the spine.

**2. Hindsight** ([vectorize-io/hindsight](https://github.com/vectorize-io/hindsight),
MIT) — a **derived, internal-only, rebuildable** vector index. Never user-facing.
Queried *only* over the policy-eligible scope "banks" that Akasha selects: banks
are keyed by an exact scope tuple (so private memories live in per-owner banks),
recall is eligibility-first → per-bank retrieval → RRF merge → intersect with the
native eligible set → re-run policy → affect reweight. Forget/downgrade propagate
to bank-document deletion before the next recall. Embedder
`intfloat/multilingual-e5-small` (ONNX, 384-dim, MIT); reranker
`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (Apache-2.0). CPU-only, on-demand,
loopback-bound, **default-OFF**.

**3. Native affect** — salience + decay adapted from Ombre Brain (Russell
circumplex valence/arousal, Ebbinghaus read-time decay, weight-pool surfacing)
plus scoped persona mood (VAD with baseline decay). Computed at *read time* from
timestamps — no background mutator, no decay races. Affect re-weights *within*
the already-eligible set with a capped adjustment; it can reorder but never
re-scope. Mood is matched per-candidate by exact scope, so a private mood row is
structurally unreachable from a non-private candidate.

**4. The belief layer** (Phase 4 "(A)") — per-`(subject, object, aspect, scope)`
sentiment beliefs: a Dirichlet posterior over {positive, negative, neutral} with
a total evidence weight, normalized Shannon entropy, and a soft state, projected
*deterministically* from an append-only evidence ledger. Beliefs are created only
through a candidate-review pipeline, confined to their evidence's exact scope, and
surfaced through the *same* eligibility gate as memories. Belief confidence is
**separate** from recall salience — it never feeds the ranking axes. Surfacing and
auto-population are both **default-OFF**. See [The belief layer](#the-belief-layer).

---

## Tech stack

| Layer | Choice |
| --- | --- |
| Language | Python ≥ 3.11 |
| Storage | PostgreSQL + [pgvector](https://github.com/pgvector/pgvector) (`uuid-ossp` + `vector` extensions) |
| ORM / schema | SQLAlchemy 2.0 (typed `Mapped` models), raw-SQL migrations applied in lexical order |
| HTTP API | FastAPI / Starlette, Pydantic v2 request/response contracts |
| Agent interface | Model Context Protocol (`mcp`) server exposing memory + belief tools |
| CLI | Typer (`akasha migrate|serve|work|work-once`) |
| Async work | A durable Postgres-backed job queue (claim/complete/fail, idempotency keys, savepoint isolation) + a supervised worker loop |
| Vector retrieval | Hindsight (derived index) over multilingual-e5-small (ONNX) + mmarco reranker, CPU-only |
| Embeddings (native) | Pluggable: deterministic `hash` provider, or any `openai_compatible` endpoint |
| Belief extraction LLM | Any `openai_compatible` chat endpoint (designed for an on-box model via a local gateway); best-effort, injectable, default-OFF |
| Config | `pydantic-settings` (`AKASHA_*` env vars or a YAML config) |
| Tests | pytest; a privacy-regression suite + Postgres-integration tests (gated on `AKASHA_TEST_DATABASE_URL`) |
| License | MIT (service) over MIT/Apache-2.0 dependencies and models |

There are **no always-on external dependencies**: Hindsight, the embedding
provider, and the belief extractor are each optional and gated. With everything
off, Akasha is a self-contained Postgres-backed governance API with native
SQL + lexical + graph ranking.

---

## The request lifecycle (eligibility-first)

Every recall follows the same frozen order — eligibility can only *narrow*,
relevance and affect can only *reorder*:

```
1. Eligibility   memory_eligibility_clause(context)  ── SQL, authoritative, first
2. Relevance     lexical / graph / (Hindsight vector → RRF) ranking
3. Narrow + re-check   intersect with eligible_ids, re-run can_read + policy + is_current
4. Affect        capped salience + mood reweight, within the eligible set only
5. Beliefs       (if enabled) gated belief read, appended AFTER recall is final
```

The same `memory_eligibility_clause` governs native recall, Hindsight bank
selection, the prompt packet, surfacing, candidates, and beliefs — one
authoritative gate, mirrored (never loosened) for each new object type.

---

## The belief layer

Built as six reviewed slices, every one gated and default-OFF:

- **Schema + derivation** — `sentiment_belief` + append-only
  `sentiment_belief_evidence` (scope key with `NULLS NOT DISTINCT`, one belief
  per exact scope tuple); `belief.py` is a pure, rebuildable projection
  (Bayesian posterior + entropy + soft state).
- **Write path** — assert a claim citing a memory → `sentiment_belief_candidate`
  → review → evidence row → recompute. The cited memory is gated through the full
  memory read gate; the belief's scope is derived **from the memory**, never the
  claim. The candidate/review queue is itself scope-gated.
- **Invalidation** — on a source memory's forget (soft-delete) *or* scope change,
  evidence is removed and the belief recomputed, synchronously. Approval
  re-validates the source memory under a row lock (closes a TOCTOU resurrection).
- **Gated read + prompt block** — `list_beliefs` and a prompt-packet belief
  section, both behind `beliefs_surfacing_enabled` (default False), the
  `belief_eligibility_clause`, and a per-row re-check. Beliefs never reorder
  memories; an always-present empty field keeps belief *presence* from leaking.
- **Exposure** — MCP tools (`belief_assert`, `belief_approve`, …) and API routes,
  inheriting the spine's auth + the service gates.
- **Auto-population** — an approval-policy knob (`belief_approval_policy` ∈
  `auto` | `non_private_auto` | `manual`) and an async LLM extractor
  (`belief.extract` job, default-OFF) that proposes thing-sentiment beliefs from
  memory content. The extractor runs as a system actor through a *narrow internal*
  approval path that bypasses only the human-review check while keeping every
  scope/source gate; person and person-proxy objects are skipped.

---

## Quickstart

Requires Python ≥ 3.11 and a Postgres database with the `vector` + `uuid-ossp`
extensions available.

```bash
# Install
uv venv && uv pip install -e .
# or: python -m venv .venv && .venv/bin/pip install -e .

# Apply migrations
akasha migrate --config examples/config.example.yaml

# Start the HTTP API (binds 127.0.0.1:18765 host / 8765 container)
akasha serve --config examples/config.example.yaml

# Or with Docker
docker compose -f docker-compose.example.yml up --build
```

### Workers

```bash
akasha work-once --worker-id akasha-cli --job-type compiled_block.upsert
akasha work --worker-id akasha-worker --requeue-failures
```

Job types: `compiled_block.upsert`, `memory_embedding.upsert`,
`memory_embedding.generate`, `memory_candidates.extract`, `memory.expire_due`,
`hindsight.sync`, `hindsight.invalidate`, `belief.extract`.

### Optional subsystems (all default-OFF)

| Subsystem | Enable |
| --- | --- |
| Hindsight vector recall | `scripts/hindsight up`; pass `hindsight_config` (enabled) |
| Native embeddings | `AKASHA_EMBEDDING_PROVIDER=hash` or `openai_compatible` (+ endpoint/key/model) |
| Belief surfacing | `AKASHA_BELIEFS_SURFACING_ENABLED=true` |
| Belief auto-approval | `AKASHA_BELIEF_APPROVAL_POLICY=auto|non_private_auto|manual` |
| Belief extraction | `AKASHA_BELIEF_EXTRACTION_ENABLED=true` (+ extractor endpoint/model/key) |

---

## Project layout

```
src/akasha/           # Python package: FastAPI app, MCP server, CLI, service core
  service.py          #   the governance core (eligibility, recall, candidates, beliefs, worker)
  policy.py           #   per-row read/write/forget authorization
  hindsight*.py       #   derived vector index client + sync
  belief*.py          #   belief projection + extraction
  models.py           #   SQLAlchemy schema
migrations/           # raw-SQL migrations (lexical order)
tests/                # pytest; privacy-regression + integration suites (synthetic data only)
docs/                 # design contracts (phase-0.md, phase-1.md) + API reference (api.md)
examples/             # *.example.* config only
scripts/ docker/ systemd/   # Hindsight control, compose, unit examples
```

## Testing

```bash
pytest                                   # unit + privacy-regression (Postgres tests skip)
AKASHA_TEST_DATABASE_URL=postgresql+psycopg://… pytest   # + full DB integration
```

`tests/test_privacy_regression.py` proves private memory (and private-derived
beliefs) never leak across scope through any path; it is the gate for
privacy-touching changes. DB-backed suites skip cleanly when
`AKASHA_TEST_DATABASE_URL` is unset.

## Documentation

- `docs/HANDOFF.md` — **start here to continue the project**: status snapshot,
  how the repo works, and the prioritized remaining work / open forks.
- `docs/phase-1.md` — the frozen design contracts (topology, the four scoring
  axes, the eligibility-first pipeline, affect scoping).

## License

MIT — see [LICENSE](LICENSE). Third-party runtime dependency and model-license
notices are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
