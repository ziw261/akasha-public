# Phase 1 Direction: Governed Retrieval and Affect

Phase 1 extends Akasha from a policy-first store with primitive ranking into a
system that combines three properties that no single open-source memory project
currently offers together:

- **privacy separation** — Akasha's existing non-negotiable visibility invariant
- **retrieval quality** — strong hybrid recall (vector + lexical + graph +
  temporal, with reranking and reflection)
- **affect** — emotionally-weighted memory (valence/arousal, decay, salient
  surfacing)

The strategy is to keep Akasha as the sole authoritative governance layer and
borrow mature, permissively-licensed engines for the parts Akasha is
deliberately weak at, instead of rebuilding them.

The topology below is the
revised, integration-honest version, not the initial "shared Postgres with
pushed-down RLS" sketch, which was rejected.

## Components and Licenses

| Concern | Source | License | How it is used |
| --- | --- | --- | --- |
| Governance / policy / audit | Akasha (this repo) | MIT | Spine and sole authoritative API |
| Retrieval | Hindsight (`vectorize-io/hindsight`) | MIT | Derived, internal-only index |
| Affect model | Ombre Brain (`P0luz/Ombre-Brain`) | MIT | Reimplemented natively as columns + worker, not vendored |

All three are MIT and self-hostable. Affect is implemented from the published
model (Russell circumplex valence/arousal + an Ebbinghaus-style decay weight +
a salience surfacing query), not copied code, so it carries no attribution
obligation and is cleanly part of Akasha.

## Authoritative Topology

The central rule: **Akasha is the only source of truth and the only
memory-facing API. Hindsight is a derived index. Affect is a property of
governed rows.**

```
Context Envelope
      |
      v
[ Akasha policy gate ]  -- eligibility (existing policy.py + SQL), un-bypassable
      |  eligible set only
      v
[ Hindsight (derived index) ]  -- ranks within the eligible set; cannot expand it
      |  ranked, eligible memories
      v
[ Affect re-weighting ]  -- native valence/arousal/decay, low weight
      |
      v
   compiled prompt block -> persona response
```

Non-negotiable invariant (unchanged from Phase 0): `private_to_person` memories
are eligible only when the owner is the active actor in a private-safe context.
Family, channel, and project contexts must never receive private personal
memory through any path — including ranking signals, summaries, tags, counts,
logs, or affect surfacing.

## Hindsight Integration Contract

Hindsight is treated as **sensitive replicated memory**, not a harmless cache,
because vectors, BM25 terms, graph edges, tags, mental models, counts, and even
latency are content-derived and can leak the existence or shape of private data.

Rules:

1. **Akasha is the only authoritative memory API.** Adapters (Hermes, Codex,
   Claude, CLI) never call Hindsight's HTTP/MCP/control-plane directly. Its own
   APIs are not user-facing and are bound to loopback / an internal network
   only. The privacy invariant must not depend on Hindsight's tag-filtering
   configuration, which is not equivalent to Akasha's contextual policy.
2. **Eligibility is computed by Akasha first.** Hindsight either receives the
   eligible ID/content set transiently per request, or operates only over a
   governed replica whose rows are synchronized from Akasha. It has **no
   independent retain/write path** that bypasses Akasha.
3. **Hindsight is rebuildable from Akasha.** It is a projection. Akasha can
   re-derive the entire index from its authoritative rows at any time.
4. **Deletion and downgrade propagate.** A forget, delete, or visibility
   downgrade in Akasha must invalidate the corresponding Hindsight vectors,
   graph edges, lexical terms, and any derived mental models, before the next
   recall. This mirrors the Phase 0 compiled-block invalidation guarantee.
5. **Ranking can only narrow.** Hindsight returns a subset of the eligible set,
   re-ranked. Akasha re-applies its Python policy check after rerank as
   defense-in-depth (as Phase 0 search already does).

Open implementation question to resolve before coding: whether to (a) push an
eligible-ID predicate into Hindsight per request, or (b) maintain a governed,
per-scope replica. Filtered-ANN (HNSW + a hard `WHERE`) can degrade recall and
latency when the eligible set is small relative to the index; the replica
approach trades storage and sync complexity for predictable, isolated recall.
The decision is deferred to an integration spike, not pre-committed here.

## Reflect: Candidate-Only

Hindsight's Reflect synthesizes new "mental model" memories. This collides with
Akasha's explicit/reviewable-write stance, so:

- Reflect output enters Akasha's existing `memory_candidates` review queue. It
  never becomes an active memory automatically. No pinned mental models and no
  auto-refresh until a review workflow is proven.
- Derived memory inherits the **most restrictive** source visibility (a
  privacy-lattice meet) as a floor — but this is necessary, not sufficient.
  Aggregation/inference can derive a private fact from several non-private ones,
  or produce a family-visible summary that exposes a private pattern. Candidate
  review must include a privacy classification step, not just label propagation.

## Affect Subsystem (Native)

Affect is absorbed into Akasha as native rows, not a separate service. It is
**three distinct components**, each answering a different question, all sitting
**behind** the policy gate and Hindsight retrieval — they only annotate or
re-weight the already-eligible, already-ranked set and never expand eligibility.
The constraints below are load-
bearing, not stylistic.

| Component | Holds | Answers | Role |
| --- | --- | --- | --- |
| **(A) Sentiment beliefs** | per `(subject_person, object, aspect, scope)`: confidence over {pos,neg,neu}, weight `W`, entropy `H`, summary, reason | "does this person like X?" | preference recall, reconciliation, forgetting, bounding |
| **(B) Persona mood** | per `(persona, person, scope)`: bounded valence (+ optional arousal, dominance) | "what mood is the persona in now?" | generation flavor, capped mood-congruent reorder |
| **(C) Salience & decay** | per memory: `salience_weight`, `unresolved` flag | "what charged/unfinished memory should surface?" | conversation-start surfacing |

Design lineage (the realm is more developed than any single project): mechanics
of (C) come from Ombre Brain; (B) from PAD/VAD affective-state models, optionally
set by an OCC-style appraisal step reusing the resident LLM; (A) from DAM-LLM
(*Dynamic Affective Memory Management*, arXiv 2510.27418), whose belief-entropy +
Bayesian update is also the SOTA design/eval reference (its DABench measures
emotional resonance and personalization). `ImpKind/amygdala-memory` is a runnable
OSS affect layer worth studying.

### Load-bearing constraints

1. **Eligibility-first pipeline.** `policy filter (RLS) → Hindsight over eligible
   IDs → Akasha policy re-check → affect reweight/cap → prompt block.` No affect
   signal touches the candidate pool before eligibility; mood-congruence is a
   reorder/annotate-only feature computed solely from eligible affect rows.
2. **Affect rows are scoped by the meet of their sources.** Every affect row
   carries the full visibility lattice (visibility, owner, family, context,
   project) plus `subject_person_id`, `persona_id`, `surface_context`, and source
   IDs. An affect row's scope is the **most restrictive** of its source evidence;
   never aggregate across visibility contexts into a less-restrictive row. So
   mood/salience/beliefs are partitioned by scope — private-DM content can never
   shift the family-visible tone, surfacing, or ordering.
3. **(A) is a rebuildable projection, not authoritative memory.** Evidence is
   append-only, source-linked, no new semantic claim beyond its source. The belief
   row is a materialized view over eligible+reviewed evidence: rebuildable,
   policy-scoped, auditable, invalidated on source delete/downgrade. Anything that
   makes a **new** semantic claim (durable summary, object/aspect normalization, a
   behavior-shaping "user likes X" profile) goes through the existing
   candidate-review queue first. Per-turn scores used only within a request and
   discarded need no review.
4. **No background semantic deletion.** Entropy `H` drives only soft state
   transitions on the projection (`active`/`stale`/`below_threshold`/
   `superseded`); it never deletes source evidence and never hard-deletes a
   behavior-affecting belief without deterministic rules or review.
5. **(C) surfacing is a recall path.** The weight-pool query runs through the same
   policy filter as normal recall, is audited as recall, is capped, and exposes no
   counts — private salient memories are invisible as content *and* exert no
   pressure on selection, ordering, latency, or tone in a non-private context.
6. **Four separate scoring axes.** `belief_confidence (A.W)`, `belief_entropy
   (A.H)`, `memory_salience (C decay)`, and `relevance (Hindsight score)` never
   implicitly feed each other; they combine only in one final, explainable, capped
   formula at the reweight step.
7. **Concurrency.** Belief projections use optimistic version columns (or
   `SELECT … FOR UPDATE`); decay/salience are computed at **read time** from
   timestamps (no background mutator, so no decay-worker/live-read races); soft
   state transitions and snapshot reads throughout.

### MVP vs full

- **MVP ships only (C) + (B)-lite:** per-memory `valence`/`arousal`/optional
  `dominance`, `salience_weight`, `unresolved`, `last_reinforced_at`; one bounded
  per-`(persona, person, scope)` mood valence decayed by a read-time formula;
  eligible-only, capped, audited surfacing. No durable belief aggregation yet.
- **(A) is added later**, as the reviewed/rebuildable belief projection above,
  only when real preference bloat or contradiction pressure exists — with belief
  confidence kept separate from recall salience.

Conceptual split that must hold: **(C) is about memories, (B) about current
persona state, (A) about inferred stable beliefs — and they never implicitly
write into each other.**

## Phase C0 Frozen Contracts (implementation-precise)

This section makes the load-bearing contracts above precise enough to implement
without drift. The names, columns, axis identifiers, and pipeline seam below are
**frozen**: later phases extend them but must not rename or reorder them. Numeric
constants (decay half-lives, weights, caps) are *not* frozen here — they are
tuning parameters (see "Deferred") exposed as settings.

### C0.1 Per-memory affect columns (component C, on `memories`)

Per-memory affect is stored as columns on the existing `memories` row, so it
**inherits that row's scope** (`visibility, owner_person_id, family_id,
context_id, project_ref, platform`) and needs no new scope columns. The
meet-of-sources for a per-memory annotation is trivially the memory's own scope.

Frozen columns (migration `0005`):

| Column | Type | Range / default | Meaning |
| --- | --- | --- | --- |
| `valence` | double precision, nullable | `[-1.0, 1.0]` | Russell circumplex pleasure axis |
| `arousal` | double precision, nullable | `[0.0, 1.0]` | activation axis |
| `dominance` | double precision, nullable | `[0.0, 1.0]` | optional PAD dominance |
| `salience_weight` | double precision, NOT NULL | default `0.0`, `[0.0, 1.0]` | stored base salience at last reinforcement |
| `unresolved` | boolean, NOT NULL | default `false` | charged/unfinished flag for (C) surfacing |
| `last_reinforced_at` | timestamptz, nullable | default NULL | timestamp the decay clock reads from |

CHECK constraints bound every numeric column to its range. `last_reinforced_at`
NULL means "never reinforced" → read-time salience falls back to `created_at`.
No background mutator ever writes these columns during a read.

**Same-scope reinforcement rule (frozen, decision C0-D5).** A memory's affect
columns (`valence`, `arousal`, `dominance`, `salience_weight`, `unresolved`,
`last_reinforced_at`) may only be set or reinforced from evidence of that **same
memory's exact scope** — i.e. the caller must satisfy `can_write_memory` for the
memory's own scope tuple, and any reinforcing episode/memory must share that
scope. Affect on one memory is never raised by activity in another scope. This is
what makes "inherits the row scope" safe: a private-DM reinforcement can never
lift a family-visible memory's `salience_weight` and thus never perturbs
family-context ordering or surfacing.

### C0.2 Persona-mood table (component B-lite): `persona_mood`

One bounded valence per `(persona, person, scope)`. The **scope** is the
visibility lattice (the meet of the source memories' scopes); it is what enforces
privacy isolation. `surface_context` is carried as provenance only and is **not**
part of the partition key (decision C0-D2 below).

Frozen columns (migration `0005`):

| Column | Type | Notes |
| --- | --- | --- |
| `id` | uuid PK | |
| `persona` | text NOT NULL | `Persona` enum value |
| `subject_person_id` | uuid NULL FK persons | the person the mood is toward; NULL = ambient |
| `visibility` | text NOT NULL | scope floor; `Visibility` enum |
| `owner_person_id` | uuid NULL FK persons | lattice |
| `family_id` | uuid NULL FK families | lattice |
| `context_id` | text NULL | lattice |
| `project_ref` | text NULL | lattice |
| `platform` | text NULL | lattice |
| `surface_context` | text NULL | provenance of last update; not in key |
| `valence` | double precision NOT NULL default 0 | bounded `[-1,1]` |
| `arousal` | double precision NULL | bounded `[0,1]` |
| `dominance` | double precision NULL | bounded `[0,1]` |
| `baseline` | double precision NOT NULL default 0 | value decay returns toward, `[-1,1]` |
| `last_updated_at` | timestamptz NOT NULL | decay clock |
| `version` | integer NOT NULL default 1 | optimistic concurrency (constraint 7) |
| `metadata_json` | jsonb NOT NULL default `{}` | |
| `created_at` / `updated_at` | timestamptz | |

`persona`, `visibility`, and `surface_context` carry CHECK constraints
enumerating the same `Persona`/`Visibility`/`SurfaceContext` values used
elsewhere in the schema (mirror the `ck_memories_visibility` style). Numeric
columns carry range CHECKs.

**Frozen source ledger (decision C0-D6):** every reinforcement is recorded in a
companion table `persona_mood_evidence` so the meet-of-sources is auditable and
invalidation works after multiple reinforcements (a single `last_source_memory_id`
would lose history and was rejected):

| `persona_mood_evidence` column | Type | Notes |
| --- | --- | --- |
| `id` | uuid PK | |
| `persona_mood_id` | uuid NOT NULL FK persona_mood ON DELETE CASCADE | |
| `source_memory_id` | uuid NOT NULL FK memories ON DELETE CASCADE | reinforcing memory |
| `valence_delta` | double precision NOT NULL | contribution applied |
| `created_at` | timestamptz NOT NULL | |

On a source memory delete/downgrade, its evidence rows cascade and the mood row
is recomputable from the remaining ledger (rebuildable projection, constraint 3).

**Frozen partition / unique key** (`NULLS NOT DISTINCT`):
`(persona, subject_person_id, visibility, owner_person_id, family_id,
context_id, project_ref, platform)`.

**Meet-of-sources rule (made concrete):** a `persona_mood` row may only be
created/reinforced from an eligible memory whose scope tuple
(`visibility, owner_person_id, family_id, context_id, project_ref, platform`)
**exactly equals** the row's scope columns, and whose persona/subject match the
row's `persona`/`subject_person_id` (with `subject_person_id` = the source
memory's `owner_person_id`). A mood update never aggregates evidence across
differing scope values into one row, and never writes a row whose scope is less
restrictive than any contributing source. So private-DM evidence
(`visibility=private_to_person`, owner=A) and family evidence
(`visibility=visible_to_family`, family=F) land in distinct rows and can never
blend.

### C0.3 The four scoring axes (frozen identifiers)

Constraint 6's four axes are these exact names; they never implicitly feed each
other and combine only in C0.4:

| Axis identifier | Source | MVP value | Range |
| --- | --- | --- | --- |
| `relevance` | native rank (lexical/graph/vector); Hindsight score in Phase 2+ | rank-derived in `[0,1]` | `[0,1]` |
| `memory_salience` | (C) read-time decay of `salience_weight` from `last_reinforced_at` | computed | `[0,1]` |
| `belief_confidence` | (A) `W` | **deferred → neutral 1.0** | `[0,1]` |
| `belief_entropy` | (A) `H` | **deferred → neutral 0.0** | `[0,1]` |

Persona mood is **not** one of the four axes; it is a separate, capped
`mood_congruence` reorder term (C0.4). In MVP the belief axes are absent and
contribute their neutral values only.

**Frozen `relevance` normalization (decision C0-D7).** Step 3 produces a single
ordered list of the eligible candidates (whatever native ranker ran — importance/
recency default, lexical, graph-filtered, or vector). `relevance` is derived from
**0-based rank position** in that list, not from any ranker's raw score, so the
cap's effective power is identical regardless of ranker:
`relevance = 1.0 - rank_index / max(1, N - 1)` where `N` is the candidate count
(top = 1.0, bottom = 0.0; `relevance = 1.0` when `N = 1`). Affect then perturbs
this in C0.4.

### C0.4 Single capped combination formula (frozen shape)

All affect re-weighting happens in exactly one explainable step. The shape is
frozen; the weights/cap are settings:

```
base       = relevance                       # axis: relevance
affect_adj = w_salience * (memory_salience - 0.5)
           + w_mood     * mood_congruence     # B-lite reorder term
           # + belief terms enter here in Phase 4 (A); neutral in MVP
final      = base + clamp(affect_adj, -AFFECT_REWEIGHT_CAP, +AFFECT_REWEIGHT_CAP)
```

Invariants: `affect_adj` is clamped to `±AFFECT_REWEIGHT_CAP` so affect can only
**reorder within** the already-eligible, already-relevance-ranked set and can
never change membership of that set. The reorder is a **stable** sort on `final`
(ties keep prior order) so reads are deterministic.

**Frozen `memory_salience` term.** `memory_salience` ∈ `[0,1]` is the read-time
decay of the candidate's stored `salience_weight` from `last_reinforced_at`
(C0.1; formula frozen in item 1b). A candidate with NULL/absent affect contributes
`memory_salience = 0` → its `(memory_salience - 0.5)` term is `-0.5 * w_salience`,
applied uniformly, so unweighted memories are not advantaged by affect.

**Frozen `mood_congruence` predicate (decision C0-D8).** For candidate memory `M`
under request context `ctx`, select **at most one** `persona_mood` row by an
exact, null-safe match — no broader fallback:

```
persona            = ctx.persona
subject_person_id  IS NOT DISTINCT FROM M.owner_person_id
visibility         = M.visibility
owner_person_id    IS NOT DISTINCT FROM M.owner_person_id
family_id          IS NOT DISTINCT FROM M.family_id
context_id         IS NOT DISTINCT FROM M.context_id
project_ref        IS NOT DISTINCT FROM M.project_ref
platform           IS NOT DISTINCT FROM M.platform
```

If no row matches, or `M.valence` is NULL, `mood_congruence = 0`. Otherwise
`mood_congruence = clamp(mood.valence * M.valence, -1.0, 1.0)` — positive when the
memory's valence agrees in sign with the persona's current (read-time decayed)
mood, negative when it disagrees. Because the match pins every scope column to
`M`'s own scope, a family-visible candidate can only ever read a family-scoped
mood row; a private mood row is structurally unreachable from a non-private
candidate.

### C0.5 Eligibility-first pipeline interface (frozen order)

The single native read path (`search_memories`) runs in this fixed order; affect
enters **only at step 4**, strictly after eligibility:

```
1. SQL eligibility      status=active AND memory_eligibility_clause(context)     # narrows only
2. Python re-check      can_read_memory ∧ is_memory_current ∧ policy_allows_memory
3. relevance rank       native lexical / graph / vector  → `relevance` axis
                        [Phase 2+: Hindsight ranks over the eligible IDs, then
                         step 2 is re-applied to its output as defense-in-depth]
4. affect reweight      compute `memory_salience` (read-time, C0.4) and
                        `mood_congruence` (eligible-scope persona_mood); apply the
                        capped formula; stable reorder
5. limit + audit        truncate to limit; audit each as MEMORY_RECALLED
```

No affect signal participates in steps 1–3 candidate selection. A single `now`
is captured at request start and used for all decay math (no decay races).

**Salience surfacing (C, item 1d) is a parallel recall path**, not part of the
ranking above: it reuses steps 1–2 (identical policy filter), orders the eligible
set by `memory_salience` (optionally requiring `unresolved`), caps the count,
audits each as `MEMORY_RECALLED`, and **exposes no counts or scores** — private
salient memories are invisible as content and exert zero pressure on selection,
ordering, latency, or tone in any other-scope context.

### C0 decisions

- **C0-D1** Per-memory affect adds no new scope columns; it inherits the
  `memories` row scope. Only `persona_mood` gets explicit lattice columns.
- **C0-D2** `surface_context` is provenance, **not** part of the `persona_mood`
  partition key; the visibility lattice alone defines mood scope and enforces
  isolation. Adding `surface_context` to the key would over-fragment mood with no
  privacy gain.
- **C0-D3** The four axes are `relevance`, `memory_salience`, `belief_confidence`,
  `belief_entropy`; persona mood is a separate capped `mood_congruence` term, not
  a fifth axis.
- **C0-D4** Affect is a single clamped additive term (`±AFFECT_REWEIGHT_CAP`)
  applied as a stable reorder at step 4 only; it can reorder but never re-scope
  the eligible set.
- **C0-D5** Per-memory affect is set/reinforced only from the memory's own exact
  scope (same-scope reinforcement rule), so inheriting the row scope is leak-safe.
- **C0-D6** `persona_mood` keeps a `persona_mood_evidence` source ledger (not a
  single `last_source_memory_id`) so meet-of-sources is auditable and the mood
  projection is rebuildable/invalidatable from Akasha rows.
- **C0-D7** `relevance` is rank-position-normalized (`1 - i/max(1,N-1)`), not a
  raw ranker score, so `AFFECT_REWEIGHT_CAP` has identical power under any ranker.
- **C0-D8** `mood_congruence` matches at most one `persona_mood` row by exact
  null-safe equality on every scope column of the candidate (no fallback), making
  cross-scope mood influence structurally impossible.

## Phased Rollout

1. **Affect-native, no Hindsight.** Add the MVP affect columns (per-memory
   valence/arousal/salience with read-time decay) and scoped persona mood plus
   eligible-only salience surfacing to Akasha's existing native retrieval. Low
   risk; no new trust boundary.
2. **Hindsight on non-private scopes only.** Integrate Hindsight as a derived
   index for family/channel/project/operational memory. Private personal memory
   stays out of Hindsight entirely at this stage.
3. **Private scope, behind a proven boundary.** Only after deletion/downgrade
   propagation, candidate-only reflect, and the privacy regression suite below
   are all green, extend Hindsight coverage to private memory.
4. **Native retrieval remains the fallback baseline.** Akasha's SQL eligibility
   + lexical + graph + optional vector ranking stays as a simpler always-correct
   path if Hindsight is unavailable or distrusted.

## Licensing and Compliance

MIT on the three codebases makes the combined project freely releasable under
MIT, with a `THIRD_PARTY_LICENSES` file carrying Hindsight's (and any other
vendored project's) notices. But code license is only one axis; each of these is
a separate check before distribution or any commercial claim:

- Embedding model and cross-encoder reranker **weights** (some rerankers are
  CC-BY-NC or otherwise non-commercial). The chosen Qwen3-Embedding/Reranker
  models are Apache-2.0 and BGE-family models are MIT — both permissive.
- Any LLM used for extraction/reflection and its terms.
- Docker base image and transitive dependency licenses.
- Names, trademarks, and assets of Hindsight and Ombre Brain.

For private/family self-hosting these mostly do not bite; they matter on
redistribution or commercialization. The project must be described accurately:
an MIT-licensed memory-**governance** layer that integrates the open-source
Hindsight retrieval engine and a native affective-memory model — not a
from-scratch retrieval engine.

## Privacy Regression Suite (required before private-scope Hindsight)

Tests must prove that a private DM memory never influences a family/channel
context through any channel:

- recall results and ranking order
- reflect-derived summaries and mental models
- tags, counts, or existence signals exposed by the index
- affect surfacing / weight-pool output
- logs and traces (query text, snippets, reranker inputs)
- residual data after forget/delete/downgrade

## Deferred

- The push-down-vs-replica integration decision (resolve via spike).
- Pinned mental models and Reflect auto-refresh.
- Approximate vector indexes at scale while preserving policy-first filtering.
- Affect tuning (decay constants, mood-congruence weight) against real usage.
