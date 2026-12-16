# HCCP Runtime — causal evidence graph, temporal importance and on-demand cache

Status: design contract for the HCCP Runtime candidate. This document does not claim
that causal inference, retrieval quality, or production cache performance has been
implemented or measured.

## 1. Objective

Manage conversation and corpus knowledge as a versioned evidence graph rather than
a flat summary list. Preserve causal provenance, rank evidence by task relevance,
importance and time, keep a bounded hot cache, and retrieve/load colder evidence
only when the current task needs it.

The runtime must not equate storage, cache residency, retrieval, prompt injection,
and model comprehension. A record affects the current answer only after it is
materialized into the actual model input or an explicitly supported model-side
state pathway.

## 2. Evidence and causal graph

Each evidence node has a stable ID and immutable source lineage:

- `id`, `tenant_id`, `session_id` / `domain_id`;
- `kind`: FACT, RULE, GOAL, PREFERENCE, DECISION, EVENT, TASK_STATE,
  CONSTRAINT, CORRECTION, OPEN_QUESTION, or UNCLASSIFIED;
- `content`, `source_turn_id`, source span/reference, source actor and timestamp;
- `valid_time`: when the statement applies in the real/business world;
- `recorded_time`: when the system learned it;
- `importance`, `confidence`, `decay_class`, `sensitivity`;
- `version`, `status`, optional `expires_at`.

Causal edges are explicit typed records, not free-form inferred links:

- `CAUSES`: A is asserted to cause B;
- `ENABLES` / `BLOCKS`: A enables or prevents B;
- `PRECEDES`: temporal order only; does not imply causation;
- `SUPPORTS` / `CONTRADICTS`: evidence relationship;
- `CORRECTS` / `SUPERSEDES`: explicit correction/version relationship;
- `DERIVED_FROM`: provenance dependency;
- `REQUIRES`: prerequisite relation.

Every edge stores source evidence IDs, author/source, confidence, scope, recorded
time and (where applicable) valid-time interval. A model-generated causal edge is
only a candidate until an independent verifier or trusted user/source confirms it.
Correlation, sequence, shared keywords or embedding similarity must never be
silently promoted to CAUSES. If causality is unknown, store PRECEDES or SUPPORTS
as appropriate, or leave the edge absent.

Correction propagation follows DERIVED_FROM dependencies: when a source node is
superseded, mark dependent derived nodes STALE_PENDING_REVALIDATION. Do not
silently delete them or automatically rewrite downstream facts. Revalidate each
dependent node against its own source evidence; retain the complete lineage.

## 3. Importance and time-aware selection

Use a transparent, bounded score for ranking *optional* evidence:

`priority = w_r * task_relevance + w_i * importance + w_c * confidence
          + w_u * user_emphasis + w_g * graph_utility
          + w_t * temporal_relevance - w_k * token_cost - w_s * staleness`

All features are normalized and the weights are versioned by policy. The score is
a ranking aid, not a truth score. Do not let a high score override ACL, provenance,
sensitivity, correction state, or protected-record rules.

Time is represented in two dimensions:

1. **Valid time**: when a fact/rule/plan applies.
2. **Recorded time**: when the system learned or corrected it.

A record can be recent but refer to an old period, or old but remain valid. Queries
must resolve temporal scope before ranking. Recency decay is type-specific:
- stable facts/rules: no automatic age expiry; revalidate on contradiction/version;
- goals/preferences: remain until explicit change or policy review, with
  recency as a ranking signal rather than automatic deletion;
- task state/availability/temporary plans: short TTL or explicit completion;
- events/measurements: preserve historically, but do not present as current outside
  their valid-time interval;
- corrections/prohibitions/permissions: protected and require explicit lifecycle
  transitions, never generic time decay.

If timestamps or valid-time scope are missing, mark temporal confidence unknown;
do not fabricate dates or treat ingestion time as event time.

Protected facts, constraints, decisions, safety rules, permissions, prohibitions,
user goals and explicit corrections are not evicted merely because they are old.
If protected material cannot fit the active prompt budget, fail closed or request
an explicit context policy; do not silently discard it.

## 4. Three-tier cache and load-on-use

Separate durable evidence storage from runtime cache:

- **L1 hot cache**: current task's active evidence, recent turns, current causal
  neighborhood, and frequently reused records. Low latency, tightly bounded.
- **L2 warm cache**: session/domain evidence summaries, indexed causal adjacency,
  temporal indexes and recently accessed records. Bounded by tenant/domain policy.
- **L3 cold store**: durable canonical evidence, raw source references, full graph
  edges, versions and lineage. Not automatically injected into the model prompt.

A cache entry is a materialized view, never the source of truth. Cache key must
include tenant/subject ACL scope, domain/session, evidence version or graph epoch,
query/task fingerprint, tokenizer fingerprint, chat-template fingerprint,
selection-policy version and token budget. A cache hit never bypasses fresh ACL
authorization or temporal validity checks.

On a task/query:
1. Parse entities, intent, constraints, time scope and requested outcome.
2. Resolve the active task/domain; do not mix unrelated topics by default.
3. Probe L1 for exact current-task evidence.
4. If insufficient, retrieve L2 candidates by lexical + semantic + graph-neighbor
   + temporal filters; use hybrid retrieval, not vector similarity alone.
5. If still insufficient, fetch authoritative records/source spans from L3.
6. Re-check ACL, version, status, valid-time, correction lineage and provenance.
7. Expand only a bounded causal neighborhood (prerequisites, causes, blockers,
   supports and corrections) with cycle detection and hop/token limits.
8. Rank candidates using the versioned importance/time policy.
9. Materialize selected evidence into the full serving chat template; count with
   the actual tokenizer. Preserve source IDs and causal edges in the manifest.
10. Update L1/L2 cache and access statistics only after successful validation.

Do not load the entire graph for every turn. Do not retrieve only a node's text when
its causal dependencies are needed to interpret it. Do not inject a graph neighbor
merely because it is connected: relation type, scope, validity and task relevance
must justify expansion.

## 5. Incremental updates and invalidation

Each append creates a versioned event. Update only affected indexes and graph
neighborhoods. Use an outbox/event log in production so durable evidence writes and
index/cache updates can recover after interruption.

Invalidate or revalidate affected cache entries on:
- evidence append, correction, supersession or status change;
- causal-edge change or dependent-node revalidation;
- ACL/tenant/subject change;
- valid-time expiry or task completion;
- tokenizer, chat-template, scoring-policy or schema version change.

Use optimistic version checks or transactional compare-and-swap for concurrent
writers. Process-local locks are insufficient for a distributed deployment.
Idempotency keys prevent replay from duplicating nodes or edges.

## 6. Training/runtime shared contract

Offline training and online inference share node/edge semantics, temporal labels,
correction rules, scoring feature definitions and frozen evaluation cases. They
must not share mutable session cache contents.

Training examples should include:
- causal vs merely temporal/correlational pairs;
- multi-hop cause/blocker/prerequisite chains;
- delayed effects and changing valid-time intervals;
- explicit corrections and stale derived facts;
- task/topic switches and cross-domain distractors;
- importance conflicts, old-but-still-valid facts, and recent-but-expired facts;
- retrieval-needed vs retrieval-not-needed cases.

No synthetic label should assert causality without a defensible source/annotation.
Prevent train/test leakage by splitting by source entity, conversation and time.

## 7. Required evaluation gates

Compare full-history context, current HCCP selection, and causal-temporal retrieval
on the same frozen examples and model/tokenizer. Report separately:

- causal edge precision/recall and false-causality rate;
- multi-hop chain completion and blocker/prerequisite recall;
- temporal validity accuracy and stale-fact rate;
- correction propagation precision and stale-derived-fact leakage;
- task relevance / nDCG@k / recall@k and exact evidence attribution;
- exact name, number, code, negation and constraint retention;
- prompt tokens, retrieval latency, cache hit rate, cold-load latency;
- p50/p95/p99 end-to-end latency and memory/storage cost;
- answer quality and calibration, including abstention when evidence is absent.

Required adversarial tests: same words across unrelated topics, contradictory
sources, cyclic edges, missing timestamps, timezone boundaries, old stable facts,
recent expired plans, ACL changes after cache fill, correction of a node with
multiple derived descendants, and cache invalidation during concurrent reads.

## 8. Production boundary

The current HCCPRuntime reference is in-memory and does not yet provide durable
storage, graph indexing, distributed cache, transactional updates, ACL enforcement,
or a validated causal extractor. This design must be implemented in independently
testable increments. Do not claim production readiness, lower latency, or improved
reasoning until exact-head tests and workload benchmarks demonstrate it.
