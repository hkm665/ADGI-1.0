# ADGI Causal Memory Runtime (CMR) v1.0

**Status:** IMPLEMENTED VERTICAL SLICE — runtime, live NLP integration and training-export bridge exist; empirical calibration and production-scale validation remain open  
**Target:** ADGI runtime and training-data governance  
**Date:** 2026-12-16  
**Compatibility:** additive to the existing ADGI architecture; does not replace the symbolic control/verification/execution kernel or external LLM provider boundary.

## 1. Executive decision

ADGI should treat memory as a governed, time-aware causal information system, not as a transcript archive or a vector-search wrapper.

The runtime must:
1. Extract durable facts, decisions, rules, events, hypotheses, and task state from both training/preparation pipelines and ordinary live conversations.
2. Preserve provenance, temporal validity, version history, contradiction, correction, and causal relationships.
3. Score importance separately from recency and freshness.
4. Keep a bounded working-set cache and retrieve additional evidence only when the current task needs it.
5. Expand causal neighborhoods selectively under explicit token, latency, and compute budgets.
6. Revalidate authorization on every read; cache residency must never bypass ACL.
7. Learn from use and outcomes without turning repetition, popularity, or correlation into truth.

This does **not** claim that global memory entities create a shared context across different LLM agents. A memory handle can avoid duplicate storage, retrieval, serialization, and tool calls inside a runtime, but each model invocation still receives its own authorized context payload unless the provider explicitly supports shared state.

## 2. Scope and non-goals

### In scope
- Live conversation memory and task continuity.
- Knowledge/fact/decision memory with causal and temporal structure.
- Retrieval, graph expansion, cache admission/eviction, and context packing.
- Feedback from tools, execution witnesses, user corrections, and verified outcomes.
- Training-corpus curation metadata and leakage-safe memory-derived examples.
- Metrics, audit, replay, and falsification tests.

### Not in scope for v1
- Replacing the ADGI symbolic kernel.
- Claiming a new trained foundation model or changing the LLM provider contract.
- Automatically deciding that an observed association is causal.
- Unrestricted autonomous writes, external actions, or permission escalation.
- Destructive merging of contradictory facts.
- Injecting the entire graph or all history into every prompt.

## 3. Core data model

### 3.1 Memory entity

Canonical identity:

    entity_key = tenant_id + domain_id + idempotency_key

Each entity contains:
- memory_id, entity_key, version, entity_type
- canonical_payload and optional compact summary
- source_refs (conversation/message, file, tool result, execution record, dataset item)
- source_hash, created_at, observed_at
- valid_from, valid_to (world/business validity)
- recorded_at, superseded_at (system knowledge time)
- confidence, verification_state, sensitivity_class
- importance_vector, decay_class, last_accessed_at, access_count
- acl_policy_ref, retention_policy_ref
- status: PENDING | VERIFYING | ACTIVE | CONFLICTED | SUPERSEDED | ARCHIVED | FROZEN

A materialized view is not the source of truth. Keep immutable source/evidence references and versioned entity records; rebuild summaries and indexes from them.

### 3.2 Entity types

Minimum types:
- FACT: a claim about a state or event.
- RULE: a constraint or policy with explicit scope and validity.
- DECISION: a selected option, rationale, authority, alternatives, and review condition.
- EVENT: an occurrence with time and participants.
- PLAN: intended future action, never represented as completed.
- TASK_STATE: resumable workflow state and outstanding dependencies.
- HYPOTHESIS: an unverified explanatory proposition.
- EVIDENCE: an observation, measurement, source, or witness record.
- CORRECTION: a claim that supersedes or disputes an earlier claim.

Do not collapse these types into generic text chunks. A plan must not silently become a fact; a hypothesis must not silently become a rule.

### 3.3 Typed causal edges

Store directed edges with explicit epistemic status:
- CAUSES — causality supported by an identified design or sufficient evidence.
- ENABLES / BLOCKS — a condition permits or prevents an outcome.
- PRECEDES — temporal order only; not a causal claim.
- SUPPORTS / CONTRADICTS — evidential relation.
- DERIVED_FROM — provenance/dependency.
- SUPERSEDES — version or decision replacement.
- PART_OF — task/project or composite-event membership.
- REQUIRES — explicit prerequisite or policy dependency.

Every causal edge stores confidence, evidence_refs, method, scope, valid_time, created_at, and review_state. A CAUSES edge without evidence must be downgraded to HYPOTHESIS or PRECEDES. Never infer causality from timestamp order, vector similarity, repeated co-occurrence, or graph proximity alone.

### 3.4 Contradiction and correction

- Preserve both claims and their provenance.
- Mark the relevant entity/edge CONFLICTED; do not average incompatible values.
- Prefer an explicitly authorized correction for current operational state, but retain the old claim as historical evidence.
- Apply SUPERSEDES only when scope and authority match.
- Recompute dependent summaries and invalidate affected cache entries.
- If a conflict cannot be resolved, expose both alternatives and abstain from a single asserted answer.

## 4. Temporal model: importance is not recency

The target data model is bitemporal, but the current SQLite vertical slice implements only **valid-time filtering plus a recorded-at timestamp**. Do not describe the current implementation as full bitemporal querying.

- **Valid time:** when the information is true in the world or business domain. The current `valid_from` / `valid_to` fields are filtered against `target_time`.
- **Transaction time:** when ADGI learned, recorded, corrected, or stopped treating a version as current. The current `recorded_at` is retained, but there is no complete transaction-time interval or `knowledge_as_of` query contract yet. Status transitions such as SUPERSEDED are mutable, so the current API cannot reconstruct exactly what ADGI knew at an earlier system time.

A newly recorded correction may describe an old event. The current `target_time` answers “what is valid in the world at this time?”; it does **not** answer “what did ADGI believe at this time?”. Until transaction-time intervals are implemented, callers must not present historical-knowledge queries as supported.

Full bitemporal acceptance requires immutable version history with transaction-time start/end (or append-only status events), equivalent transaction-time handling for causal edges, and tests proving:
1. a correction recorded at T2 but valid from T0 is excluded from a `knowledge_as_of=T1` query;
2. the superseded version remains retrievable for the world-time interval it describes;
3. a current-world query and an as-known-then query can intentionally return different versions;
4. current authorization/ACL is still rechecked at read time and is never weakened by historical querying.

Assign a decay class rather than one global TTL:

| Decay class | Examples | Policy |
|---|---|---|
| STABLE | verified definitions, durable approved constraints, architectural invariants | no automatic time decay; review on dependency/version change |
| SLOW | technical decisions, project architecture, operating procedures | periodic review; decay mainly on supersession or environment change |
| MEDIUM | active project status, current plans, role assignments | freshness decay and explicit expiry/review |
| FAST | current task state, temporary variables, short-lived observations | short TTL; refresh from authoritative source |
| EVENT | historical incidents, completed actions, dated measurements | retain as history; relevance is query-time dependent |
| INVALIDATED | disproven or superseded operational claims | exclude from current answer ranking; retain for audit where policy allows |

Never delete historical truth merely because it is old. Expire operational applicability, not provenance.

## 5. Importance and retrieval scoring

Keep dimensions separately inspectable:
- I: importance — impact on user goal, safety, architecture, or downstream decisions.
- C: causal/dependency value — whether the item is a prerequisite or explanatory parent/child of relevant items.
- F: freshness — validity for the query's target time, not simply age.
- R: reliability — source authority, independent verification, and evidence quality.
- U: reuse utility — observed task benefit and expected future reuse.
- Q: query relevance — semantic and structured match to the current task.
- K: load cost — bytes/tokens, graph expansion, serialization and latency cost.
- X: conflict/uncertainty penalty — unresolved conflict, weak evidence, or stale scope.

Initial ranking proposal:

    priority = 0.20*I + 0.20*C + 0.15*F + 0.20*R + 0.10*U + 0.15*Q - lambda*K - mu*X

All positive dimensions are normalized to [0,1]; cost and uncertainty penalties are calibrated separately. These are seed weights for experiments, not asserted optimal constants. Do not double-count popularity as reliability. Access frequency may influence U and cache admission, never truth.

Causal centrality must be query-conditioned and bounded. A high-degree hub must not dominate every retrieval. Expand only edges whose type, scope, validity, and evidence are relevant to the active query.

## 6. Four-level runtime cache

### L0 — Active working set
- Current task instructions, active constraints, selected evidence, unresolved questions, and minimal causal dependencies.
- Strict per-run token/byte budget.
- Pin only while task/run is active; clear or checkpoint at run end.

### L1 — Hot reusable cache
- Frequently reused, verified, stable or slow-decay entities.
- Cache compact canonical records and handles, not duplicate full documents.
- The current implementation enforces both entry and UTF-8 byte capacities. Its provisional admission density combines importance, causal value, reliability, confidence and time-decayed observed reuse per byte (24-hour reuse half-life); it is not yet a learned cost-optimal policy and does not yet model distributed invalidation risk.

### L2 — Causal-neighborhood cache
- Parents, children, supporting/contradicting evidence, relevant decisions, and dependencies around recently used entities.
- Store references and compact edge metadata; lazily materialize payloads.
- Bound expansion by hop count, fan-out, score threshold, and token budget.

### L3 — Durable store and indexes
- Authoritative versioned records, source references, temporal indexes, vector/lexical indexes, and causal-edge index.
- Retrieval is on demand; no default prompt injection.

Cache policy must be cost-aware, not plain LRU. Estimate:

    cache_value = expected_reuse * retrieval_cost_saved * importance * reliability
                  - memory_footprint_cost - invalidation_risk

Evict the lowest net value subject to pinning, dependency, and retention constraints. If an item is a unique required dependency of a pinned item, either pin the dependency handle or ensure it can be reloaded before evicting its payload. Never let a cached record survive a correction as if it were current.

## 7. Retrieval and load-on-use algorithm

For each model turn or runtime task:
1. Parse task: identify goal, entities, target time, required confidence, sensitivity, and output budget.
2. Seed retrieval: hybrid lexical, vector, structured-field, and exact-ID retrieval. Similarity is candidate generation, not truth validation.
3. Temporal filter: remove entities not valid for the target time, while retaining historical records if the query asks for history.
4. Authority/ACL check: evaluate subject, tenant, domain, purpose, sensitivity, and current policy on every read.
5. Evidence check: fetch source/version metadata; downgrade unsupported causal claims and surface conflicts.
6. Causal expansion: selectively retrieve prerequisites, consequences, relevant decisions, and counter-evidence. The reference runtime hard-caps traversal at 8 hops and 64 fan-out nodes per hop; an optional semantic candidate hook is capped at 256 candidates. These are safety ceilings, not performance targets.
7. Rank under budget: maximize expected task utility subject to token, byte, latency, and tool-call budgets.
8. Pack context: include concise payload, stable handle, version pin, provenance, validity, confidence, and unresolved uncertainty.
9. Reason and act: model uses only the materialized authorized context. External actions still require the normal authorization contract.
10. Feedback: capture whether the memory helped, was ignored, corrected, contradicted, or produced a verified outcome.
11. Update: write new version/edge/evidence; invalidate affected caches and derived summaries.

If budget is insufficient, use progressive loading: first load high-value anchors, then request specific supporting evidence only when the reasoning path needs it. Never silently truncate a causal chain in a way that changes its meaning; mark omitted dependencies and abstain where necessary.

## 8. Live conversation and training pipeline are distinct consumers

The same governed memory substrate may serve both, but ingestion and use must be separated.

### Live runtime
- Capture durable preferences, decisions, facts, task state, corrections, and verified outcomes.
- Do not persist every utterance as a durable memory.
- Keep transient conversation context in L0 with short retention.
- Apply retrieval on every relevant turn, not only during training.
- Use outcome feedback to adjust utility and cache admission, not factual truth.

### Training/pretraining preparation
- Build a versioned, deduplicated corpus from approved sources.
- Preserve source lineage, licensing/permission metadata, time, split assignment, and correction history.
- Prevent train/validation/test leakage across near-duplicate entities and causal chains.
- Do not treat retrieved runtime memories as automatically approved training data.
- Keep synthetic examples labeled as synthetic and distinguish them from observed evidence.
- Measure whether memory-derived examples improve held-out behavior rather than merely increasing token count.

The memory runtime is not a substitute for model parameter learning. Retrieved information must still be serialized into the current model invocation unless a supported provider-side state mechanism exists.

## 9. Storage and runtime architecture

Suggested logical services (initially modules in one process are acceptable):
- MemoryIngestor: extraction, normalization, deduplication, source binding.
- MemoryEntityStore: versioned canonical entities.
- CausalGraphStore: typed, evidence-backed edges.
- TemporalIndex: valid-time and transaction-time queries.
- MemoryRanker: task-conditioned ranking and budget allocation.
- MemoryCache: L0–L2 caches with dependency-aware invalidation.
- MemoryMaterializer: authorized payload assembly and token accounting.
- MemoryFeedback: usefulness, correction, contradiction, and outcome signals.
- MemoryGovernance: ACL, retention, audit, and policy enforcement.

Storage can begin with PostgreSQL for canonical entities, edges, temporal metadata and row-level security; Redis may cache handles/materialized payloads with subject/domain/version keys. Vector search is an index, not the canonical store. Keep adapters replaceable; avoid introducing a graph database until measured query/scale requirements justify it.

Every read re-evaluates ACL. A cache key must include at least subject, tenant/domain, entity version, purpose/sensitivity view, and policy version. Cache hit is never authorization.

## 10. Token and compute budget

For each invocation:

    B_memory = B_context - B_system - B_task - B_tools - B_output - B_reserve

Allocate B_memory across task anchors and active rules, causal prerequisites, direct evidence and counter-evidence, current task state, and optional background context.

Record both token count and byte count. Prefer compact structured payloads over repeated prose, but do not compress away qualifiers, units, scope, negation, time, or uncertainty. Maintain an exact source reference for every compressed representation.

The scheduler should optimize expected answer/task utility per marginal token and per millisecond, not maximize retrieved volume. Measure end-to-end cost including embedding/search, graph expansion, serialization, cache misses, provider prefill, and extra tool round trips.

## 11. Failure modes and safe behavior

- False causal edge: downgrade to hypothesis; require evidence and falsification.
- Stale rule: reject for current-time use; retain historical version.
- Contradiction: expose conflict; no silent overwrite or averaging.
- Cache staleness: version/policy invalidation; authoritative read on uncertainty.
- Graph explosion: fan-out/hop/token caps and query-conditioned expansion.
- Retrieval omission: report missing dependency; targeted second-stage fetch.
- Low-confidence memory: qualify or abstain; do not make it appear verified.
- Prompt injection in stored source: treat retrieved content as untrusted data; source text cannot override system or policy instructions.
- Cross-tenant leakage: tenant-scoped keys, row-level policy, negative isolation tests.
- Over-retention: retention/expiry policy and auditable archive.
- Popularity feedback loop: usage affects utility only, never factual confidence.
- Memory poisoning: provenance, source trust, corroboration, rate limits, and review gates.

## 12. Evaluation and acceptance gates

Do not promote based on retrieval hit rate alone. Compare against a no-memory baseline and a vector-only baseline using the same model, tasks, context budget, and data.

### Correctness
- Fact/decision retrieval precision and recall.
- Temporal validity accuracy (current vs historical).
- Contradiction detection and correction propagation.
- Causal-edge precision, recall, and unsupported-causality rate.
- Provenance completeness and source-version correctness.
- ACL isolation and stale-cache denial tests.
- Task-state resume correctness.

### Efficiency
- Tokens loaded per task and percentage of irrelevant tokens.
- p50/p95 retrieval and materialization latency.
- Cache hit rate weighted by actual cost saved.
- Embedding, graph expansion, serialization, and provider-prefill cost.
- Memory footprint and invalidation cost.
- End-to-end task success per token and per second.

### Robustness
- Paraphrase and entity-alias retrieval.
- Long-gap recall and time-shifted queries.
- Superseded-rule and correction scenarios.
- Missing-parent and missing-evidence scenarios.
- Adversarial prompt injection in stored documents.
- Cross-tenant and revoked-permission cache tests.
- Cold-start, cache churn, and high-fan-out graph tests.

### Initial release gates
1. No cross-tenant or unauthorized cache read in the security suite.
2. No stale superseded rule used as current truth in the temporal suite.
3. Every asserted causal edge in the evaluation set has an evidence reference and declared epistemic status.
4. Correction invalidates affected summaries and cache entries within the documented consistency bound.
5. Under a fixed token budget, memory-assisted task quality improves over vector-only and no-memory baselines without increasing unsupported claims.
6. p95 retrieval/materialization overhead is reported on named hardware and a reproducible workload; no unmeasured speedup claims.
7. Ablation demonstrates separate contributions from temporal filtering, causal expansion, importance ranking, and caching.

Thresholds for quality/latency should be set from a pre-registered baseline workload; do not invent pass rates before measuring.

## 13. Implementation sequence

### Phase 0 — Contract and instrumentation
- Define entity/edge schemas, status enums, time semantics, ACL contract, and event audit.
- Add token/byte/cost telemetry.
- Freeze baseline datasets and evaluation splits.

### Phase 1 — Correct durable memory
- Implement canonical entities, provenance, versions, corrections, temporal validity, and contradiction handling.
- Implement lexical/structured retrieval; vector index remains optional.
- Add live conversation/task-state ingestion with explicit retention classes.

### Phase 2 — Dynamic ranking and progressive load
- Add task-conditioned scoring and strict token budget.
- Add causal-neighborhood expansion with evidence gating and fan-out caps.
- Add context materialization with source/version references.

### Phase 3 — Four-level cache
- Implement L0–L3 separation, dependency-aware admission/eviction, and invalidation.
- Add per-read ACL revalidation and cache isolation tests.
- Benchmark cold/warm paths and cache churn.

### Phase 4 — Feedback and training bridge
- Add usefulness/outcome feedback without truth-by-popularity.
- Add approved-memory export with lineage and leakage-safe splitting.
- Run ablations and independent reproduction before promotion.

## 14. Decision boundaries

- Architecture direction: causal + temporal + importance-aware memory with load-on-use.
- Scoring weights: provisional; tune only through controlled held-out experiments.
- Causal claims: evidence-gated; temporal precedence is not causality.
- Cache: performance optimization only; never source of truth or authorization.
- Context: each LLM call still consumes its own materialized context; no cross-agent token-sharing claim.
- Training: memory data is not automatically training data.
- Promotion: PROPOSED → IMPLEMENTED → UNIT-TESTED → INTEGRATION-TESTED → MEASURED → QUALITY-VALIDATED → ACCEPTED. These states must never be conflated.

## 15. Minimum first implementation API

The first runtime contract should expose:
- memory_search(query, filters, budget, purpose)
- memory_get(memory_id, version_pin, purpose)
- memory_write(entity, evidence, idempotency_key)
- memory_link(source_id, target_id, typed_edge, evidence_refs)
- memory_correct(memory_id, replacement, authority, evidence_refs)
- memory_archive(memory_id, retention_reason)
- memory_conflict_mark(memory_ids, conflict_type, evidence_refs)
- memory_materialize(handles, token_budget, purpose)
- memory_feedback(memory_id, outcome, usefulness, evidence_ref)

All APIs must be tenant/domain scoped, idempotent where applicable, auditable, and ACL checked. Writes that change permissions, execute external actions, or broaden access require the existing explicit authorization mechanism.


## 16. Implementation status at PR #96

The first executable vertical slice lives in `adgi/causal_memory.py` and is exported from `adgi`. It is a SQLite reference implementation, not yet the final production runtime.

### Implemented in code
- Tenant/domain-scoped versioned entities with source references and content hashes.
- Idempotent exact-payload write retry; changed payload under the same entity key creates a new version.
- Version-pinned typed edges; `CAUSES` cannot be asserted as VERIFIED/SUPPORTED unless an injected `evidence_validator` validates the evidence references for the tenant/domain.
- Valid-time filtering with explicit timezone offsets and decay classes; full transaction-time / `knowledge_as_of` querying remains unimplemented (see §4).
- The current executable direct and graph ranking includes record confidence as an explicit score component, alongside importance, causal value, freshness, reliability, reuse utility, relevance and conflict/counter-evidence signals. Confidence and lifecycle are not yet empirically calibrated; all coefficients remain provisional.
- Bounded graph expansion with deterministic fan-out, exact version joins, endpoint ACL checks, and tenant/domain graph-revision keys so another Runtime instance's committed edge additions invalidate stale local graph-cache views.
- ACL-aware in-process LRU cache; every read rechecks static and optional dynamic ACL, including cache hits.
- Correction, conflict marking, archival, feedback, audit events, and approved-only training export.
- Token counting uses the same allowlisted model-visible memory projection for budget admission and final `tokens_used`. An injected `token_counter` counts the serialized projection envelope and is labeled `injected_projection_token_counter`; without one, CMR uses the UTF-8 byte length of the complete serialized projection envelope as a conservative budget upper bound and labels the result `utf8_byte_upper_bound`. This fallback is a byte-budget unit, not an exact provider-token count. Provider-token parity is established only when the injected counter is the serving provider's actual tokenizer and the full prompt/envelope contract is shared.
- Final retrieval/materialization reloads the canonical exact-version row and rechecks ACL plus current lifecycle/valid-time at the requested `target_time`; cache entries are performance hints only. Historical exact-version `get()` remains available when no current-only/as-of gate is requested. This is not a full bitemporal snapshot store: current lifecycle revocation wins over historical `target_time` reads.

### Mutation authorization boundary (P2 — host gateway required)

The current runtime exposes `write()`, `link()`, `correct()`, `feedback()`, `mark_conflict()` and `archive()` as trusted-internal primitives. They do **not** authenticate an actor or establish mutation authorization for tenant/domain/purpose. In particular:

- `correct(authority=...)` treats the string as audit attribution, not proof of authority.
- `feedback()` accepts an exact handle and outcome but does not independently authenticate the evaluator.
- `mark_conflict()` records evidence references; references are not themselves evidence validation.
- Evidence validation on supported/verified causal edges is a separate injected boundary and does not authorize unrelated mutations.

The current `capability_registry` has no direct memory-mutation capability route. `NLPSystem.capture_memory_candidate()` is a host-internal, scope-resolver-gated path; it is not an authorization gateway for arbitrary callers. Therefore direct mutation APIs must not be exposed to untrusted requests, provider-generated tool calls or external plugins. Actor/role-level mutation authorization is **NOT_IMPLEMENTED** and must be enforced by a future host gateway before any external exposure.

### Not yet implemented or not yet validated
- Full L0/L1/L2/L3 cache hierarchy and dependency-aware cost-optimal eviction; current code has one bounded in-process LRU cache.
- A pluggable semantic-retriever boundary now augments lexical/structured retrieval with version-pinned candidate IDs and scores. The reference runtime still does not bundle an embedding model or vector database; every semantic candidate is reloaded from the canonical tenant/domain store and passes current ACL/time checks.
- Automatic conversation-turn capture/promotion; live-turn retrieval is now optionally integrated into `NLPSystem` through an explicit tenant/domain/subject/purpose scope resolver. It does not auto-promote user utterances to active memory.
- A production evidence resolver backed by canonical evidence records; the validator is an injected boundary.
- PostgreSQL/RLS + Redis production storage adapters; current persistence is SQLite.
- Leakage-safe TRAIN/VALIDATION/SEALED_TEST assignment for training exports; export is approval-gated and lineage-bearing but not a corpus-splitting system.
- Real tokenizer/provider context accounting unless the caller injects the matching tokenizer counter.
- GPU/80-layer/600KiB performance or quality measurements.

These gaps must remain visible in release notes and acceptance reports. A module import or passing unit test does not mean that live conversation retrieval, Transformer integration, production scaling, or training quality has been accepted.


### Graph-ranking calibration protocol (weights remain provisional)

The current direct score uses provisional weights I=.18, C=.18, F=.14, R=.17, confidence=.10, U=.08 and Q=.15, plus a conflict penalty. The graph-only score uses I=.25, C=.22, R=.17, confidence=.12 and edge strength=.24, then applies freshness. Edge strength combines edge confidence, epistemic-status weight and edge-type priority (including explicit counter-evidence priority for `CONTRADICTS`). These coefficients are engineering priors, not learned or validated optima.

Before tuning or promoting them:
1. Build a human-judged retrieval set with query, relevant nodes, irrelevant nodes, required prerequisites, and counter-evidence. Group splits by project/domain and entity lineage so near-duplicate versions cannot cross splits.
2. Freeze the same token budget, hop/fanout limits, and latency target for all candidates.
3. Compare: direct lexical only; current graph score; each single feature ablation; edge-strength only; no freshness; random-ID fanout baseline; and a pairwise-trained ranker.
4. Tune only on training judgments; choose using validation NDCG@k, recall of required prerequisites/counter-evidence, precision, and task success per token. Keep a final untouched test split.
5. Calibrate evidence confidence separately by epistemic status using Brier score/ECE and reliability diagrams. Do not mix confidence calibration with node importance.
6. Report p50/p95 latency, graph expansion count, token usage, and result quality together. Reject a quality gain that exceeds the fixed compute/token budget or increases unsupported causal claims.

No coefficient should be called optimal until this protocol has been run and independently reproduced.


## 14. Implementation reality and evidence boundary (2026-12-16)

This section supersedes any implication that the whole specification is either wholly proposed or production-complete. The current PR #96 vertical slice implements a meaningful subset; the following boundaries are deliberate.

### Implemented in the current PR branch (source-level inventory; not a test-pass claim)

- SQLite-backed, version-pinned memory entities and typed causal/evidence edges.
- Current ACL re-checks on reads, including cache hits; evidence revalidation for VERIFIED/SUPPORTED edges.
- Valid-time filtering plus a recorded-at future-knowledge guard. Full transaction-time / `knowledge_as_of` reconstruction is not implemented.
- Hybrid candidate generation through lexical matching and an optional semantic-retriever callback. The callback is bounded; canonical tenant/domain lookup, ACL and time checks remain authoritative.
- Bounded graph traversal, ranked fan-out, exact version-pinned endpoint handling, edge deduplication, and aggregate serialized-payload token accounting.
- L0 request-local working set, L1 byte/entry-bounded hot payload cache with provisional value-density admission and decaying reuse observations, L2 causal-neighborhood metadata cache, and L3 SQLite persistence.
- Live NLP retrieval/context injection, memory-tail eviction before recent dialogue, source-turn provenance checks, and review-gated PENDING/VERIFYING capture.
- Explicitly approved training export and deterministic lineage/source/causal-group-aware train/validation/test partitioning.

### Not implemented or not proven

- No claim that a new ADGI foundation model has been pretrained or that retrieved memories are shared across separate provider calls.
- No full bitemporal transaction-history query contract.
- No learned or empirically optimal ranking/cache weights. The executable direct and graph scores include confidence and explicit counter-evidence signals; coefficients remain provisional and differ from the seed formula in §5 until held-out calibration is completed.
- No measured production-scale latency/throughput result. Direct lexical retrieval currently scans eligible rows and tokenizes candidate text in Python; graph and semantic candidate bounds do not bound this direct-scan cost. A scalable lexical index (e.g. SQLite FTS5 with migration/consistency tests, or an external candidate index) is a priority, while SQL/ACL/temporal checks remain authoritative.
- No distributed cache invalidation/coordination, provider-side shared state, or atomic cross-store conversation+memory commit.
- No retrieval-judgment benchmark results or trace-replay evidence establishing ranking/cache superiority.

### Frozen retrieval benchmark protocol

Before changing score coefficients, create a versioned judgment corpus with at least these query families: direct fact/decision lookup, paraphrase/alias, temporal/current-vs-historical, correction/supersession, causal prerequisite/consequence, SUPPORTS, CONTRADICTS/counterexample, low-confidence hypothesis, ACL/tenant exclusion, and intentionally unanswerable query.

Each judgment must identify query ID, task family, target time, authorized scope, relevant exact memory-version handles, graded relevance, required counter-evidence handles, and expected abstention/denial behavior. Keep the judgment source lineage and annotator/adjudication notes.

Split by connected leakage groups, not individual rows: shared entity/version lineage, source document/turn, near-duplicate content fingerprint, and causal component must remain in one partition. Freeze the corpus fingerprint, split manifest, seed, tokenizer/provider version, retrieval configuration, and query set before tuning. Report denominators and excluded/ambiguous/abstained examples for every metric.

Compare at least:
1. Current executable ranking baseline.
2. Confidence ablation.
3. Lifecycle/epistemic-status ablation.
4. Causal expansion disabled.
5. Contradiction-aware edge prioritization disabled.
6. Lexical-only vs semantic-only vs hybrid candidate generation.
7. No-memory and vector-only baselines where the same downstream model/task can be held constant.

Report Recall@1/5/10, nDCG@5/10, MRR, contradiction/counter-evidence recall, stale-version retrieval rate, unauthorized-disclosure count (must be zero), low-confidence top-1 error rate, abstention precision/recall, serialized token/byte cost, p50/p95 retrieval and materialization latency, and end-to-end task success. Use paired query-level comparisons and confidence intervals; do not tune on the final test partition.

### Cache trace-replay protocol

Capture privacy-safe traces with exact memory version, payload byte size, request timestamp, cache hit/miss, backend read/embedding/serialization latency, invalidation event, and task-level usefulness. Replay the same trace and byte/entry budgets against:
- LRU;
- LFU;
- current density admission/eviction;
- density plus decayed reuse;
- a cost-aware policy using measured miss cost and invalidation risk.

Report hit rate and, more importantly, backend milliseconds saved, bytes resident, churn/evictions, stale-hit prevention, and useful-hit rate. Use a chronological warm-up/evaluation split so future accesses never influence past admission decisions. Do not call a policy cost-optimal unless it wins on held-out traces under predeclared objectives.

### Current validation gate

Source inspection and test inventory are not execution evidence. A valid release record must bind compile, focused CMR/NLP/training tests, full ADGI tests, and any 80-layer/600KB integration tests to the same exact commit SHA, with Python/runtime version, command, pass/fail/skip counts, duration, workflow run IDs, and complete failure artifacts. A workflow named for Transformer integration is not a substitute for these suites. Keep PR #96 Draft/unmerged until the required gates and trust-boundary review are complete.


## 17. Native Transformer memory path — implementation boundary

The native Transformer already has an LCSI typed cognitive-state encoder and gated cross-attention path (`enable_lcsi=True`, `cognitive_state_input_ids`, `cognitive_state_mode="cross_attention"`). This provides a model-internal route for memory vectors to influence hidden states without placing every memory token in the causal text prefix.

The CMR runtime is **not yet connected** to that path. The current NLPSystem provider path and native model serving path remain separate. The proposed adapter contract, record semantics, masking, compute controls and acceptance tests are specified in [CMR → Native Transformer Memory Bridge v1](cmr-native-transformer-memory-bridge-v1.md). Do not conflate an existing model-side primitive with a live end-to-end CMR-to-native-model integration.
