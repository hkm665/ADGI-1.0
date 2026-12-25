# ADGI Model and Expert Architecture

Status: target architecture and staged delivery contract. ADGI now contains an implemented Native Transformer and research-scale trained checkpoint history, but this document does not claim a quality-accepted production Transformer/MoE checkpoint or a production external-action dispatcher.

## 1. Three distinct layers

1. **Foundation model architecture**: the neural model behind a LanguageProvider. It may be a dense Transformer, Transformer-based MoE, or another family. ADGI treats it as replaceable.
2. **Model-internal MoE routing**: a router inside the model selects neural expert subnetworks during token computation. This belongs to the model and serving stack; a generic chat-completions API does not expose or control it.
3. **ADGI system-level expert orchestration**: ADGI routes tasks through explicit, versioned domain workflows and specialist capabilities (language understanding, retrieval, planning, code analysis, HR policy analysis, etc.). These are system components with typed contracts, evidence requirements and safety boundaries. They are not neural MoE experts.

OpenAI-compatible transport does not prove that a remote model uses Transformer, MoE, a specific expert count or training method. Architecture metadata must come from a trusted deployment manifest; otherwise it is unknown.

## 2. Target architecture

User / Conversation
→ Replaceable LanguageProvider (dense / MoE / local / hosted)
→ Semantic candidate + provenance + uncertainty
→ ADGI cognitive context (evidence, memory, scope, freshness)
→ Task model (goal, entities, constraints, temporal context, unresolved slots)
→ System expert router (proposal only)
→ Expert workflow / typed capability contract
→ User confirmation when required + authenticated identity + policy/permission gate
→ Execution gate → Runtime → external adapter
→ Observation / result verification / audit
→ Experience evaluation → curated learning candidates

The repository already contains portions of the provider boundary, conversation state, candidate memory bridge, task-model candidate, planning/simulation and typed capability binding. This is a target integration chain, not a claim that every link is complete. Identity-bound confirmation, final authorization, external dispatch and result observation remain gates before side-effecting execution is enabled.

## 3. Provider portability

The existing LanguageProvider abstraction remains the model boundary. Adapters preserve provider/model/deployment version, prompt version, request/response digests, latency and usage/cost where available, timeout and bounded response size, structured-output validation, and explicit failures.

A trusted deployment manifest may declare model family, architecture (dense_transformer, moe_transformer, other, unknown), context limit and structured-output support. These are deployment assertions, not facts inferred from model names. Never infer MoE merely because an endpoint is OpenAI-compatible.

For MoE deployments, record routing telemetry only when the serving API documents it. Do not invent expert IDs, routing weights, activated expert counts or token-level traces.

## 4. System-level expert contract

A specialist is a registered, versioned workflow/capability descriptor, not an unconstrained prompt. Each descriptor declares:
- stable expert/workflow ID and version;
- domain and supported task families;
- typed input/output schemas;
- required evidence and accepted provenance;
- prerequisites, scope and freshness;
- read-only, advisory, simulation-only or side-effecting classification;
- confirmation, identity, policy and permission requirements;
- timeout/resource budget and failure behavior;
- evaluator, test corpus and quality thresholds.

The router returns a ranked routing proposal with reasons, uncertainty and missing prerequisites. It never grants permissions or dispatches. Deterministic policy validates the proposal against the registry. Ambiguous or low-confidence routing asks for clarification or returns alternatives.

## 5. Collaboration and shared context

Experts exchange typed artifacts carrying correlation IDs, schema/version, provenance, scope, timestamps and content digests. Shared context reuses existing ADGI conversation, cognitive, task and run records; do not create per-expert duplicate memory stores.

The orchestrator owns task decomposition, dependency graphs, bounded parallelism, typed handoffs, conflict detection, evidence reconciliation, final independent validation and traceable audit. A specialist cannot promote its own generated claim to verified knowledge.

## 6. Learning and evolution

Distinguish inference-time context from model-weight training:
- retrieval and conversation continuity are not model training;
- accepted, provenance-complete experiences may become curated evaluation/training candidates;
- validation, deduplication, privacy filtering, contamination checks, holdout separation and regression evaluation precede training;
- model updates require reproducible dataset/model/version manifests and measurable held-out improvement;
- never update weights online from arbitrary user text or unverified execution output.

ADGI can improve expert routing and workflows without owning model weights. Native MoE training/fine-tuning is a later research track requiring serving infrastructure, datasets, compute budgets and evaluation evidence.

## 7. Staged implementation and acceptance gates

### Stage A — Stabilize current NLP and binding
Fix and pass focused tests plus full regression. Preserve untrusted semantic candidates, validate schema versions/provenance/digests, and add no execution authority.

### Stage B — Expert registry and routing proposals
Build a typed, versioned registry on existing capability/workflow contracts. Add proposal-only routing. Test ambiguity, unknown domains, low confidence, conflicting experts, stale context and unsupported inputs. Prove deterministic end-to-end routing before connecting external tools.

### Stage C — Expert orchestration
Add dependency-aware orchestration, bounded concurrency, typed handoffs, merge validation and trace IDs. Test retries, partial failures, contradictions, timeouts and idempotency while retaining one source of truth for memory/experience.

### Stage D — Execution authorization and observation
Integrate authenticated principal, durable confirmation, current policy/permission evaluation and replay protection. Reload authoritative task/binding state at dispatch time and revalidate schema/version/digests/scope. Add append-only decisions, result observation and compensation semantics. Side-effecting dispatch stays disabled until all gates are independently tested.

### Stage E — Model and MoE experiments
Benchmark dense and MoE providers behind the same contract on fixed held-out corpora. Compare quality, latency, cost, context handling, safety and task success. Choose by measured results, not branding. Train/fine-tune only if a documented gap cannot be closed through provider selection, retrieval or orchestration.

## 8. Non-negotiable invariants

- Model text, confidence, operation hints and route proposals are never authorization.
- Digests detect content changes; they are not signatures or actor authentication.
- User-supplied identity is not authenticated identity.
- A binding candidate is not a confirmation or dispatch token.
- Missing identity, stale scope, revoked permission, replay, schema drift and policy uncertainty fail closed.
- Simulation is not real-world execution; a tool response alone does not prove the intended world-state change.
- No claim of native MoE, self-training, autonomous execution or production readiness without code, tests and reproducible evidence.

## 9. Current boundary

ADGI has a replaceable LanguageProvider boundary and candidate-oriented NLP/task pipeline, and it also contains a repository-owned Native Transformer implementation with a 12-layer default, dense SwiGLU baseline, opt-in neural MoE, cognitive-context prefix and opt-in LCSI reader. This is an implemented research model path, not a quality-accepted production model: the earlier 2-layer OASST1 pilot failed generation-quality review, and the 12-layer baseline still requires real training and held-out bilingual acceptance. The external provider's architecture remains unknown unless declared by a trusted deployment manifest. System-level expert orchestration remains separate from model-internal MoE; no production external-action dispatcher is claimed.


## 10. First system-router implementation (proposal-only)

The repository now includes `adgi/expert_routing.py` and two Runtime entry points: `nlp_expert_route_proposal` accepts an already prepared candidate, while `nlp_task_expert_route_proposal` loads the exact persisted conversation turn, builds its task candidate, blocks unresolved candidates, and only then proposes expert routes. The first registry contains versioned descriptors for HR policy, software engineering, data analysis, planning/optimization, and research.

Current routing is a deterministic keyword baseline over the user-authored `source_text` of a digest- and provenance-checked task candidate. It deliberately ignores model-generated `operation_hint` and candidate arguments. It returns up to three ranked proposals, matched terms, evidence prerequisites, and one of three outcomes:
- `proposal_ready`: a unique lexical leader exists;
- `needs_clarification`: top scores tie;
- `no_supported_expert`: no registered expert matches.

This is not a trained classifier, embedding router, model-internal MoE router, probability estimate, or final domain determination. Every result requires human review and has no capability ID, execution authority, confirmation, or side effect. Next increments should add a held-out routing corpus, false-positive/false-negative metrics, multilingual paraphrase tests, then a learned semantic router whose outputs remain proposals checked against the same registry and safety gates.


## Bounded expert orchestration and result reconciliation

The first orchestration increment is implemented in `adgi/expert_orchestration.py` and exposed through Runtime capabilities:

- `nlp_expert_orchestration_plan`: accepts a provenance-bound task candidate, its routing proposal, and an explicit list of work items. It recomputes the route from the task candidate and requires the supplied proposal to match exactly (preventing callers from injecting additional experts); rejects unresolved task candidates; validates expert IDs and exact descriptor versions against the current proposal/registry; validates unique work-item IDs and dependency references; rejects cycles; and produces deterministic topological execution waves. The DAG is bounded to 12 work items, and reconciliation accepts no more than one result per planned work item.
- `nlp_expert_result_reconciliation`: validates the orchestration-plan digest and each result's work-item, expert/version, and task-candidate provenance. It preserves conflicting values for the same claim ID instead of selecting a winner, reports missing or invalid work results, and distinguishes evidence-backed claims from unsupported claims.

The work-item decomposition remains explicit input in this increment; the scheduler does not pretend to have generated a semantically correct decomposition. It does not invoke experts or external capabilities. The returned waves are a proposed schedule, not proof that parallel execution is safe. A future executor must enforce dependency completion, bounded concurrency, time/resource budgets, cancellation, retry/idempotency policy, and per-expert isolation.

Reconciliation is not truth certification. Evidence references are caller-supplied identifiers and are not independently fetched or authenticated here. Conflicts require human or independent evidence review. The output remains non-executable with no dispatch authority and no world-state mutation.


## Expert reconciliation resource and structural validation hardening

Result reconciliation now applies explicit resource ceilings: at most 12 planned work items, 64 claims per expert result, 32 evidence references per claim, 128 characters per claim ID, 512 characters per evidence reference, 16 KiB per claim value, 1 MB per result batch, and 256 KiB per plan. It also revalidates the plan structure at reconciliation time rather than trusting a matching digest alone: current orchestrator version, unique work-item IDs, registered expert versions, dependency references, recomputed topological waves, parallelism declaration, and proposal-only execution flags must all remain consistent.

These checks reduce malformed-plan and oversized-result risks; they do not authenticate the producer, independently validate evidence, or establish that a claim is true. Digests remain integrity checks rather than signatures.


Additional reconciliation safeguards now require task-candidate and routing-proposal provenance digests to be lowercase SHA-256 hex strings, and reject duplicate claim IDs within a single expert result rather than allowing repeated entries to inflate or confuse a claim group. These checks complement the size limits above; they still do not authenticate the result producer.
