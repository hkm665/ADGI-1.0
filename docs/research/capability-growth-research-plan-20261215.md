# ADGI Capability Growth Research Plan (2026-12-15)

Status: research specification; not a claim that the proposed capabilities are implemented or validated.

## 1. Objective

Move beyond a retrieval-only improvement loop and measure whether ADGI gains durable, transferable capability from verified knowledge and experience. Keep the existing Native Transformer and ADGI architecture; add controlled research modules rather than replacing the runtime.

The central distinction is:

- External memory preserves exact, attributable, updateable facts and records.
- Retrieval supplies task-relevant evidence at inference time.
- Parameter adaptation may encode reusable patterns, procedures, and abstractions.
- Evaluation determines whether any of these mechanisms actually improves capability.

No one layer is a substitute for the others.

## 2. Research tracks

### A. Knowledge assimilation

Compare three arms under identical data and evaluation conditions:

1. RAG-only: frozen base checkpoint; retrieve validated evidence.
2. RAG + parameter adapter: frozen base plus separately checkpointed LoRA/adapter trained on approved examples.
3. RAG + adapter + persistent memory: same adapter path, with versioned external memory and explicit memory retrieval.

Keep the base checkpoint immutable. Adapter artifacts must bind to the exact base checkpoint SHA-256, model config, tokenizer metadata, dataset fingerprint, training configuration, and code revision. Rollback must be atomic and must not delete source knowledge.

Do not train arbitrary raw retrieved passages directly into parameters. Only reviewed, licensed, explicitly authorized examples may enter training. Conflicts, stale facts, unknown provenance, and low-confidence extractions remain retrieval-only or quarantined.

### B. Metacognition and uncertainty

Teach and evaluate separate decisions:

- answer from parametric knowledge;
- answer using retrieved evidence;
- retrieve more evidence;
- ask a clarifying question;
- abstain because evidence is insufficient;
- surface conflicting evidence.

Measure calibration, selective risk, coverage, false-abstention rate, and confidence under distribution shift. Confidence must be calibrated against held-out outcomes; model self-reported confidence alone is not evidence.

### C. Error-driven learning

Create a closed loop:

1. detect an error or user correction;
2. classify the failure (knowledge gap, retrieval miss, reasoning error, stale memory, instruction conflict, or evaluator defect);
3. create a minimal reproducible case;
4. obtain independent review and training authorization where relevant;
5. propose a rule, memory, retrieval, or adapter change;
6. run targeted and regression tests;
7. promote only if the change improves target metrics without unacceptable regressions;
8. retain provenance and rollback information.

A user correction is evidence to investigate, not automatic ground truth. Never let a model grade its own output as the sole promotion gate.

### D. Dynamic collaboration

Explore a learned or rule-governed controller that selects among planning, retrieval, reasoning, verification, and memory operations based on task state and budget. Compare it with the current fixed pipeline. Every delegated result must preserve source provenance, authorization decisions, uncertainty, and tool execution trace.

### E. Capability measurement

Build a benchmark matrix with disjoint train, validation, and sealed test partitions. Split by source, scenario family, normalized question, entity/document identity, and content hash to reduce leakage.

Required dimensions:

- factual accuracy and evidence entailment;
- multi-step compositional reasoning;
- counterfactual consistency;
- uncertainty calibration and abstention;
- retrieval recall and ranking quality;
- cross-domain and paraphrase transfer;
- long-context and multi-turn memory;
- temporal freshness and stale-knowledge rejection;
- continual-learning retention and catastrophic forgetting;
- robustness to contradictory, irrelevant, and adversarial evidence.

Report per-domain results and confidence intervals, not only a single aggregate score.

## 3. Experimental protocol

For every experiment:

- pin base checkpoint, tokenizer, corpus, code revision, seeds, hardware/runtime, and configuration;
- use multiple seeds and repeat on at least two materially different runtime environments when feasible;
- tune hyperparameters only on development/validation data;
- keep sealed test labels inaccessible to training, prompt construction, and model-facing evaluators;
- include ablations that remove one mechanism at a time;
- compare against the frozen baseline and the strongest prior accepted checkpoint;
- record latency, token cost, memory footprint, training cost, and rollback cost;
- publish negative results and failed seeds.

A smoke test proves wiring or lifecycle behavior only. It does not prove generalization or capability improvement.

## 4. Promotion gates

A candidate may be called an improvement only when all gates pass:

1. Data gate: provenance, license, review, authorization, deduplication, and split isolation pass.
2. Integrity gate: base checkpoint is unchanged; adapter and dataset hashes verify.
3. Functional gate: targeted unit and integration tests pass.
4. Quality gate: sealed metrics improve on pre-registered primary outcomes.
5. Safety gate: unsupported claims, false confidence, privacy leakage, and stale-fact acceptance do not regress beyond pre-registered tolerances.
6. Transfer gate: at least one held-out domain or scenario family demonstrates transfer, not merely memorization.
7. Operations gate: rollback, audit, version pinning, and resource budgets are tested.

If a gate is not measured, report it as unknown rather than passed.

## 5. Immediate implementation sequence

1. Add a benchmark manifest and immutable experiment-run manifest.
2. Add a unified evaluator report that joins retrieval, answer evidence-use, uncertainty, and transfer metrics without conflating them.
3. Build a controlled adapter-vs-RAG experiment using the existing guarded training lifecycle.
4. Add forgetting and retention tests before enabling repeated incremental updates.
5. Prototype a task controller only after the benchmark can distinguish its contribution from the fixed pipeline.

## 6. Explicit non-goals and cautions

- Do not claim that external knowledge automatically becomes model weights or disappears from context-token cost.
- Do not treat vector similarity as truth, evidence entailment, or authorization.
- Do not automatically merge conflicting memories or overwrite newer knowledge without version and policy checks.
- Do not optimize benchmark scores by weakening gates, tuning on sealed tests, or teaching evaluator patterns to the answerer.
- Do not promote an adapter solely because training loss decreases.
- Do not make a production capability claim from synthetic-only experiments.

## 7. Required reporting format

Every research increment must state:

- exact branch and commit;
- what was implemented versus merely specified;
- changed files and interfaces;
- tests run and exact-head CI result;
- benchmark dataset/version and split;
- baseline versus candidate metrics;
- limitations, failed cases, and remaining risks;
- whether the change is safe to merge, still experimental, or blocked.

The goal is not to maximize the number of modules. The goal is to demonstrate reproducible, durable, transferable capability gains while preserving provenance, security, and rollback.


## 8. Priority integration: Conversation Competence Loop (CCL)

CCL is not a competing architecture or a new parallel business framework. It is the highest-priority integration path for proving that the existing NLPSystem, Native Transformer, cognitive state and business capabilities work together across real multi-turn dialogue.

### 8.1 Existing architecture boundary

Preserve the current flow and ownership:

- Native Transformer / language provider proposes interpretations, semantic frames, discourse updates and natural-language responses.
- NLPSystem and existing semantic/discourse contracts remain the integration surface.
- Cognitive state owns persisted conversation state and provenance.
- Validators and policy layers decide whether proposed state changes are admissible.
- Business capability handlers and tools retain execution authority; model-generated text or frames never grant permission.
- Retrieval and memory provide supporting context, not a replacement for dialogue understanding.

CCL must reuse existing components where possible. Do not introduce a second state store, competing semantic-frame schema, duplicate intent parser, or parallel business orchestration layer.

### 8.2 End-to-end dialogue loop

For each user turn:

1. Read the prior conversation/cognitive state with its provenance and scope.
2. Interpret the new utterance: request, question, correction, addition, withdrawal, negation, hypothetical, quoted speech, refusal, or follow-up.
3. Resolve references and ellipsis against the relevant prior turns and state.
4. Produce candidate semantic frame and narrowly scoped discourse updates.
5. Validate entity references, update scope, source, time, branch conditions, conflicts, and trust level.
6. Apply only admissible updates; preserve unresolved candidates as unresolved rather than guessing.
7. Generate a natural-language answer, or ask one necessary clarification when the ambiguity materially affects correctness.
8. Record answer, accepted state changes, rejected changes, and provenance separately for the next turn.

A user assertion is not automatically a verified fact. A correction changes only the explicitly targeted field or scope. Unmentioned constraints, conditions and temporal boundaries remain intact.

### 8.3 CCL benchmark cases

Create a frozen benchmark with conversation-family-level train/dev/sealed partitions. Group paraphrases and renamings by underlying scenario so they cannot cross partitions.

Required cases:

- references and ellipsis: “那第二个呢”, “按刚才那个方案”, “它的成本是多少”;
- local correction: change one field without deleting unrelated constraints;
- withdrawal and replacement: withdrawn values must no longer act as active constraints;
- conditional branches: preserve “if/otherwise” alternatives without collapsing them into unconditional facts;
- pragmatics: distinguish rhetorical questions, quoted instructions, hypothetical proposals, negated requests and actual commands;
- long-range goal retention: keep the original task objective across intervening turns;
- clarification: ask when necessary, do not ask when context is sufficient;
- user-facing response: produce a relevant natural-language answer, not only a JSON frame;
- trust and conflict: retain user claims as claims and surface incompatible sources.

### 8.4 Metrics

Report structural and user-facing performance separately:

- semantic-frame and discourse-update field accuracy;
- accepted-state-change precision and recall;
- over-broad mutation rate and wrong-reference rate;
- constraint retention and erroneous deletion rates;
- unresolved-reference handling;
- clarification precision/recall and unnecessary-question rate;
- final answer task-completion and intent-match rate;
- evidence support and unsupported assertion rate;
- cross-turn error propagation rate.

Every case report should preserve a trace: input turn, model proposal, validator decision, before/after state diff, final answer, and evaluator labels. Gold state and labels must never enter model-facing context.

### 8.5 Baselines and acceptance

Compare on the same checkpoint, tokenizer, prompts/contracts, context budget and decoding configuration:

1. current provider/runtime baseline;
2. Native semantic-frame provider without persistent state updates;
3. Native provider with validated CCL state updates and next-turn state reads.

A change is accepted only when it improves pre-registered multi-turn outcomes without regressing trust boundaries, constraint retention, natural-language answer quality, or existing business workflows. Include adversarial and counterfactual cases, multiple seeds where stochastic, and sealed scenario families.

### 8.6 Execution order and compatibility rule

CCL takes priority over speculative dynamic-agent orchestration because it directly advances the existing product goal: normal, context-aware, multi-turn communication. First audit the current discourse_updates write/read path and the actual user-facing answer path. Reuse existing APIs; add only missing validators, state transitions and tests. Do not rewrite the architecture based on static speculation.

The other research tracks remain supporting experiments:
- knowledge assimilation improves reusable knowledge while CCL verifies it is applied in dialogue;
- metacognition informs retrieve/clarify/abstain decisions;
- error-driven learning turns adjudicated dialogue failures into regression cases;
- continual learning must preserve prior dialogue and business capabilities;
- dynamic collaboration is deferred until CCL benchmarks demonstrate a need that cannot be met by the current pipeline.

This ordering keeps research subordinate to ADGI's existing architecture and business purpose.
