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
