# ADGI Cognitive-Neural Fusion Experiment Protocol

Status: executable research protocol. The repository now has a typed cognitive-context prefix path and opt-in cognitive-state interfaces; this protocol's proposed controlled fusion variants and causal ablations have not been fully trained or accepted. A working context path is not evidence of improved natural-language capability.

## 1. Research question

Do typed cognitive signals (task, constraints, memory, evidence, uncertainty, and expert feedback) causally improve neural language-task performance when injected into a model, beyond simply concatenating more text to its prompt?

The experiment must distinguish:
- additional information benefit;
- architectural integration benefit;
- retrieval benefit;
- parameter/compute scaling benefit;
- genuine compositional generalization.

A positive result requires controlled interventions and held-out evaluation. A higher score on examples that directly expose the injected answer is not evidence of cognitive integration.

## 2. Candidate variants

Use one frozen base model family and tokenizer per comparison block.

| ID | Variant | Purpose |
|---|---|---|
| A | Base Transformer | Baseline |
| B | Transformer + serialized cognitive context | Tests information-only benefit |
| C | Transformer + typed gated injection | Tests learned selective integration |
| D | Transformer + cognitive cross-attention | Tests explicit access to structured channels |
| E | Transformer + retrieval/memory router | Tests selective memory access |
| F | Transformer + gated injection + memory router | Tests combined mechanism |

Variant C already exists in `adgi/native_transformer.py`: `context_input_ids` are embedded, added to learned `context_type_embedding`, prepended to the text sequence, and exposed to decoder attention. `adgi/cognitive_context.py` maps six channels; `adgi/native_data.py` builds context-aware batches. Existing scripts `scripts/context_conditioning_experiment.py` and `scripts/context_compositional_experiment.py` implement synthetic multi-seed intervention experiments. These are narrow mechanism tests, not evidence of natural-language understanding. Variants D-G remain proposed until model code, checkpoints, and reproducible runs exist. The current ADGI system-level expert router is not a neural MoE router.

## 3. Typed cognitive representation

Represent each cognitive item with a stable schema:

- channel: task | constraint | memory | evidence | uncertainty | expert_feedback
- content: typed payload, not arbitrary executable text
- provenance: source identifier and source class
- scope: tenant/project/task/user scope as applicable
- valid_from / valid_until: temporal validity
- confidence: calibrated estimate with documented origin, never authorization
- status: candidate | reviewed | accepted | rejected | superseded
- relation: supports | contradicts | qualifies | depends_on
- schema_version and content_digest

Unknown, stale, contradictory, or out-of-scope records must remain explicitly unresolved. Do not silently drop contradictions or promote model-generated claims to accepted evidence.

## 4. Controlled task corpus

Construct a versioned corpus with disjoint train, development, validation, and sealed test partitions. Split by underlying scenario/template and source lineage, not merely by paraphrase, to prevent leakage.

Required task families:
1. Multi-turn reference resolution.
2. Constraint tracking and constraint changes.
3. Evidence-supported answer selection.
4. Contradictory-source detection and abstention.
5. Temporal memory validity and stale-memory rejection.
6. Compositional generalization to unseen combinations of familiar channels.
7. Counterfactual updates after one fact or constraint changes.
8. Error correction after explicit human feedback.

For each item retain:
- raw user turns;
- gold semantic/task representation;
- cognitive records available at each turn;
- expected answer or structured decision;
- required evidence and acceptable abstention;
- scenario/template lineage;
- difficulty and leakage tags.

Keep a sealed test set inaccessible to model selection and prompt tuning. Human review a stratified sample of labels and disagreements.

## 5. Causal intervention matrix

For every evaluated task, run paired conditions:

- Full context: all valid, relevant channels.
- Memory ablation: remove memory while preserving other channels.
- Constraint intervention: change one constraint and verify the decision changes only where logically required.
- Evidence swap: replace supporting evidence with a controlled contradictory item.
- Provenance corruption: mark a source untrusted or out of scope.
- Staleness intervention: expire a previously valid memory.
- Channel permutation: shuffle channel-to-content assignments.
- Contradiction injection: add a conflicting record and require conflict reporting or abstention.
- Neutralization: replace one channel with a type-matched neutral value.
- Unseen composition: combine channels in a pattern absent from training.

Pre-register expected direction of effect for each intervention. Report cases where the effect is absent or reversed. Never interpret a score change alone as causal proof without checking that the intervention changed only the intended variable.

## 6. Fair-comparison controls

Within each comparison block, hold constant:
- base checkpoint and tokenizer;
- training examples and data order;
- optimizer, schedule, and precision;
- maximum training steps and early-stopping rule;
- total parameter budget where feasible;
- training and inference compute budgets;
- context/token budget;
- decoding configuration;
- evaluation examples and scoring code.

If exact parameter matching is impossible, report parameter count and run a second compute-matched comparison. Report both quality at fixed compute and compute required to reach a fixed quality threshold.

Include B as the critical control: C-F must outperform serialized context to establish that architectural integration adds value beyond extra information.

## 7. Metrics

Primary metrics:
- task exact-match / structured decision accuracy;
- evidence-grounded correctness;
- constraint satisfaction;
- contradiction detection and correct abstention;
- compositional generalization accuracy.

Secondary metrics:
- calibration (Brier score and expected calibration error);
- selective risk versus coverage;
- memory retrieval precision/recall;
- stale/out-of-scope memory rejection;
- counterfactual consistency;
- latency, peak memory, tokens, FLOPs or documented compute proxy;
- quality per unit compute.

Report every metric by task family and difficulty. Do not collapse safety failures into an average score.

## 8. Statistical protocol

- Use at least 5 independent training seeds for screening; use 10 or more for a final confirmatory comparison when resources permit.
- Preserve all seed-level results, including failed runs.
- Report mean, sample standard deviation, min/max, and 95% confidence intervals.
- Use paired bootstrap confidence intervals over the same sealed examples for model comparisons.
- Pre-register one primary metric and a minimum practically meaningful improvement before unsealing.
- Correct for multiple comparisons when selecting among many variants.
- Distinguish exploratory findings from confirmatory findings.
- Do not relax gates after inspecting test outcomes.

With small seed counts, confidence intervals are descriptive and uncertainty remains high.

## 9. Failure analysis

Every failure should be classified:
- representation failure;
- retrieval failure;
- integration/gating failure;
- reasoning failure;
- evidence/provenance failure;
- temporal validity failure;
- calibration/abstention failure;
- data leakage or label ambiguity;
- optimization instability;
- compute/resource failure.

For each failure retain the input, cognitive snapshot, model/config version, seed, intermediate trace where available, expected behavior, observed behavior, and minimal reproducible test. Never use hidden chain-of-thought as a required artifact; use structured predictions, evidence references, and externally verifiable traces.

## 10. Acceptance gates

A candidate may advance only when:
1. Unit and schema tests pass.
2. No critical provenance, scope, or stale-memory regression occurs.
3. It beats the serialized-context control on the pre-registered primary metric by the pre-registered meaningful margin.
4. The gain persists on sealed compositional tasks.
5. Counterfactual interventions produce the predicted directional changes.
6. Calibration and abstention do not materially regress.
7. The result survives independent seeds and compute-matched analysis.
8. A reproducible run manifest, checkpoint digest, dataset version, code revision, and evaluator version are retained.

A failed gate is a valid research result. Preserve it and revise the hypothesis, not the threshold.

## 11. Implementation sequence

### P0 — Instrument the existing ADGI pipeline
Export a privacy-filtered, versioned cognitive snapshot from existing task/evidence/memory records. Add schema validation, deterministic serialization, provenance checks, and synthetic intervention fixtures. This is data plumbing, not neural integration.

### P1 — Establish the serialized-context baseline
Build a reproducible dataset adapter and evaluate the frozen provider/base model with identical context/token budgets. Record latency, token usage, outputs, and evaluation metrics.

### P2 — Implement one neural integration prototype
Only after a trainable model backend and reproducible training environment are available, implement typed gated injection as the first prototype. Keep the existing LanguageProvider boundary intact; do not make a hosted chat-completions API pretend to expose internal hidden states.

### P3 — Compare mechanisms
Implement cross-attention and memory routing as separate experimental branches. Run the same corpus, interventions, seeds, and budgets.

### P4 — Confirm and integrate
Promote only a variant that passes all gates. Integrate it behind a replaceable provider/model adapter and preserve fallback behavior.

## 12. Current ADGI boundary and next engineering decision

The repository has conversation/task candidates, cognitive evidence and memory structures, provider abstraction, planning/verification, expert proposal/orchestration contracts, and research/experiment lifecycle concepts. These do not by themselves constitute a trainable Transformer with internal cognitive injection.

Before P2, inventory the actual trainable model code, tensor/parameter ownership, training loop, checkpoint format, tokenizer, dataset pipeline, and available compute. If these are absent, implement or select a reproducible trainable backend first rather than claiming that a hosted inference adapter can be modified internally.

The immediate deliverable is therefore a verified baseline plus an honest capability inventory. The first neural prototype must be small, reproducible, and falsifiable—not a broad rewrite.
