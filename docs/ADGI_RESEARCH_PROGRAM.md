# ADGI research program: from model integration to self-improving intelligence

> **Current execution priority (2026-12-25):** finish the 12-layer Native Transformer natural-language bootstrap, data/training integrity, and held-out Chinese/English quality acceptance first. The cognitive, causal, adaptive-compute and autonomous-research tracks below remain longer-term research directions; they must not displace base language capability work before it passes.

## Research objective

Develop ADGI as a system that can understand tasks, reason with evidence, use memory and experts, design controlled experiments, and improve its own computational mechanisms under measurable constraints. This is a staged research objective, not a claim that current ADGI already has general intelligence.

## Research tracks

### 1. Architecture reverse inference and mechanistic analysis
- Infer bounded structural properties from configs, tensor shapes, source graphs, and operator traces.
- Use activation patching, ablation, input interventions, and causal mediation tests to distinguish competing explanations.
- Report what is observed, inferred, unknown, and not identifiable. Never infer training data or internal semantics from tensor shapes alone.

### 2. Architecture discovery under matched budgets
- Generate Transformer, GQA/MQA, MoE, recurrent/state-space, memory-augmented, graph, and hybrid candidates.
- Compare candidates at matched parameter count, training tokens, optimizer budget, wall-clock, and inference FLOPs.
- Separate architecture search data from validation and sealed test data; freeze candidate and configuration before unsealing.
- Keep a candidate only if it improves a pre-registered primary metric without unacceptable regressions in robustness, calibration, latency, memory, or safety.

### 3. Cognitive-neural integration
- Test whether task, constraint, memory, evidence, expert-result, and review channels contribute causally rather than merely correlating with labels.
- Compare concatenated context, typed embeddings, gated injection, cross-attention, retrieval-augmented memory, and layer-selective routing.
- Test channel swaps, content swaps, neutralization, contradictory evidence, missing evidence, and unseen channel-content combinations.

### 4. Adaptive computation and metacognition
- Allocate depth, tokens, retrieval calls, and expert reviews based on calibrated uncertainty and task complexity.
- Compare fixed compute against adaptive compute at the same average and worst-case budgets.
- Measure quality per FLOP, latency, calibration, and failure detection; prevent confidence alone from authorizing actions.

### 5. Memory and continual learning
- Separate episodic records, semantic knowledge, task state, and procedural skill.
- Test retrieval precision, stale-memory rejection, contradiction handling, temporal validity, forgetting, and catastrophic forgetting.
- Require provenance and source-level support; a retrieved record is not automatically a true claim.

### 6. World models and causal reasoning
- Represent state, action, transition, observation, uncertainty, and counterfactual outcome.
- Test intervention generalization, out-of-distribution transitions, delayed effects, and causal direction.
- Keep simulated outcomes distinct from real observations.

### 7. Autonomous research loop
- Generate competing hypotheses, rank experiments by expected discrimination, pre-register gates, execute experiments, analyze failures, and update the research ledger.
- Preserve negative results and failed seeds. Do not silently relax thresholds after seeing results.
- Require independent replication for major architecture claims.

## Evidence ladder

1. Unit correctness: code and numerical contracts pass.
2. Mechanism evidence: controlled synthetic interventions support a narrow causal claim.
3. Generalization evidence: held-out compositions and distributions pass.
4. Task evidence: real language and reasoning benchmarks improve.
5. Efficiency evidence: gains survive matched compute and parameter budgets.
6. Replication evidence: independent seeds, datasets, and implementations reproduce the result.

A result at one level must not be presented as evidence for a higher level.

## Reporting standard

For every multi-seed experiment, retain per-seed outcomes and report mean, sample standard deviation, min/max, and a 95% confidence interval for the mean. With very small seed counts, intervals are descriptive and uncertainty remains high. Report failed gates and the exact seeds that failed. Do not use a green CI status as a substitute for scientific acceptance.

## Immediate research priorities

1. Diagnose unstable context-factor learning without weakening current acceptance gates.
2. Expand seed count and vary model width/depth, learning rate, and training budget using a pre-registered factorial design.
3. Compare context concatenation against gated and cross-attention injection.
4. Connect the existing experiment lifecycle and sealed-test protocol to architecture candidate evaluation.
5. Only after synthetic mechanisms are stable, evaluate real language understanding on independently held-out tasks.
