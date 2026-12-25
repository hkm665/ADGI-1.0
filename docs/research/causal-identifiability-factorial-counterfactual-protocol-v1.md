# ADGI causal mechanism research: identifiable factorial and counterfactual protocol v1

**Status:** research protocol; not an empirical result.  
**Parent baseline:** `scripts/context_conditioning_experiment.py`, `scripts/context_compositional_experiment.py`, and the five-seed Native Transformer workflow from PR #316.  
**Research priority:** causal mechanism identification, intervention, counterfactual prediction, and mechanism-change validation. LCSI placement is a supporting architecture variable only.

## 1. Preserve the historical baseline

Do not rewrite or overwrite the historical scripts, artifact, or report. Preserve the original five seeds (1729, 2718, 31415, 42424, 65537), 1,200-step training schedule, five historical training conditions, and six historical evaluation conditions as a frozen reference.

The original conditioning experiment has a confound: task/content and channel are deterministically paired. Its intervention score also compares predictions against the pre-intervention gold label. Thus the old swap accuracy is a cue-following diagnostic, not counterfactual correctness. The original compositional experiment recomputes intervention labels, but trains on all four combinations, so it does not establish held-out-combination generalization.

## 2. Primary estimand: independent factors and interaction

Define two independently assigned causes:
- (C): content/mechanism identity;
- (H): context channel/source identity.

Do not derive one from the other. Randomize them independently within every split and seed. Ensure all factor levels occur across multiple values of the other factor.

For a binary outcome encoding, pre-register the structural response:
[
Y(c,h)=eta_0+eta_C c+eta_H h+eta_{CH}(c h)
]
where the interaction is the difference-in-differences:
[
Delta_{CH}=[Y(1,1)-Y(0,1)]-[Y(1,0)-Y(0,0)].
]
Use a multi-level version in a separate confirmatory task so that held-out combinations can be tested without leaving a factor level unseen. The training design must be a connected bipartite graph: every content level and channel level appears in training, but a pre-registered subset of cross-pairs is withheld. Report the exact train/test pair graph and verify no held-out pair appears in training or validation.

Do not infer causal effects from accuracy alone. Report predicted outcome contrasts and compare them with the known structural contrasts, including sign and magnitude error for both main effects and interaction.

## 3. Intervention semantics

Every intervention must transform both the observed input and its counterfactual target using the declared structural equation. For each held-out example, store:
- factual ((c,h,y));
- intervention operator and changed factor(s);
- counterfactual ((c',h',y'));
- model prediction (hat y');
- factual and counterfactual prediction errors.

Required interventions:
1. (do(C=c')), channel held fixed;
2. (do(H=h')), content held fixed;
3. joint (do(C=c',H=h'));
4. no-op intervention, which must leave the target unchanged;
5. out-of-support intervention, reported separately and never silently mixed with in-support scores.

A model passes counterfactual evaluation only when it predicts the recomputed (y'), not when it merely changes away from the factual label.

## 4. Training/evaluation split and mechanism generalization

Use disjoint training, development, and test pair graphs. The development graph may select hyperparameters; the held-out test graph is never used for selection. Preserve five acceptance seeds and report every seed independently.

For each seed:
- identical initialization policy, optimizer, update count, token/example budget, and data-order protocol across conditions;
- independent randomization of (C) and (H);
- train only on the declared training pair graph;
- test factual and counterfactual outcomes on held-out pairs;
- report per-factor and per-pair support, not only pooled accuracy.

Add a separate mechanism-change phase: train under structural mechanism (f_1), then switch to (f_2) at a declared boundary while keeping factor marginals and observation format stable. Evaluate immediately before the switch, immediately after without adaptation, and after a fixed adaptation budget. Measure stale-mechanism interference, adaptation speed, and retention of (f_1) on a separate replay probe. Do not combine this phase with the primary static identification result.

## 5. Negative and placebo controls

- **Label permutation:** permute training labels within the declared split while preserving input marginals. The model must not show reliable held-out causal performance.
- **Irrelevant-factor placebo:** provide a randomized nuisance channel independent of the structural outcome; intervening on it must not systematically change predictions.
- **No-op intervention:** apply an identity transform; predictions and counterfactual labels must remain invariant.
- **Sham intervention:** execute the intervention pipeline but preserve the causal variable; this detects evaluation bookkeeping errors.
- **Shortcut audit:** train/evaluate with independently permuted factor assignment seeds and inspect whether IDs, row order, or reserved token identity leak labels.

A negative control failure invalidates the corresponding causal claim even if the primary accuracy gate passes.

## 6. Metrics and uncertainty

Report per seed and aggregate:
- factual exact accuracy and balanced accuracy;
- counterfactual exact accuracy under each intervention;
- predicted main-effect contrasts and interaction difference-in-differences;
- absolute effect-estimation error and sign accuracy;
- held-out pair generalization;
- no-op invariance and placebo effect magnitude;
- label-permutation performance;
- mechanism-change adaptation and retention metrics.

Use seed-level paired differences, confidence intervals, and effect sizes. Five seeds are an initial reproducibility screen, not a guarantee of high statistical power. Show all five seed rows and do not hide failures behind an aggregate mean. Pre-register acceptance thresholds before running the test set.

## 7. Implementation gates

1. Freeze and hash the historical baseline scripts and artifact.
2. Implement the new task generator with independent factor assignment and a machine-checkable split-graph manifest.
3. Implement a single structural-equation function used to create factual labels and recomputed counterfactual labels.
4. Add unit tests for independence, split disjointness, graph connectivity, exact intervention targets, no-op invariance, and negative-control behavior.
5. Add a new experiment entry point and artifact schema; do not change the historical baseline script in place.
6. Run a small deterministic contract test first. Only after it passes, run the five-seed cloud experiment on Get Hope Actions.
7. Preserve all per-seed predictions, pair manifests, intervention traces, runtime metadata, and summaries as artifacts.

## 8. Interpretation boundary

This is controlled synthetic mechanism research. Passing it demonstrates recovery of a specified synthetic structural mechanism under the tested distribution; it does not establish real-world causal understanding or natural-language causal reasoning. Real-world claims require separately sourced observational/interventional datasets, explicit assumptions, and domain validation.

LCSI, memory-reader placement, model depth, and compute optimization may support these experiments, but none is a substitute for identifiable causal variables, valid interventions, correct counterfactual labels, or mechanism-stability evidence.
