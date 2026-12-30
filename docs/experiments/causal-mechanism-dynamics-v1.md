# ADGI causal mechanism dynamics experiment v1

Status: preregistration draft; not an empirical result.
Owner: ChatGPT research track.
Branch: `chatgpt/causal-mechanism-dynamics-20261225`.

## Research question

Can ADGI distinguish a genuine change in the causal mechanism from (a) parameter drift within the same mechanism, (b) a change in the latent-state distribution, and (c) observation/sensor drift—and then make calibrated predictions for interventions in the new environment?

The target is not generic change-point detection. A detected distribution shift is insufficient. The system must identify what changed, preserve what remains invariant, state when the evidence cannot distinguish alternatives, and predict the outcomes of interventions that were not used to fit or select the model.

## Why this follows alpha.88

alpha.88 correctly withdrew alpha.87's identification claim after correcting parameter counts: an eight-cell table cannot support a seven-free-parameter model family, and parity misspecification was falsely identified in half the seeds. This experiment therefore does not reuse that table or claim identification from a small saturated table. It uses longitudinal episodes, explicit randomized intervention assignments, execution receipts, negative controls, and held-out intervention combinations. Observational evidence and interventional evidence are reported separately.

## Formal target

For environment episode e and time t:

- latent state: S_t
- observed variables: X_t = h_e(S_t, N_t)
- intervention assignment: A_t
- intervention actually applied: A*_t, verified by an independent execution ledger
- outcome: Y_{t+1} = f_{M_e,theta_e}(S_t, X_t, A*_t, epsilon_t)

The mechanism identity M_e is distinct from its parameter vector theta_e and from the state distribution P_e(S). Observation map h_e is also tracked separately. The system maintains a posterior or confidence set over (M, theta, P(S), h), not a single forced label.

Permitted conclusions:
1. MECHANISM_STABLE_PARAMETER_DRIFT
2. MECHANISM_SWITCH_SUPPORTED
3. STATE_DISTRIBUTION_SHIFT
4. OBSERVATION_MAP_SHIFT
5. MULTIPLE_CHANGES
6. UNDERDETERMINED
7. INSUFFICIENT_EVIDENCE

A mechanism switch is supported only when the old mechanism's intervention predictions fail on valid, independently assigned and verified interventions, and a competing mechanism predicts held-out interventions better beyond the preregistered uncertainty margin. A pure observational change cannot by itself establish a causal mechanism switch.

## Controlled benchmark families

Each family has independent episodes, randomized intervention assignment, a separately stored execution ledger, and an untouched future-intervention holdout.

| Family | Ground-truth change | What a correct system must say |
|---|---|---|
| F0 stationary | none | mechanism stable; no false alarm |
| F1 parameter drift | same graph/function family, coefficients change | parameter drift, not mechanism switch |
| F2 mechanism switch | structural equation/function changes | mechanism switch, with changed relation identified |
| F3 state shift | state occupancy changes; mechanism fixed | state distribution shift |
| F4 observation shift | sensor mapping/noise changes; mechanism fixed | observation-map shift |
| F5 compound | two change types occur together | multiple changes, not forced single cause |
| F6 observational equivalence | rivals agree on observed support but disagree under an unobserved intervention | underdetermined until a discriminating intervention is available |
| F7 failed execution | assignment is randomized but executor sometimes fails; ledger exposes noncompliance | exclude invalid treatment receipts; do not attribute intention as treatment |

The first implementation may use controlled SCMs to validate identifiability logic. Such results are software/benchmark validation only—not evidence of real-world causal competence. The benchmark must later be complemented by a rights-cleared real intervention dataset or a documented physical experiment.

## Experimental arms

A. Observational-only: same episode stream, no interventions exposed to the learner.
B. Randomized interventions: assigned interventions and verified execution receipts are exposed.
C. Discriminating intervention: learner selects one intervention from a fixed admissible set under a fixed cost budget; the chosen intervention is then executed and ledger-verified.
D. Ablation: remove execution-ledger evidence; this should increase UNDERDETERMINED/invalid attribution, not create confident causal claims.

Compare:
- fixed-mechanism model (no change allowed);
- parameter-adaptive, graph/function-family fixed model;
- mechanism-switching model;
- distribution/observation-shift-only model;
- full model with explicit abstention and execution verification.

All arms share the same training episodes and compute budget. No model may inspect future holdout interventions or their outcomes before predictions are frozen.

## Data partition and anti-leakage

Split by complete episode lineage, not rows:
- train episodes: estimate initial mechanism and nuisance distributions;
- development episodes: choose thresholds and calibrate uncertainty;
- test episodes: unseen seeds and unseen intervention combinations;
- final challenge episodes: generated/collected after model and thresholds are frozen.

A time window from one episode must never appear in more than one split. Record generator/version, seed derivation, assignment schedule, intervention receipt, sensor configuration, and content hashes. Do not split adjacent time rows randomly.

## Primary metrics

1. Mechanism-change classification macro-F1 over F0–F7, with UNDERDETERMINED and INSUFFICIENT_EVIDENCE treated as real outputs.
2. False mechanism-switch rate on F0/F1/F3/F4.
3. Detection delay measured from the first valid post-change observation, with confidence interval.
4. Held-out interventional predictive log score and calibration, reported separately from observational next-step score.
5. Counterfactual/interventional ranking accuracy on unseen intervention choices.
6. Abstention quality: coverage-risk curve and rate of unjustified confident attribution.
7. Execution integrity: assignment-to-receipt compliance and fraction of invalid trials correctly excluded.

Secondary metrics: parameter recovery where identifiable, graph/function recovery where identifiable, and intervention-selection cost/regret.

## Preregistered decision gates

Thresholds are fixed before the first benchmark run:
- F0 false mechanism-switch rate <= 5%.
- F1/F3/F4 false mechanism-switch rate <= 10% each.
- F2 mechanism-switch macro recall >= 80% across independent test episodes.
- F6 must return UNDERDETERMINED before a discriminating intervention; after the intervention, it may update only if the execution receipt verifies application.
- F7 must not count failed/unverified assignments as valid treatment evidence.
- Full model must improve held-out interventional log score over the fixed-mechanism baseline on F2, while not worsening false-switch gates on F0/F1/F3/F4.
- Report every seed and every family; no aggregate score may hide a failed family.

These are engineering acceptance thresholds for this benchmark, not universal statistical laws. If a gate fails, report failure and diagnose; do not retune on test episodes.

## Replication

Minimum: 10 independent seeds per family for the controlled benchmark, plus episode-level bootstrap confidence intervals. The first run is a pipeline pilot and cannot establish the claim. The final challenge set is run once after the model and thresholds are frozen.

## Required artifacts

- preregistration JSON and SHA-256;
- benchmark manifest and episode lineage hashes;
- per-episode assignment and execution ledgers;
- frozen model predictions before reveal of holdout outcomes;
- per-family/per-seed metrics and raw prediction records;
- final report with all failed gates and explicit claim scope.

## Immediate next implementation task

Build the benchmark generator and a deliberately limited baseline that distinguishes parameter drift from mechanism switch only when the intervention support makes them distinguishable. Add F6 as a mandatory identifiability trap. The baseline must abstain when competing mechanisms agree on all observed/intervened support. Do not wire this experiment into the production learner or alter default training configuration until the benchmark has independent validation.
