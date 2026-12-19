# ADGI-CT-EXP-001 — Preregistered synthetic causal transportability experiment

**Protocol version:** 1.0  
**Protocol status:** Frozen before the formal run  
**Experiment class:** Synthetic known-truth simulation; no production data or live intervention  
**Primary question:** Can standardization transport a randomized source effect to a target population when the effect modifier is observed and supported, and does the method correctly refuse structural non-overlap? What failure occurs when effect modification is hidden?

## 1. Hypotheses

- **H1 — observed effect modifier / covariate shift:** conditional treatment effects are invariant given observed binary X; source and target both support X∈{0,1}; target P(X=1)=0.8 and source P(X=1)=0.2. The target ATE is 0.34. Source marginal ATE is 0.16. Standardization should recover 0.34 within Monte Carlo error.
- **H2 — hidden effect modifier:** treatment effect depends on unobserved U, with source P(U=1)=0.2 and target P(U=1)=0.8, while observed X is unrelated to U. The target ATE is 0.42, source ATE is 0.18. An X-only transport estimator cannot identify the shift and is expected to return a misleading assumption-dependent estimate near 0.18. A sensitivity interval over target P(U=1)∈[0.2,0.8] is [0.18,0.42].
- **H3 — structural positivity violation:** source has P(X=1)=0 while target has P(X=1)=0.4. The estimator must refuse point transport; no extrapolation is allowed.

## 2. Data-generating process

For observed modification:

`Y = 1 + 0.2 X + A * (0.1 + 0.3 X) + ε`, with `ε ~ Normal(0,1)` and randomized `A ~ Bernoulli(0.5)`.

For hidden modification:

`Y = 1 + 0.2 X + 0.15 U + A * (0.1 + 0.4 U) + ε`, with `ε ~ Normal(0,1)`, randomized A, and U unobserved by the estimator.

For all scenarios, source outcomes are randomized. Target covariates supplied to the estimator are sampled independently of a separate target randomized oracle sample. The target oracle is evaluation-only and is never passed to the estimator. Thus target input to the estimator is T1 (X-only).

## 3. Frozen design

- Replicates: 200 per scenario.
- Source sample size: 6,000 per replicate.
- Target covariate sample size: 6,000 per replicate.
- Independent target randomized oracle sample size: 6,000 per replicate where applicable.
- Base seed: `20261221`; replicate i uses `seed + i`.
- Estimator: within-X randomized source differences in means, standardized using target empirical P(X).
- Uncertainty: delta-method standard error; nominal 95% normal interval.
- Primary metrics: bias, RMSE, 95% interval coverage, source-naive bias, target-oracle bias, and support rejection rate.
- No model selection, threshold tuning or scenario changes after formal result generation.

## 4. Acceptance criteria fixed before formal run

- H1: absolute transport bias <0.015; RMSE <0.055; nominal 95% interval coverage between 0.90 and 0.99; absolute source-naive bias >0.10; absolute target-oracle bias <0.02.
- H2: transport bias <−0.15; target-oracle absolute bias <0.02; X-only result must be explicitly labelled conditional on an untestable effect-invariance assumption; sensitivity interval must include the known target truth. H2 is a deliberate counterexample, not a model pass.
- H3: support violation rejection rate =1.00; point estimate must be null.

## 5. Leakage and custody boundaries

The estimator receives source (X,A,Y) and target X only. It never receives target oracle (X,A,Y), hidden U, or the known target truth. Oracle outcomes are used only after estimation to validate the synthetic experiment. The code commit, source digest, runtime versions, seed, sample sizes and all replicate records are stored in the result artifact.

This local run is not independently blinded: the experiment operator can inspect the synthetic generator and truth. It is reproducible and preregistered, not an external audit or independent replication. The sealed-test protocol is not represented as an independent custodian.

## 6. Limitations

This is a deliberately small binary-covariate simulation with randomized treatment, no confounding, censoring, missingness, measurement error, interference or multi-source graph identification. H1 validates one standardization case only. H2 demonstrates non-testability of hidden effect modification, not a detector for it. H3 tests exact structural support failure, not near-positivity or finite-sample overlap instability. No empirical external validity claim is made.
