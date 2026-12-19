# ADGI-CT-EXP-002 — Preregistered estimator comparison under overlap stress

**Protocol version:** 1.0  
**Status:** Frozen before formal run  
**Class:** Synthetic known-truth simulation; no production data/intervention  
**Seed:** `20261223`; replicate i uses seed + i  
**Replicates:** 200 per scenario

## 1. Question

Compare standardization, inverse-odds weighting (IOW), and a transported doubly robust (DR) estimator under a shared target ATE, with increasing source/target covariate shift and measurement error. Evaluate both statistical performance and an explicit abstention gate.

## 2. Data-generating process

True effect modifier (Z) is continuous. Treatment is randomized in the source with (P(A=1)=0.5).

`Y = 1 + 0.8Z + 0.5Z² + A(0.1 + 0.3Z²) + ε`, `ε ~ N(0,1)`.

The target estimand is `ATE_T = 0.1 + 0.3 E_T[Z²]`. For (Zsim Beta(a,b)), (E[Z²]=a(a+1)/((a+b)(a+b+1))). Target outcomes are never supplied to estimators.

The observed modifier is `Z_obs = clip(Z + η, 0, 1)`, `η~N(0,σ²)`. Estimators see only Z_obs; true Z and target truth are evaluation-only.

## 3. Frozen scenarios

| Scenario | Source Z | Target Z | n_source | n_target | Measurement noise SD |
|---|---:|---:|---:|---:|---:|
| moderate_shift | Beta(2,2) | Beta(4,2) | 6,000 | 6,000 | 0 |
| severe_shift | Beta(2,5) | Beta(5,2) | 6,000 | 6,000 | 0 |
| severe_shift_small_source | Beta(2,5) | Beta(5,2) | 1,000 | 6,000 | 0 |
| measurement_error | Beta(2,2) | Beta(4,2) | 6,000 | 6,000 | 0.20 |

## 4. Estimators

1. **Standardization:** fit a linear treatment-effect model in observed Z and average predicted conditional effects over target Z_obs.
2. **IOW:** estimate target/source selection odds from pooled domains using `[1, log(Z_obs), log(1-Z_obs)]`; apply odds weights to randomized source treatment/control outcomes.
3. **DR:** average source outcome-regression contrasts over target Z_obs, plus weighted source residual correction using the same estimated selection odds and known treatment propensity 0.5.

No weight clipping or winsorization is used in the primary analysis. Report weight ESS and maximum weight.

## 5. Abstention gate

A shared transport gate abstains when estimated source-weight effective sample size is below 100, or the selection model fails to converge. Candidate estimates remain in the artifact for diagnosis but must not be represented as decision-ready transport estimates when the gate abstains.

This ESS=100 rule is an experimental operating threshold for this benchmark, not a universal statistical constant. The threshold is frozen and not tuned on the formal run.

## 6. Metrics

For every method/scenario: bias, RMSE, nominal 95% interval coverage, mean interval width. For overlap: median and 10th percentile ESS, median maximum weight, abstention rate and selection-model convergence rate. Preserve all replicate-level outputs.

## 7. Preregistered criteria

- **Moderate shift:** each estimator has absolute bias <0.015, RMSE <0.05 and nominal interval coverage between 0.90 and 0.99.
- **Severe shift:** report the observed ESS distribution and estimator instability. The abstention gate must trigger in at least 60% of replicates if median ESS is below 100. No claim of point-estimate reliability is permitted solely because an interval covers the truth.
- **Severe shift / small source:** if median ESS is below 100, abstention must trigger in at least 90% of replicates.
- **Measurement error:** treat as an assumption-violation stress test. Report all metrics; do not claim the estimators can detect unknown measurement error from observed data alone. No pass criterion for unbiasedness is imposed.

## 8. Leakage, custody and limitations

The estimator receives source `(Z_obs,A,Y)` and target `Z_obs` only. True Z and target truth are evaluation-only. This is a local, non-blinded synthetic experiment; it is not an independent replication or external validation.

The DGP has randomized source treatment and no treatment confounding. It does not cover multi-source graph identification, censoring, missingness, interference, nonlinear nuisance learning beyond the specified misspecification, or real-world external validity. Plug-in normal intervals may be unreliable under extreme weights. The gate is not a production safety threshold.
