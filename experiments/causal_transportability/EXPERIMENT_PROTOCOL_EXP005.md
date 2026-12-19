# ADGI-CT-EXP-005 — Cross-fitting and uncertainty calibration

**Status:** Frozen before cloud execution.  
**Seed:** 20261226.  
**Formal run:** 100 replicates per scenario; 60 stratified bootstrap resamples per replicate; 3 scenarios.

## Question
Does cross-fitting improve finite-sample behavior of a doubly robust transport estimator, and do influence-function normal intervals or full-pipeline bootstrap percentile intervals achieve reliable coverage as transport weights become heavy-tailed?

## Data-generating process
Source treatment is randomized with P(A=1)=0.5. Source and target modifier X follow scenario-specific Beta distributions. Outcome:
Y = 1 + 0.8X + 0.5X² + A(0.15 + 0.35X² + 0.10 sin(2πX)) + Normal(0,1).
Target ATE is the integral of the known treatment-effect function under the target Beta distribution, evaluated by fixed numerical quadrature.

## Scenarios
- Moderate: source Beta(2,2), target Beta(4,2), nS=nT=2,500.
- Severe: source Beta(2,5), target Beta(5,2), nS=nT=2,500.
- Severe + small source: same distributions, nS=800, nT=3,000.

## Estimator and deliberate isolation
The estimator is an augmented inverse-odds weighted / doubly robust target ATE:
mean_target(m1(X)-m0(X)) + mean_source[w(X){A(Y-m1)/0.5 - (1-A)(Y-m0)/0.5}].
The density ratio w=fT(X)/fS(X) is supplied from the known DGP (oracle) in this experiment. This deliberately isolates outcome nuisance fitting and uncertainty estimation; it does not test learned density-ratio uncertainty. Arm-specific outcome regressions use polynomial degree 6 with a small fixed ridge penalty.

Compare:
1. In-sample nuisance fitting (same source rows fit and residual-corrected).
2. Five-fold cross-fitting: each source residual is evaluated using a nuisance fit that excluded that row's fold; target predictions average fold-specific fits.
3. For cross-fitted estimator, empirical influence-function (HC0-style) normal 95% interval versus a stratified nonparametric percentile bootstrap that resamples source and target separately and refits all cross-fitted outcome nuisance models.

## Metrics
Bias, RMSE, empirical SD, mean estimated SE, normal-IF coverage, bootstrap percentile coverage, interval width, raw weight ESS and raw ESS<100 frequency.

## Preregistered criteria
- Report every scenario; no post-hoc method selection.
- A method is considered coverage-calibrated only if empirical 95% coverage lies in [0.925,0.975] in each scenario; this is a descriptive benchmark criterion, not a universal guarantee.
- If bootstrap coverage is materially worse than normal-IF coverage in a scenario, report it as a failure; do not switch methods after observing results.
- Cross-fitting is not presumed superior; compare bias, RMSE, interval coverage and width together.
- Raw-weight ESS is diagnostic. No cap or bootstrap-derived ESS may clear an overlap abstention gate.

## Limitations
Synthetic randomized source trial; oracle density ratios; one-dimensional Beta shift; polynomial nuisance degree six; fixed five folds; 60 bootstrap resamples; no learned selection model, treatment confounding, high-dimensional covariates, adaptive nuisance selection or real-world validation. This is not a production-readiness experiment.


## Implementation correction before validated rerun (2026-12-20)

The first cloud execution (run 50542040960) completed, but post-run code review found a bootstrap/cross-fitting implementation defect: a single original source observation could be sampled multiple times by the nonparametric bootstrap and its copies could be assigned to different folds, allowing duplicate-unit leakage between nuisance training and held-out residual evaluation. This violates the intended cross-fitting separation. The bootstrap coverage and interval results from that first run are therefore **invalidated and must not be used**. The runner is amended so all bootstrap copies of the same original source sampling unit share one fold; a focused unit test asserts this invariant. The original run and artifact remain retained for audit. The same frozen seed, replicate count and bootstrap count are rerun; this is a correctness repair, not a post-hoc estimator or threshold change. The corrected run supersedes the first run for all reported results.
