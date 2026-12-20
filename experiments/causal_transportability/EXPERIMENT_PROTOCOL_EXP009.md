# CT-EXP-009 Protocol — Factorial Nuisance Correctness and Cross-Fitting

## Research question

Under multivariate Gaussian covariance shift, separately identify:
1. protection supplied by a correctly specified outcome nuisance when the density-ratio nuisance is misspecified;
2. protection supplied by a correctly specified density ratio when the outcome nuisance is misspecified;
3. behavior when both nuisance models are misspecified;
4. finite-sample behavior of ratio-only, outcome-only and joint cross-fitting;
5. the contrast between augmented doubly robust estimation and a ratio-dependent weighting-only estimator.

This experiment is explicitly designed to close the interpretation limitations found in CT-EXP-008.

## Frozen data-generating process

- Four-dimensional, zero-mean Gaussian source and target covariates.
- Source covariance: unit marginal variances and equicorrelation 0.35.
- Moderate target covariance: marginal variances (1.2, 0.9, 1.1, 0.8), equicorrelation 0.45.
- Severe target covariance: marginal variances (1.8, 0.65, 1.5, 0.7), equicorrelation 0.30.
- Scenarios: moderate and severe with nS=nT=2,400; severe with nS=700,nT=2,400.
- Source treatment randomized at P(A=1)=0.5.
- Outcome baseline and treatment effect are exactly the CT-EXP-008 quadratic DGP; outcome noise is independent Gaussian SD 1.
- Target truth is scored using an independent 250,000-draw Monte Carlo oracle. Oracle outcomes and treatment effects are never estimator inputs.

## Factorial model specifications

Density-ratio nuisance:
- LINEAR: logistic domain classifier with [1,X1,...,X4], deliberately misspecified for covariance-shift Gaussian log density ratios.
- QUADRATIC: logistic domain classifier with intercept, all four linear terms, four squares and six pairwise interactions; this contains the exact Gaussian log-density-ratio functional form.

Outcome nuisance:
- LINEAR: arm-specific [1,X1,...,X4] regression, deliberately misspecified because the true treatment effect contains squares and an interaction.
- QUADRATIC: arm-specific regression with intercept, linear terms, squares and pairwise interactions; contains the true conditional mean.

Estimator:
- AIPW/DR target ATE with source randomized propensity fixed at 0.5.
- Hájek inverse-odds weighted difference in arm-specific means (IPW), a ratio-dependent comparator that does not use outcome regression.

Fitting modes:
- Ratio fitting and outcome fitting are independent factors: IN_SAMPLE or FIVE_FOLD_CROSSFIT.
- For AIPW, run all four combinations: ratio in-sample/outcome in-sample; ratio cross-fit/outcome in-sample; ratio in-sample/outcome cross-fit; both cross-fit.
- For IPW, vary ratio fitting only. Do not duplicate IPW rows for irrelevant outcome-model settings.
- Cross-fitting must be genuinely out-of-fold for the corresponding nuisance. In each fold, ratio training excludes the held-out source and target fold; outcome training excludes the held-out source fold. Predictions for source residuals and target plug-in means are out-of-fold.
- Bootstrap duplicates of an original sampling unit must remain in the same fold. Source and target unit identities are separate namespaces.

## Repetitions and seed

- 30 outer replicates per cell.
- 30 two-sample nonparametric bootstrap resamples per outer replicate: resample source rows and target rows independently with replacement; source treatment assignments remain attached to their sampled source units and are not separately stratified by treatment arm.
- Five folds.
- Seed: 20261230.
- Full bootstrap refits every nuisance model under the exact same estimator and fitting mode used by its point estimate.
- No weight clipping or stabilization in the primary estimator.

## Metrics

For every estimator/specification/fitting cell:
- bias, RMSE;
- empirical 95% percentile-bootstrap coverage and mean interval width;
- median raw untruncated ESS and maximum raw weight;
- fraction of outer replicates with raw ESS<100 (benchmark diagnostic only);
- bootstrap success rate.

Report the full factorial cell identity. Do not average across different nuisance correctness or fitting modes. Coverage is coarse and descriptive at 30 outer replicates; it is not a calibrated guarantee.

## Pre-registered interpretation rules

1. AIPW consistency can be supported by either a correct ratio nuisance or a correct outcome nuisance, subject to the randomized treatment and regularity assumptions. The both-wrong cell is the critical negative control.
2. IPW depends on the ratio nuisance; a misspecified ratio should generally induce bias under this DGP.
3. A correct nuisance specification does not guarantee best finite-sample RMSE; compare bias and variance separately.
4. Ratio cross-fitting and outcome cross-fitting are distinct treatments. Never label ratio-only cross-fitting as full AIPW cross-fitting.
5. Full cross-fitting is not presumed superior; evaluate its finite-sample variance and interval behavior.
6. Raw ESS is computed before any transformation. Bootstrap coverage cannot clear a raw-overlap abstention gate.
7. ESS<100 is a benchmark-only diagnostic, not a production threshold.
8. Monte Carlo target truth is approximate; all results remain synthetic and cannot establish external validity.

## Acceptance and invalidation

- Exact runner Git blob must be checked in the cloud job before execution.
- Compile and all focused tests must pass before simulation.
- All requested cells must be present; no silent omission or selective reporting.
- Any estimator/bootstrap mismatch, cross-fold leakage, or failure to preserve fitting mode invalidates the affected inferential results.
- Retain failed runs/artifacts for audit; only the final corrected exact-source run may support the report.
- Artifact must include aggregate summary and cloud provenance; because outer-level raw rows are needed for independent recalculation, the workflow should upload the row-level result JSON as well as summary/provenance.

## Scope

Synthetic benchmark only. No confounding, concept shift, missingness, non-Gaussian support, real-world data, production thresholds, production authorization or implementation-freeze claim.

## Numerical handling clarification

The primary runner does not clip or cap the domain-classifier linear predictor. Logistic probabilities used internally by Newton optimization are evaluated with a branch-stable sigmoid; density ratios are computed from raw exponentiated logits with the applicable source/target sample-count correction. No fitted-logit cap, probability clipping, weight clipping, stabilization, trimming, or winsorization is applied. Exponential overflow or any non-finite/non-positive raw weight is an explicit estimator/bootstrap-fit failure and remains in the predeclared denominator.

## Stable odds computation and overflow semantics

The domain-classifier linear predictor is `eta(x)`. The density ratio is computed directly as `exp(eta(x)) * n_source/n_target`, rather than converting eta to a probability and back to odds. Logistic probabilities used internally for Newton optimization are evaluated with a branch-stable sigmoid; no finite logit cap, probability clipping, weight clipping, trimming or winsorization is applied. If exponentiation overflows or produces a non-finite/non-positive raw weight, that estimator/bootstrap fit is recorded as a failure rather than silently capped. This makes the no-clipping statement operationally testable.

## Paired outer-replicate reuse

Within each scenario and outer-replicate index, generate source/target samples and the independent target-truth oracle exactly once. Reuse that immutable tuple across every factorial estimator/model/cross-fitting cell. Each cell retains its own deterministic fitting/bootstrap seed. This paired design avoids unnecessary repeated oracle simulation and ensures cell comparisons use exactly the same sampled data and target-truth realization. The reuse is computational only; it does not share fitted nuisance parameters or bootstrap resamples across cells.

## Population-level double-robustness identity (frozen interpretation)

Let \(\mu_a(x)=E[Y\mid A=a,X=x,S=1]\), \(m_a(x)\) be the probability limit of the fitted outcome nuisance, \(w^*(x)=dP_T(x)/dP_S(x)\) the true density ratio, and \(w_0(x)\) the probability limit of the fitted ratio. Treatment propensity \(e(x)\) is known and correctly fixed at 0.5. Define \(\delta_\tau(x)=[m_1(x)-m_0(x)]-[\mu_1(x)-\mu_0(x)]\).

The population AIPW functional is
\[
\Psi(w_0,m)=E_T[m_1(X)-m_0(X)] + E_S\{w_0(X)[(\mu_1-m_1)- (\mu_0-m_0)]\}.
\]
Since \(E_T[g(X)]=E_S[w^*(X)g(X)]\), its exact nuisance-limit bias is
\[
\Psi(w_0,m)-\psi_T = E_S[(w^*(X)-w_0(X))\,\delta_\tau(X)].
\]

Consequences:
- If the outcome contrast is correct (\(\delta_\tau=0\)), the population bias is zero for any integrable ratio limit, provided the target plug-in expectation is well-defined.
- If the density ratio is correct (\(w_0=w^*\)), the population bias is zero for any integrable outcome limit.
- If both are misspecified, bias is their signed product integrated over the source covariate distribution; cancellation can occur accidentally, so a near-zero estimate does not prove either nuisance correct.
- IPW has no outcome-regression augmentation and does not inherit this double-robustness identity.

This identity assumes source conditional outcome mechanisms transport to the target for the specified treatment versions, correct treatment propensity, source-target covariate absolute continuity on the target support, consistency, no interference, and finite expectations. It does not repair unmeasured effect modifiers, concept shift, treatment-version mismatch, positivity failure, or support gaps.

For asymptotic inference, cross-fitting alone is insufficient. The relevant nuisance-error product must be small (e.g. an appropriate product of L2 errors is \(o_p(n^{-1/2})\)), with finite variance, overlap, fold independence, and regularity conditions. The simulation assesses finite-sample behavior under its DGP; it does not prove these asymptotic conditions.


## Bootstrap interval failure accounting

Every outer replicate remains in the coverage denominator. If fewer than the prespecified minimum number of bootstrap refits succeed and no interval is produced, that replicate is counted as non-covered for the unconditional coverage95 metric. Report `ci_valid_rate` separately. Report `mean_ci_width_valid_only` only over replicates with a valid interval (null if none); it must never be presented without the valid-interval rate. Bootstrap success rate remains the mean successful refit fraction over all outer replicates. Failed fits are retained in raw rows and are not silently dropped. This conservative operational coverage measure is not a nominal-coverage guarantee; it intentionally penalizes estimator/interval unavailability.

## Point-estimator failure accounting

A point-estimator failure (linear algebra failure, raw density-ratio overflow, non-finite/non-positive weight, or invalid fit) must not abort the whole experiment or delete the outer replicate. The raw row records `point_estimator_success=false`, null estimate/bias/ESS/max-weight/CI, and all bootstrap refits unavailable for that row. Summaries report point-estimator success rate; bias and RMSE are explicitly conditional on point-estimator success; ESS and max-weight summaries state their valid-only denominator. Unconditional coverage counts any point-estimator or interval unavailability as noncoverage. The raw rows preserve every planned outer replicate, including failures.

## Cross-fitted domain-classifier prior correction

The domain classifier is trained on the source/target observations remaining after each held-out fold is removed. Its fitted posterior odds therefore encode that training subset's empirical class prior. For held-out source observations in fold k, convert odds to the source-to-target density ratio using the fold-specific multiplier \(n_{S,-k}/n_{T,-k}\), not the full-sample \(n_S/n_T\). In-sample fitting uses \(n_S/n_T\). This distinction matters when source and target sample sizes differ and fold allocations fluctuate. The runner records raw weights without clipping; non-finite results remain explicit estimator failures.

## Bootstrap resampling unit and treatment handling

For each bootstrap draw, source-row indices are sampled with replacement from the full observed source sample and target-row indices are sampled independently with replacement from the full observed target sample. A source row carries its observed \((X,A,Y)\) tuple intact; treatment is not resampled independently and the source draw is not stratified by treatment arm. This is the ordinary two-sample nonparametric bootstrap for the observed source and target samples. Duplicate copies of one original source or target unit are kept in the same cross-fitting fold. This bootstrap targets repeated sampling of both empirical samples under the frozen DGP; its finite-sample behavior must not be conflated with a treatment-arm-stratified or fixed-allocation bootstrap.


## Post-execution wording erratum (does not alter the frozen run)

The original target-covariance shorthand above used “equicorrelation 0.45/0.30.” That label is inaccurate for the matrices constructed by the runner. The source matrix has unit marginal variances and off-diagonal covariance 0.35 (so it is also equicorrelation); the target matrices have marginal variances (1.2, 0.9, 1.1, 0.8) with constant off-diagonal covariance 0.45, and (1.8, 0.65, 1.5, 0.7) with constant off-diagonal covariance 0.30. Their pairwise correlations therefore differ. This is a documentation erratum: the executed matrices, runner and results are unchanged. See `causal-transportability-exp008-exp009-covariance-parameterization-audit-v1.md`.
