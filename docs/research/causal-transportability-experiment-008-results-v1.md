# ADGI-CT-EXP-008 Results — Multivariate Gaussian Covariance Shift

## 1. Execution provenance

- Branch: `chatgpt/causal-transportability-exp008-20261220` (isolated; not merged or deployed).
- Frozen protocol: `experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP008.md`.
- Runner: `experiments/causal_transportability/run_covariance_exp008.py`.
- Execution commit: `d1fcf99242bd73768bbe1dcaaefb7fe88cfd899c`.
- GitHub Actions run: [50581938923 — SUCCESS](https://github.com/hkm665/ADGI-1.0/actions/runs/50581938923).
- Runner Git blob: `9271c7f897ead91d505b262f068a9fcb6da40401`; the workflow verified the checked-out file against this exact blob before execution.
- Artifact: `17348106904`; SHA-256 `2b5ef8d017448408b0f41e0cfddeda25313ed3c3c8473baff2808b005ceb0cb9`.
- Artifact provenance binds experiment `CT-EXP-008`, execution commit and runner blob, with `verified=true`.
- Runtime: Python 3.12.16, NumPy 2.5.5, Linux x86_64.
- Seed 20261229; 50 outer replicates × 30 full-pipeline bootstrap resamples per model/scenario; five folds.
- Workflow steps all succeeded: checkout, dependency install, exact runner-blob verification, compile, five focused tests, simulation and artifact upload.

The artifact contains the aggregate summary and provenance only. It does not contain every outer-replicate/bootstrap row; therefore the reported aggregates are traceable to the exact run but this artifact alone does not permit a full row-level independent recomputation.

## 2. Design

Four-dimensional zero-mean Gaussian source and target covariates share full support but differ in covariance. Source covariance has unit marginal variances and equicorrelation 0.35. Moderate and severe target covariance matrices alter both marginal variances and correlations. Scenarios use nS=nT=2,400, or nS=700 and nT=2,400 in the small-source case.

Treatment is randomized in source at P(A=1)=0.5. The conditional outcome model is:
- baseline: 1 + 0.2X1 − 0.1X2 + 0.3X3;
- treatment effect: 0.18 + 0.12X1² + 0.10X2² + 0.14X1X2 + 0.08X3;
- independent Gaussian outcome noise with SD 1.

The estimator is augmented inverse-odds weighted target ATE, with arm-specific quadratic outcome regression. Four variants compare linear/quadratic logistic domain classifiers and in-sample/five-fold cross-fit fitting. The quadratic domain feature family contains the exact Gaussian log-density-ratio functional form for zero-mean Gaussian distributions with differing covariance matrices. The linear feature family is deliberately misspecified for that ratio.

## 3. Results

### Moderate covariance shift (nS=nT=2,400)

| Variant | Bias | RMSE | 95% coverage | Mean CI width | Median raw ESS |
|---|---:|---:|---:|---:|---:|
| Linear, in-sample | -0.0034 | 0.0383 | 92% | 0.1515 | 2,392 |
| Linear, cross-fit | -0.0018 | 0.0402 | 92% | 0.1529 | 2,390 |
| Quadratic, in-sample | +0.0015 | 0.0432 | 88% | 0.1523 | 2,085 |
| Quadratic, cross-fit | +0.0023 | 0.0429 | 92% | 0.1605 | 2,071 |

No variant had raw ESS<100 in this scenario.

### Severe covariance shift (nS=nT=2,400)

| Variant | Bias | RMSE | 95% coverage | Mean CI width | Median raw ESS |
|---|---:|---:|---:|---:|---:|
| Linear, in-sample | +0.0019 | 0.0564 | 92% | 0.2076 | 2,393 |
| Linear, cross-fit | +0.0003 | 0.0575 | 88% | 0.2006 | 2,391 |
| Quadratic, in-sample | -0.0112 | 0.0637 | 92% | 0.2339 | 1,079 |
| Quadratic, cross-fit | -0.0156 | 0.0704 | 84% | 0.2466 | 996 |

No variant had raw ESS<100 in this scenario. Quadratic variants had materially lower ESS and higher RMSE in this finite-sample design.

### Severe covariance shift, small source (nS=700, nT=2,400)

| Variant | Bias | RMSE | 95% coverage | Mean CI width | Median raw ESS | ESS<100 rate |
|---|---:|---:|---:|---:|---:|---:|
| Linear, in-sample | +0.0145 | 0.1179 | 88% | 0.3811 | 696 | 0% |
| Linear, cross-fit | +0.0110 | 0.1185 | 88% | 0.3858 | 694 | 0% |
| Quadratic, in-sample | +0.0161 | 0.1156 | 96% | 0.4573 | 315 | 2% |
| Quadratic, cross-fit | +0.0161 | 0.1272 | 94% | 0.6256 | 265 | 6% |

All bootstrap resamples succeeded in all cells.

## 4. Correct interpretation: the DR outcome model changes what this experiment identifies

A critical audit point is that the outcome regression is correctly specified in this DGP: the arm-specific quadratic basis includes the true baseline and treatment-effect terms. The augmented estimator is therefore in a double-robust setting. Under the usual regularity conditions, a correctly specified outcome regression can preserve consistency even when the domain-classifier density ratio is misspecified.

Consequently, this experiment does **not** show that a misspecified linear density ratio is generally as valid as the correct quadratic ratio, nor does it isolate the causal cost of density-ratio misspecification. It measures the finite-sample bias/variance behavior of four nuisance-fitting combinations when the outcome nuisance is correctly specified. In this setting, the lower-dimensional linear classifier can have lower variance than the correctly specified but more parameter-rich quadratic classifier. The quadratic model's theoretical functional correctness does not guarantee lower finite-sample RMSE.

This is the most important design limitation to carry forward. A follow-up must factorially vary outcome-model correctness as well as ratio-model correctness, and include a weighting-only or otherwise ratio-dependent estimator as a diagnostic comparator. It must not choose a winning model from this single outcome-correct cell.

## 5. Findings

1. Correct functional specification of a nuisance model is not equivalent to best finite-sample performance; model complexity can increase variance.
2. Cross-fitting was not uniformly beneficial. In this benchmark it slightly increased RMSE for all four moderate/severe comparisons except a small bias reduction in some cells, and increased RMSE for the quadratic small-source variant.
3. Full-support Gaussian distributions do not eliminate finite-sample practical overlap concerns, but raw ESS remained far above 100 in most cells. The ESS<100 rate was 0–6%, not a universal safety result.
4. The bootstrap coverage estimates are coarse: 50 outer replicates imply two-percentage-point increments, and 30 bootstrap resamples give limited tail resolution. The 84–96% observed coverage values must not be treated as precise calibration guarantees.
5. The independent target truth is a 250,000-draw Monte Carlo approximation, not an analytic exact value.
6. No confounding, concept shift, missingness, non-Gaussian support, model selection uncertainty, real-world data, or production thresholds were tested.

## 6. Next experiment

CT-EXP-009 should use a pre-registered factorial design:
- ratio model: correct quadratic versus misspecified linear;
- outcome model: correct quadratic versus deliberately misspecified lower-order model;
- estimator: augmented inverse-odds weighted estimator plus a ratio-dependent weighting-only diagnostic;
- fitting: in-sample versus cross-fit;
- scenarios: moderate/severe covariance shift and small-source replication;
- metrics: bias, RMSE, interval coverage and width, raw ESS, maximum raw weight, bootstrap failure rate, and abstention rate.

The estimand, DGP, model families, seed, replication count, and acceptance/interpretation rules must be frozen before execution. The benchmark must distinguish theoretical identification/consistency from finite-sample efficiency and must not let bootstrap coverage override raw-overlap or model-validity gates.

## 7. Scope

This is synthetic benchmark evidence only. The branch is isolated; no PR, merge, deployment, production intervention, or full-repository CI is claimed. Implementation readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


### Post-run implementation audit clarification

The runner's `crossfit` flag is passed to `_weights()` only. The outcome regressions in `_outcomes()` are fitted once on the full source sample in every variant; they are not cross-fitted and their residuals are not out-of-fold. Therefore labels such as `linear_crossfit` and `quadratic_crossfit` mean **domain-classifier cross-fitting only**, not a fully cross-fitted augmented estimator. This does not invalidate the recorded execution or its descriptive metrics, but it narrows their interpretation further. The experiment provides no evidence about full nuisance cross-fitting or its orthogonality/inference benefits. Future protocols and result tables must name this factor explicitly and independently vary ratio-model fitting and outcome-model fitting. The report's primary results should be read with this clarification.
