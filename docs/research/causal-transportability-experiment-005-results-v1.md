# ADGI-CT-EXP-005 — Cross-fitting and uncertainty calibration under transport weight tails

**Corrected final cloud run:** GitHub Actions run 50542225399 — SUCCESS.  
**Branch:** `chatgpt/causal-transportability-exp005-20261220`.  
**Executed commit:** `f23699651c8b854b0e27711e47f4ced849081cfe`.  
**Runner blob:** `830802c205b5b96e8010d9b512d334f1f6f53d9d`; exact checked-out blob verification passed.  
**Runtime:** Python 3.12.16 / NumPy 2.5.5 / Linux x86_64.  
**Formal run:** 100 outer replicates × 3 scenarios; 60 stratified bootstrap resamples per replicate; seed 20261226.  
**Checks:** py_compile passed; 3 focused tests passed on corrected runner. The additional duplicate-group fold invariant test was committed in the subsequent protocol/test update and is awaiting its own cloud run.

## 1. Question and estimator

We tested whether five-fold cross-fitting improves a doubly robust target ATE estimator and whether an empirical influence-function (HC0-style) normal interval or a stratified percentile bootstrap has better coverage under heavy transport weights.

The estimator is:
`mean_T(m_1(X)-m_0(X)) + mean_S[w(X){A(Y-m_1)/0.5-(1-A)(Y-m_0)/0.5}]`.

The source treatment is randomized with probability 0.5. The outcome contains a nonlinear treatment-effect term. Arm-specific nuisance regressions use degree-six polynomial features with a small ridge penalty. **Density ratios are oracle-known** from the generating Beta distributions; this isolates outcome nuisance and interval behavior, but does not test uncertainty from an estimated selection model.

## 2. Corrected bootstrap implementation

The first cloud run (50542040960) completed, but review found a bootstrap/cross-fitting defect: bootstrap resampling can duplicate an original source observation, and those copies could be split across folds. That allows a copy of a held-out unit to appear in the nuisance training set. The first run's bootstrap interval results are **invalidated**.

The runner was corrected to assign every resampled copy of an original source unit to the same fold. The corrected runner's exact Git blob was verified in cloud, and the corrected formal run below supersedes the first run. The original run/artifact is retained for audit.

## 3. Results

Target ATE truths: 0.268289 (moderate) and 0.277508 (severe scenarios).

| Scenario | Method | Bias | RMSE | Normal IF coverage | Bootstrap coverage | Mean IF CI width | Mean bootstrap width |
|---|---|---:|---:|---:|---:|---:|---:|
| Moderate | In-sample | +0.0009 | 0.0481 | 96% | — | 0.197 | — |
| Moderate | Cross-fit | +0.0007 | 0.0486 | 94% | 94% | 0.199 | 0.190 |
| Severe | In-sample | −0.1050 | 0.7169 | 43% | — | 0.916 | — |
| Severe | Cross-fit | −0.0610 | 1.7946 | 68% | 95% | 2.762 | 6.258 |
| Severe, small source | In-sample | −0.0820 | 1.7074 | 28% | — | 0.926 | — |
| Severe, small source | Cross-fit | −0.2978 | 2.3891 | 45% | 97% | 3.464 | 14.894 |

### Overlap diagnostics

| Scenario | Median raw ESS | Runs with raw ESS<100 |
|---|---:|---:|
| Moderate | 1,578.2 | 0% |
| Severe | 42.6 | 98% |
| Severe, small source | 24.1 | 100% |

## 4. Interpretation

1. **Moderate shift:** in-sample and cross-fit estimators behaved similarly. Normal IF coverage was 96% and 94%; bootstrap coverage was 94%.
2. **Severe shift:** the normal IF interval was badly under-covering: 43% in-sample and 68% cross-fit. Corrected cross-fit bootstrap coverage was 95%, but mean interval width expanded to 6.26, more than twice the IF interval width. This is uncertainty disclosure, not a way to make unsupported transport acceptable.
3. **Severe shift with small source:** normal IF coverage fell to 28% in-sample and 45% cross-fit. Bootstrap coverage was 97%, with mean width 14.89. Such intervals are extremely wide and operationally weak.
4. **Cross-fitting was not uniformly superior:** it slightly reduced bias but materially increased RMSE under both severe-shift scenarios. It cannot be treated as an automatic repair for weak overlap.
5. Raw ESS was below 100 in 98% of severe-shift replicates and 100% of small-source severe replicates. Under this benchmark's predeclared ESS<100 rule, these runs must abstain. The threshold is benchmark-specific, not universal.
6. The bootstrap coverage criterion fell within the preregistered descriptive band [0.925,0.975] in all three scenarios, but only 100 outer replicates and 60 bootstrap resamples were used. This is not a universal coverage guarantee.

## 5. Engineering consequences

- Keep scientific overlap admissibility separate from interval construction. A wide bootstrap interval does not clear a raw-ESS abstention gate.
- Cross-fitting is a nuisance-estimation technique, not a guarantee of lower RMSE or valid inference.
- Preserve both empirical influence-function and bootstrap uncertainty summaries; do not silently select the narrower interval.
- Bootstrap cross-fitting must preserve original sampling-unit identity across resampled copies. Duplicate copies of one original row may not cross training/held-out folds.
- Future experiments must include learned density-ratio estimation, uncertainty propagation for the selection model, high-dimensional covariates, alternative robust variance estimators, and more outer/bootstrap repetitions.

## 6. Cloud artifact

Final run 50542225399 artifact ID 17331342740 (30-day retention) contains the corrected replicate-level summary and provenance. An intermediate corrected run 50542206975 independently reproduced the same metrics. The first defective run 50542040960 is retained separately but its bootstrap metrics are invalidated.

This experiment is synthetic and uses oracle density ratios. It is not production readiness or real-world validation.
