# CT-EXP-009 Final Results and Independent Artifact Audit

## Status

The frozen factorial simulation completed successfully. This is a synthetic benchmark, not external validation or production certification.

- Branch: `chatgpt/causal-transportability-exp009-20261220`
- Executed source commit: `77075078ebd89ab2ddb8b0b0c25473961fb5b6d0`
- GitHub Actions run: [50583896339 — SUCCESS](https://github.com/hkm665/ADGI-1.0/actions/runs/50583896339)
- Runner Git blob verified by the cloud job: `afaa94ecac43b84769d383b504f9276c212ebfba`
- Runner SHA-256 recorded in summary: `7cfe01da138377f2040f5e02917f0d9bd66c30a5ee1baea4bcfe544f722f560b`
- Artifact: `17348649352`; SHA-256 `ad95f71961530a8fd9eacb44934d0910bd697c05ac40125cbb249bd1e6f1941f`
- Runtime: Python 3.12.16, NumPy 2.5.5; seed 20261230; 30 outer replicates × 30 two-sample bootstrap refits; five folds.
- Artifact contents: `ct_exp_009_summary.json`, `ct_exp_009_rows.json`, `ct_exp_009_cloud_provenance.json`.

The provenance JSON binds the artifact to the exact execution commit and runner blob and reports `verified: true`. The ZIP digest was independently recomputed and matches the GitHub artifact digest.

## 1. Artifact integrity and factorial completeness

Independent checks on the downloaded artifact found:

- 1,800 raw outer rows: 3 scenarios × 20 estimator/model/fitting cells × 30 replicates.
- Every scenario has 30 replicates; every replicate contains exactly 20 unique planned cells.
- 600 rows per scenario.
- All 1,800 point estimates succeeded; all 1,800 percentile intervals are present.
- All 30 bootstrap refits succeeded for every row; total bootstrap failures: zero.
- No non-finite estimates, ESS values, maximum weights or interval endpoints were found.
- Cloud provenance commit and runner blob match the frozen execution source.

These are execution and artifact-integrity checks. They do not establish inferential validity under every population-tail condition.

## 2. Target truth: exact analytic re-scoring

The frozen runner scored each replicate against an independent 250,000-draw Monte Carlo oracle. Because the DGP treatment effect is
`tau(X)=0.18+0.12X_1^2+0.10X_2^2+0.14X_1X_2+0.08X_3`
and each target distribution is zero-mean Gaussian, its target expectation is available exactly:

`ATE_T = 0.18 + 0.12 Var_T(X_1) + 0.10 Var_T(X_2) + 0.14 Cov_T(X_1,X_2)`.

Thus the exact target truths are:

| Scenario | Exact target ATE |
|---|---:|
| Moderate | 0.477 |
| Severe | 0.503 |
| Severe, small source | 0.503 |

The 30 oracle realizations per scenario differed from the analytic truth by an SD of approximately 0.00085 (moderate), 0.00108 (severe), and 0.00088 (severe-small-source); the largest absolute deviation was approximately 0.0025, 0.0040, and 0.0022 respectively.

The tables below therefore use the raw point estimates and intervals but re-score bias, RMSE and coverage against the exact analytic truth. This is a post-run deterministic audit of the frozen artifact, not a change to the executed estimator or DGP. The original Monte Carlo-scored summary remains preserved in the artifact.

## 3. Core in-sample factorial results

Bias and RMSE are recalculated against exact truth. Coverage is the proportion of all 30 outer intervals containing exact truth. With only 30 replicates, coverage changes in increments of 3.33 percentage points and is descriptive only.

### Moderate covariance shift (nS=nT=2,400)

| Estimator | Ratio | Outcome | Bias | RMSE | Coverage | Median ESS |
|---|---|---|---:|---:|---:|---:|
| IPW | Linear (wrong) | — | -0.0329 | 0.0608 | 76.7% | 2,392 |
| IPW | Quadratic (correct form) | — | -0.0036 | 0.0556 | 83.3% | 2,085 |
| AIPW | Linear (wrong) | Linear (wrong) | -0.0315 | 0.0565 | 80.0% | 2,392 |
| AIPW | Linear (wrong) | Quadratic (correct) | -0.0044 | 0.0503 | 83.3% | 2,392 |
| AIPW | Quadratic (correct) | Linear (wrong) | -0.0035 | 0.0517 | 90.0% | 2,085 |
| AIPW | Quadratic (correct) | Quadratic (correct) | -0.0045 | 0.0509 | 90.0% | 2,085 |

### Severe covariance shift (nS=nT=2,400)

| Estimator | Ratio | Outcome | Bias | RMSE | Coverage | Median ESS |
|---|---|---|---:|---:|---:|---:|
| IPW | Linear (wrong) | — | -0.0489 | 0.0658 | 66.7% | 2,393 |
| IPW | Quadratic (correct form) | — | -0.0043 | 0.0714 | 86.7% | 1,054 |
| AIPW | Linear (wrong) | Linear (wrong) | -0.0468 | 0.0595 | 63.3% | 2,393 |
| AIPW | Linear (wrong) | Quadratic (correct) | +0.0034 | 0.0374 | 96.7% | 2,393 |
| AIPW | Quadratic (correct) | Linear (wrong) | -0.0097 | 0.0608 | 96.7% | 1,054 |
| AIPW | Quadratic (correct) | Quadratic (correct) | +0.0002 | 0.0542 | 100.0% | 1,054 |

### Severe covariance shift with small source (nS=700, nT=2,400)

| Estimator | Ratio | Outcome | Bias | RMSE | Coverage | Median ESS |
|---|---|---|---:|---:|---:|---:|
| IPW | Linear (wrong) | — | -0.0375 | 0.0871 | 86.7% | 696 |
| IPW | Quadratic (correct form) | — | +0.0019 | 0.1522 | 93.3% | 340 |
| AIPW | Linear (wrong) | Linear (wrong) | -0.0478 | 0.0868 | 80.0% | 696 |
| AIPW | Linear (wrong) | Quadratic (correct) | +0.0012 | 0.1050 | 93.3% | 696 |
| AIPW | Quadratic (correct) | Linear (wrong) | -0.0166 | 0.1263 | 80.0% | 340 |
| AIPW | Quadratic (correct) | Quadratic (correct) | +0.0007 | 0.1129 | 90.0% | 340 |

The full 20-cell factorial results, including all ratio/outcome cross-fitting combinations, remain in the artifact summary and row-level JSON.

## 4. Interpretation

### 4.1 The double-robust pattern is visible

In the both-wrong AIPW cell, bias is material: approximately -0.0315 moderate, -0.0468 severe, and -0.0478 severe-small-source. Making either nuisance correctly specified substantially reduces bias in this DGP:

- Correct outcome with misspecified linear ratio: bias approximately -0.0044, +0.0034, +0.0012.
- Correct quadratic ratio with misspecified linear outcome: bias approximately -0.0035, -0.0097, -0.0166.

This is consistent with the population double-robustness identity already recorded in the protocol. It is not proof of universal finite-sample double robustness: the result is conditional on this randomized-treatment DGP, transport assumptions, model basis and finite sample.

### 4.2 Correct ratio specification can trade bias for substantial variance

In severe-small-source, quadratic ratio fitting raises median maximum raw weights to about 15.1 in-sample and reduces median ESS from about 696 to 340. IPW RMSE rises from about 0.087 (linear ratio) to 0.152 (quadratic ratio), despite the quadratic basis containing the correct Gaussian log-ratio form. In the severe nS=2,400 case, the same change raises IPW RMSE from about 0.066 to 0.071 while reducing bias.

Therefore “correctly specified ratio model” is not equivalent to “best finite-sample estimator.” Nuisance estimation variance and tail sensitivity matter. Conversely, the lower RMSE of the misspecified linear IPW in these cells does not make it consistent or generally preferable.

### 4.3 Double robustness does not neutralize weight-tail risk

The separate Gaussian second-moment audit establishes that the actual severe covariance pair has infinite population `E_S[w^2]`, despite common full support. The finite empirical ESS values in this run cannot overturn that population result. AIPW's consistency protection does not by itself establish finite variance, root-n normality or valid ordinary percentile-bootstrap inference.

The severe-small-source quadratic-ratio cells are especially unstable: median ESS is about 340 and the in-sample IPW RMSE is about 0.152. No universal ESS cutoff is inferred.

### 4.4 Cross-fitting is not uniformly beneficial

The complete artifact includes ratio-only, outcome-only and joint cross-fitting. Across these 30-replicate cells, changes in RMSE, coverage and ESS are mixed rather than uniformly favorable. For example, severe both-correct AIPW RMSE rises from about 0.054 in-sample to about 0.079 with both nuisance fits cross-fitted; in other cells cross-fitting slightly reduces RMSE. These small-run contrasts are not stable performance rankings.

Cross-fitting addresses fitting dependence and overfitting under appropriate conditions; it does not repair infinite population weight moments or guarantee valid bootstrap coverage.

### 4.5 Coverage remains weak evidence

There are only 30 outer replicates and 30 bootstrap refits per replicate. Empirical coverage therefore has coarse resolution, and the 2.5%/97.5% percentile endpoints are estimated from very few bootstrap draws. Some cells have undercoverage (e.g. severe both-wrong AIPW: 19/30), while others show 30/30 coverage. Neither apparent undercoverage nor 100% observed coverage should be treated as a calibrated conclusion at this resolution.

## 5. Frozen-protocol covariance wording erratum

The protocol's original shorthand called target matrices “equicorrelation 0.45/0.30.” That wording is inaccurate. The runner constructs matrices with the stated marginal variances and a constant off-diagonal **covariance** (0.45 moderate; 0.30 severe). The resulting target pairwise correlations are not equal. The actual matrices and their implications are documented in [the covariance parameterization audit](causal-transportability-exp008-exp009-covariance-parameterization-audit-v1.md).

This is a documentation correction only. The executed runner and DGP are not retroactively changed or reinterpreted as equicorrelation matrices.

## 6. Limitations and next work

- Synthetic randomized-treatment covariance-shift benchmark only; no confounding, concept shift, missingness, non-Gaussian support or real-world data.
- 30×30 repetitions are exploratory and descriptive, not sufficient for calibrated inference claims.
- The target oracle was Monte Carlo in the frozen run; this report additionally re-scores against the exact analytic target ATE.
- Severe-shift infinite second moment remains a hard inference caveat. Next experiments should examine estimator-specific weighted residual variance, tail-index/higher-moment behavior, bootstrap failure under heavy tails, and explicitly defined target-population restriction or partial-identification alternatives.
- Any clipping, trimming, winsorization or target restriction changes the estimator or estimand and requires a separately versioned protocol and experiment.
- No production threshold, implementation freeze, merge, release or deployment is authorized by these results.

## Reproducibility

The cloud artifact contains the complete 1,800-row output and provenance. The ZIP digest was checked against the GitHub artifact metadata. The analytic truth re-scoring is deterministic from the documented DGP and the raw artifact rows.


## 9. Second cloud execution audit (documentation-triggered rerun)

A later documentation-only commit triggered a second Actions execution of the same frozen EXP-009 runner. This run is recorded separately and does not replace the original accepted run:

- Workflow run: `50584710487` — SUCCESS.
- Executed commit: `768e1576d1d534b134b41c1b2ec2c992fea5f49e`.
- Runner Git blob: `afaa94ecac43b84769d383b504f9276c212ebfba` (same frozen runner blob).
- Artifact ID: `17349277656`.
- Artifact SHA-256: `8ac09ec3c6a85f057213e6e60b70223f3b4b15633fc400b46316902e536f8b47`.
- Provenance declares experiment CT-EXP-009, exact commit and runner blob, with `verified=true`.
- Artifact contains summary, 1,800 raw outer rows and cloud provenance; ZIP digest independently recomputed and matches GitHub artifact metadata.
- All 1,800 point estimates and intervals are present; all bootstrap refits succeeded; three scenarios each contain 600 rows and every outer replicate has the expected 20 unique factorial cells.

The runner's per-replicate Monte Carlo truth values were not treated as exact. The raw point estimates and intervals were rescored deterministically against the analytic target truths (moderate 0.477; severe and severe-small-source 0.503). The resulting key in-sample bias/RMSE/coverage values reproduce the previously reported results to displayed precision. This is an independent reproducibility check of the same frozen runner and seed, not a new DGP or a higher-powered experiment.

As before, 30 outer replicates give coarse coverage resolution (3.33 percentage points), and 30 bootstrap resamples do not establish bootstrap validity under the severe infinite-second-moment design. The rerun does not change any inference limitation or readiness status.
