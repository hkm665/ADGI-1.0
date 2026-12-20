# ADGI-CT-EXP-007 Results — Multivariate Correlated Covariate Shift

## Execution and provenance

- Branch: `chatgpt/causal-transportability-exp007-20261220`
- Execution commit: `eb4ea5e66b68469d05ccedae67a5f505880163bc`
- GitHub Actions run: [50577983816](https://github.com/hkm665/ADGI-1.0/actions/runs/50577983816) — SUCCESS.
- Artifact: `17345739991` (aggregate JSON and cloud provenance; expires 2027-01-19).
- Runner Git blob verified by workflow: `615d967acc683ddb8b5bade6373413826a5bf141`.
- Runner SHA-256 recorded in result: `28e7e7fbf6bbbbdbc16dd8ee6238e0c35fdea86b6a80d7b1f98e4ea8940adfed`.
- Runtime: Python 3.12.16, NumPy 2.5.5, Linux x86_64.
- 50 outer replicates × 30 full-pipeline bootstrap resamples per cell; seed 20261228.
- The first two failed runs are excluded. The final artifact was downloaded and inspected.

## Question and design

Does a linear domain classifier remain adequate when covariates are multivariate and correlated, and does a richer quadratic domain classifier improve transport estimation?

Source and target are four-dimensional Gaussian distributions with shared equicorrelation 0.55 and different means. Because shared-covariance Gaussian mean shift has a linear log density ratio, logistic domain classification on `[1,X1,...,X4]` is correctly specified. The quadratic feature model (linear terms, squares and pairwise interactions) is a richer alternative, not presumed superior.

The source treatment is randomized at 0.5. The treatment effect is heterogeneous and nonlinear, including quadratic and interaction terms. Estimation uses augmented inverse-odds weighting with arm-specific quadratic outcome regressions. Both in-sample and five-fold cross-fit ratio fitting are compared. The full bootstrap refits both nuisance components; duplicate copies of a resampled original unit remain in one fold. Raw ESS is computed from untruncated learned weights.

## Results

Values below are Bias / RMSE / bootstrap 95% coverage / mean CI width / median raw ESS / fraction raw ESS <100.

### Moderate correlated shift (nS=2,400; nT=2,400)

| Variant | Bias | RMSE | Coverage | CI width | Median raw ESS | ESS<100 |
|---|---:|---:|---:|---:|---:|---:|
| Linear, in-sample | -0.0001 | 0.0480 | 88% | 0.1707 | 1861.2 | 0% |
| Linear, cross-fit | 0.0007 | 0.0482 | 92% | 0.1653 | 1852.0 | 0% |
| Quadratic, in-sample | 0.0005 | 0.0480 | 92% | 0.1662 | 1862.0 | 0% |
| Quadratic, cross-fit | 0.0001 | 0.0478 | 92% | 0.1690 | 1830.4 | 0% |

### Severe correlated shift (nS=2,400; nT=2,400)

| Variant | Bias | RMSE | Coverage | CI width | Median raw ESS | ESS<100 |
|---|---:|---:|---:|---:|---:|---:|
| Linear, in-sample | 0.0136 | 0.1358 | 88% | 0.4167 | 284.5 | 2% |
| Linear, cross-fit | 0.0146 | 0.1362 | 88% | 0.4391 | 274.7 | 2% |
| Quadratic, in-sample | 0.0185 | 0.1303 | 88% | 0.4531 | 280.2 | 0% |
| Quadratic, cross-fit | 0.0165 | 0.1408 | 88% | 0.5393 | 243.3 | 0% |

### Severe correlated shift with smaller source (nS=700; nT=2,400)

| Variant | Bias | RMSE | Coverage | CI width | Median raw ESS | ESS<100 |
|---|---:|---:|---:|---:|---:|---:|
| Linear, in-sample | -0.0380 | 0.2242 | 92% | 0.7796 | 106.7 | 46% |
| Linear, cross-fit | -0.0304 | 0.2275 | 86% | 0.7986 | 101.4 | 46% |
| Quadratic, in-sample | -0.0031 | 0.3135 | 94% | 0.8771 | 95.2 | 52% |
| Quadratic, cross-fit | -0.0531 | 0.5733 | 98% | 1.9513 | 85.3 | 66% |

All bootstrap resamples succeeded in every cell.

## Interpretation

1. **Correct specification matters more than feature richness.** In this shared-covariance Gaussian design, the linear domain classifier is correctly specified. Adding quadratic terms did not materially improve moderate-shift performance and did not consistently improve severe-shift RMSE or ESS.
2. **Cross-fitting is not uniformly better.** Its RMSE and interval width varied by scenario and feature family. No universal cross-fit superiority claim is supported.
3. **Small-source severe shift is fragile.** Median raw ESS approaches or falls below the benchmark diagnostic level, and the quadratic cross-fit variant has substantially worse RMSE and much wider intervals. A seemingly high bootstrap coverage (98%) is not a quality certificate when the interval is very wide.
4. **Do not infer overlap adequacy from bootstrap coverage.** The raw-weight ESS diagnostic remains separate from uncertainty intervals. ESS<100 is a benchmark-only diagnostic, not a production threshold; any operational abstention policy needs separately justified calibration.

## Limitations and next work

This is a synthetic four-dimensional Gaussian covariate-shift experiment with common source/target covariance and randomized source treatment. It does not test confounding, concept shift, missingness, covariance shift, non-Gaussian tails, real-world data, or model selection under an unknown data-generating process. The target truth is a finite large Monte Carlo approximation. Fifty outer replicates and 30 bootstrap resamples give coarse descriptive coverage estimates. The reported bootstrap coverage is not a formal guarantee.

Next experiments should break the shared-covariance assumption, test covariance/interaction shifts and non-Gaussian support geometry, increase Monte Carlo precision, and calibrate abstention thresholds independently of this benchmark.

**Conclusion:** CT-EXP-007 supports the narrow finding that a correctly specified linear density-ratio model can remain competitive in correlated multivariate mean shift; richer quadratic features are not a free robustness improvement. No production readiness is established.