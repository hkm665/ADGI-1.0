# Gaussian Covariate-Shift Overlap: Exact Second-Moment Audit

## Status and scope

This is a mathematical audit of the covariance matrices actually implemented by CT-EXP-008 and CT-EXP-009. It does not change either frozen DGP, runner, protocol, or active workflow. It establishes a population overlap property that finite-sample ESS alone can conceal.

## 1. Support is not finite-variance overlap

Let source and target covariates be nonsingular, zero-mean Gaussians:

`P_S = N(0, Sigma_S)`, `P_T = N(0, Sigma_T)`.

Both distributions have full support on R^d whenever their covariance matrices are positive definite. The target/source density ratio is

`w(x) = f_T(x)/f_S(x)`.

Full support establishes absolute continuity in both directions. It does **not** establish a finite second moment of the importance weight.

The relevant second moment is

`E_S[w(X)^2] = integral f_T(x)^2 / f_S(x) dx`.

Define

`M = 2 Sigma_T^{-1} - Sigma_S^{-1}`.

By combining the Gaussian exponents, the integral is finite if and only if `M` is positive definite. In that case,

`E_S[w^2] = |Sigma_S|^(1/2) / ( |Sigma_T| * |M|^(1/2) )`.

If `M` has a zero or negative eigenvalue, the integral diverges and the chi-square divergence `D_chi2(P_T || P_S) = E_S[w^2]-1` is infinite.

This is a stricter condition than common support. It is also directly relevant to the variance of weighted estimators: with non-degenerate conditional outcome noise, a weighted residual term can inherit an infinite second moment. Cross-fitting controls certain empirical process dependencies; it does not change this population tail property.

## 2. Exact result for the implemented matrices

The source covariance is the implemented base matrix: unit marginal variances and off-diagonal covariance 0.35. The target matrices are the actual constant-off-diagonal covariance matrices, not equicorrelation matrices.

Using those exact matrices:

| Scenario | min eigenvalue of M | E_S[w^2] | 1/E_S[w^2] |
|---|---:|---:|---:|
| Moderate | 0.34528143 | 1.14165574 | 0.87592079 |
| Severe | -0.09703543 | Infinite | Not defined |

For moderate shift, the population chi-square divergence is approximately 0.14165574. Under ideal true weights and iid source sampling, the usual empirical ESS heuristic has large-sample fraction approximately `1/E_S[w^2] = 0.87592079`; with nS=2400 this corresponds to roughly 2,102 effective observations as a first-order benchmark, not a finite-sample guarantee.

For severe shift, `M` is not positive definite. The target and source still have common full support, and both covariance matrices are positive definite, but the population density ratio has an infinite second moment. There is no finite population ESS fraction to report. A finite realized sample will always produce a finite computed ESS when all weights are finite, but that number is sample- and tail-realization-dependent and must not be interpreted as evidence of finite-variance overlap.

The severe-small-source scenario uses the same source and target covariance pair as severe; reducing nS from 2400 to 700 does not change this population divergence. It makes finite-sample tail representation and weight estimation more fragile.

## 3. Consequences for interpreting EXP-008/009

1. Do not equate positive-definite covariance matrices or common Gaussian support with stable importance weighting.
2. Moderate and severe are not merely two finite degrees of the same ESS regime. They lie on opposite sides of the finite-second-moment boundary for the exact implemented matrices.
3. For severe and severe-small-source, report empirical ESS and maximum weight as descriptive sample diagnostics only. Do not extrapolate them to a stable population ESS fraction.
4. AIPW double robustness is an identification/consistency property under its assumptions; it does not guarantee finite variance, root-n Gaussian inference, or valid ordinary percentile-bootstrap coverage under infinite weight second moments.
5. The EXP-009 30×30 bootstrap coverage remains coarse descriptive evidence. If severe-tail behavior is heavy enough to make conventional variance theory fail, nominal-looking finite-run coverage cannot establish calibrated inference.
6. Cross-fitting does not repair infinite `E_S[w^2]`. It may reduce overfitting bias and dependence, but it cannot truncate the target/source density ratio tails without changing the estimator.
7. Do not retrofit a clipping rule into these frozen runs. Any clipping, truncation, overlap restriction, or target-population trimming defines a changed estimand or estimator and requires a separately versioned protocol, explicit bias/estimand analysis, and a new experiment.

## 4. Required next methodological work

Before relying on severe-shift weighted inference, add a separate protocol that distinguishes:

- absolute continuity / support;
- finite `E_S[w^2]` and finite weighted-outcome variance;
- tail index / higher-moment conditions;
- finite-sample ESS and maximum-weight diagnostics;
- estimator-specific nuisance-rate conditions;
- target-population restriction or partial-identification alternatives;
- inference validity under heavy or infinite variance.

The compiler should represent these as separate typed diagnostics, not collapse them into one overlap score. A positive-support result must never imply finite-variance admissibility.

## 5. Reproducibility

The calculations use only the exact covariance matrices returned by the existing EXP-009 `_cov()` definition and the Gaussian integral above. No simulation output or fitted nuisance estimate is used. This note does not modify the active EXP-009 runner/protocol inputs.
