# ADGI-CT-EXP-007 — Multivariate correlated covariate transportability

**Status:** Frozen before cloud execution. **Seed:** 20261228. **Formal design:** 50 outer replicates × 3 scenarios × 4 estimator variants; 30 full-pipeline bootstrap resamples per replicate.

## Question
Do the overlap and estimator-behavior findings from one-dimensional Beta shift persist with four correlated covariates, nonlinear effect modification, and a learned domain classifier?

## Data-generating process
Four-dimensional Gaussian covariates share an equicorrelation covariance matrix (off-diagonal 0.55). Source mean is zero; target means vary by scenario. Source treatment is randomized with P(A=1)=0.5. Outcome:
Y = 1 + 0.2X1 - 0.1X2 + 0.3X3 + A τ(X) + ε,
where τ(X)=0.18+0.12X1²+0.10X2²+0.14X1X2+0.08X3 and ε~N(0,1).

## Scenarios
- Moderate correlated shift: target mean [0.35,0.25,0,0], nS=nT=2,400.
- Severe correlated shift: target mean [1.15,0.9,0.35,0], nS=nT=2,400.
- Severe shift + small source: same means, nS=700,nT=2,400.

## Frozen variants
- Linear logistic domain classifier [1,X1,X2,X3,X4], in-sample and five-fold cross-fit. With equal source/target covariance, the Gaussian log density ratio is linear in X; this is correctly specified.
- Quadratic logistic classifier with squares and pairwise interactions, in-sample and five-fold cross-fit. This is a richer alternative, not presumed superior.
- Arm-specific quadratic outcome regressions and augmented inverse-odds weighted target ATE.
- Full stratified source/target bootstrap refits both domain classifier and outcome regressions. Duplicate copies of one original row remain in the same cross-fit fold.

## Metrics
Bias, RMSE, percentile-bootstrap 95% coverage and width, median raw ESS, raw ESS<100 frequency, and bootstrap fit success. No clipping. Raw ESS is computed before any mitigation.

## Interpretation constraints
- ESS<100 is a benchmark-only diagnostic threshold, not a production constant.
- Bootstrap coverage and interval width do not override raw-overlap abstention.
- Cross-fitting and richer domain classifiers are not presumed superior.
- Target truth is scored using a large independent Monte Carlo draw, never supplied to the estimator.
- This is a synthetic four-dimensional benchmark, not production validation.

## Resource envelope
50 outer replicates and 30 bootstrap resamples per variant/scenario. Frozen seed, sample sizes, variants and metrics. Any code correctness repair requires documenting the defect, invalidating affected output, and rerunning the same design.
