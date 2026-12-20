# CT-EXP-008 Protocol — Multivariate Gaussian Covariance Shift

## Question
Does a correctly specified quadratic domain-classifier feature basis improve transport under covariance shift, where the linear logistic density-ratio model is misspecified? Does cross-fitting help when source size and overlap deteriorate?

## Frozen design
- Four-dimensional Gaussian source and target covariates, zero means and full support.
- Source covariance: unit marginal variances and equicorrelation 0.35.
- Moderate target covariance: marginal variances (1.2, 0.9, 1.1, 0.8), equicorrelation 0.45.
- Severe target covariance: marginal variances (1.8, 0.65, 1.5, 0.7), equicorrelation 0.30.
- Scenarios: moderate and severe covariance shift with nS=nT=2400; severe covariance shift with nS=700,nT=2400.
- Source treatment randomized at P(A=1)=0.5. Outcome has nonlinear heterogeneous treatment effect with quadratic and interaction terms.
- Estimator: augmented inverse-odds weighted target ATE; arm-specific quadratic outcome regression.
- Ratio models: linear logistic [1,X] (deliberately misspecified under covariance shift) versus quadratic logistic [1,X,squares,pairwise interactions] (contains the exact Gaussian log-density-ratio form).
- In-sample and five-fold cross-fit versions of each model.
- Full bootstrap refits domain classifier and outcome models; duplicate copies of each original sampling unit remain in one cross-fit fold.
- 50 outer replicates × 30 bootstrap resamples; seed 20261229.
- Raw, untruncated ESS is reported; ESS<100 is benchmark-only diagnostic and cannot be treated as a production threshold.

## Metrics
Bias, RMSE, bootstrap 95% coverage, mean interval width, median raw ESS, ESS<100 rate, and bootstrap success rate.

## Interpretation rules
1. Compare model specification separately from cross-fitting.
2. Do not equate wider intervals or nominal coverage with improved point estimation.
3. Full-support Gaussian distributions do not eliminate finite-sample practical positivity problems.
4. No weight clipping; bootstrap intervals cannot override overlap-based abstention.
5. The experiment is synthetic evidence, not production certification.

## Limitations
No confounding, concept shift, missingness, non-Gaussian support, or real-world data. Target truth is an independent high-volume Monte Carlo approximation. Fifty outer replicates and 30 bootstrap resamples support coarse descriptive coverage only.
