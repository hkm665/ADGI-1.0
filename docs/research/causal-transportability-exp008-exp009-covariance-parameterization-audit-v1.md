# CT-EXP-008 / CT-EXP-009 Covariance Parameterization Audit

## Status

Audit finding. This note does not alter either experiment's frozen data-generating process and does not invalidate the current EXP-009 run by itself. It prevents the covariance design from being described incorrectly and defines the correction required before any later experiment reuses this design.

## Finding

The shared `_cov()` implementation in:

- `experiments/causal_transportability/run_covariance_exp008.py` (EXP-008);
- `experiments/causal_transportability/run_factorial_exp009.py` (EXP-009)

constructs target covariance matrices by filling every entry with a common off-diagonal value and then replacing the diagonal with unequal marginal variances:

- moderate: diagonal (1.2, 0.9, 1.1, 0.8), off-diagonal covariance 0.45;
- severe: diagonal (1.8, 0.65, 1.5, 0.7), off-diagonal covariance 0.30.

This is a constant-off-diagonal covariance parameterization. It is **not** an equicorrelation matrix because the implied pairwise correlations are:

`rho_ij = Sigma_ij / sqrt(Sigma_ii Sigma_jj)`.

For moderate, the six implied correlations are approximately 0.4330, 0.3917, 0.4593, 0.4523, 0.5303, and 0.4797. For severe, they are approximately 0.2774, 0.1826, 0.2673, 0.3038, 0.4447, and 0.2928. Neither target has a common pairwise correlation.

The source matrix, whose diagonal is all one and off-diagonal covariance is 0.35, is genuinely equicorrelated with pairwise correlation 0.35.

## Consequences

1. The source-to-target density ratio remains a Gaussian quadratic exponential under the actual implemented matrices. The quadratic feature basis still contains the exact log-density-ratio form.
2. The current estimator, target estimand, and algebraic AIPW double-robustness identity are not changed by this naming correction.
3. The magnitude and geometry of covariance shift must be described using the actual covariance matrices or their implied correlation matrices. Do not claim that target correlations are uniformly 0.45 or 0.30.
4. The closed-form target truth remains valid using the actual target covariance:
   `E_T[tau(X)] = 0.18 + 0.12 Sigma_T[0,0] + 0.10 Sigma_T[1,1] + 0.14 Sigma_T[0,1]`.
   The linear `0.08 X3` term has zero expectation under the zero-mean target Gaussian.
5. Existing EXP-008/009 outputs, if reported, must be labelled as results under the implemented constant-off-diagonal covariance design, not as results under target equicorrelation.

## Required follow-up before a future redesign

Choose and freeze one of two distinct designs:

- **Constant off-diagonal covariance:** preserve the current matrices and rename the design precisely. Report the full covariance matrices and implied correlation matrices.
- **True equicorrelation:** construct `Sigma = D^(1/2) R D^(1/2)`, where `R_ij = rho` for `i != j`, `R_ii = 1`. Recompute positive-definiteness, density-ratio basis tests, overlap diagnostics, analytic truth, and all experiment results. This is a new DGP and requires a new experiment version; never silently reinterpret existing results.

No code or DGP was changed in this audit. The active EXP-009 run remains tied to its exact runner commit and actual covariance matrices.
