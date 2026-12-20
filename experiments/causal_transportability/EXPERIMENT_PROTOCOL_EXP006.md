# ADGI-CT-EXP-006 — Learned density-ratio error and uncertainty propagation

**Status:** Frozen before cloud execution. **Seed:** 20261227. **Formal design:** 60 replicates × 3 scenarios × 4 ratio variants; 40 full-pipeline bootstrap resamples per replicate.

## Question
When transport density ratios are learned from a domain classifier rather than supplied by an oracle, how do classifier specification and cross-fitting affect weight tails, transport estimates, and interval coverage when ratio-estimation uncertainty is propagated through the full pipeline?

## Data-generating process
Source and target covariate X follow the scenario Beta distributions below. Source treatment is randomized with P(A=1)=0.5. Outcome is
Y = 1 + 0.8X + 0.5X² + A(0.15 + 0.35X² + 0.10 sin(2πX)) + Normal(0,1).
The target ATE is the integral of the treatment-effect function under the target Beta density.

## Scenarios
- Moderate: source Beta(2,2), target Beta(4,2), nS=nT=1,800.
- Severe: source Beta(2,5), target Beta(5,2), nS=nT=1,800.
- Severe + small source: same distributions, nS=600, nT=2,200.

## Frozen variants
1. Correctly specified logistic domain classifier with features [1, log(X), log(1-X)], in-sample probabilities. For Beta-to-Beta covariate shift, the log density ratio is linear in log(X) and log(1-X).
2. Correctly specified logistic domain classifier with features [1, log(X), log(1-X)], five-fold domain-stratified cross-fitted probabilities.
3. Linear logistic domain classifier with features [1, X] (deliberate misspecification), in-sample probabilities.
4. Linear logistic domain classifier with features [1, X] (deliberate misspecification), five-fold domain-stratified cross-fitted probabilities.

For a pooled domain label D (target=1), density ratio is estimated as
w(x) = [P(D=1|x)/(1-P(D=1|x))] × (nS/nT).
The treatment outcome regressions are fixed degree-4 arm-specific polynomial regressions. The estimator is the augmented inverse-odds weighted target ATE.

## Uncertainty propagation
For every outer replicate, a stratified bootstrap resamples source and target independently. Each bootstrap resample refits the domain classifier and outcome regressions using the same in-sample or five-fold cross-fitted ratio procedure as the corresponding point estimator. Bootstrap duplicate copies of one original sampling unit remain assigned to the same fold when cross-fitting is used. The percentile interval is formed from the complete-pipeline bootstrap estimates. Bootstrap is not allowed to clear a separate raw-overlap abstention gate.

## Metrics
Bias, RMSE, bootstrap 95% coverage and width, median raw ESS, frequency raw ESS<100, median maximum raw weight, and bootstrap fit success rate. No clipping is applied. All four variants and all scenarios are reported.

## Interpretation constraints
- ESS<100 is a benchmark diagnostic/abstention threshold only, not a universal constant.
- Raw ESS is computed from learned, untruncated weights before mitigation.
- A narrower interval is not evidence of valid transport; coverage, width, bias, RMSE and overlap must be read together.
- Cross-fitting is not presumed superior.
- The [1, log(X), log(1-X)] classifier is correctly specified for the Beta-to-Beta log density ratio; [1, X] is deliberately misspecified.
- This synthetic benchmark does not establish real-world validity or production readiness.

## Resource envelope
60 outer replicates per variant/scenario and 40 bootstrap resamples per outer replicate. No post-hoc changes to seed, sample sizes, variants, thresholds or metrics are permitted after execution starts. A code correctness repair requires documenting the defect, invalidating affected output, and rerunning the same frozen design.
