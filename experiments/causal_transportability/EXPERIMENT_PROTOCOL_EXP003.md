# ADGI-CT-EXP-003 — Weight truncation versus abstention

**Status:** Protocol frozen before formal run.  
**Seed:** 20261224; replicate i uses seed+i.  
**Formal run:** 200 replicates in each of three scenarios.

## Question
Does capping estimated inverse-odds weights improve finite-sample error enough to justify its induced target-population distortion, and can a cap improperly make a weak-overlap sample appear safe?

## Data-generating process
Source randomized treatment, P(A=1)=0.5. Continuous modifier Z; outcome:
Y = 1 + 0.8Z + 0.5Z² + A(0.1 + 0.3Z²) + Normal(0,1).
Target estimand: ATE_T = 0.1 + 0.3 E_T[Z²], analytically known from target Beta distribution. Estimator sees source (Z,A,Y) and target Z only.

## Scenarios
| Scenario | Source Z | Target Z | n_source | n_target |
|---|---|---|---:|---:|
| Moderate shift | Beta(2,2) | Beta(4,2) | 6,000 | 6,000 |
| Severe shift | Beta(2,5) | Beta(5,2) | 6,000 | 6,000 |
| Severe shift, small source | Beta(2,5) | Beta(5,2) | 1,000 | 6,000 |

## Policies
Estimate source-to-target density odds by pooled-domain logistic regression on [1, log(Z), log(1-Z)]. Compare no cap and fixed caps 10, 25, 50. Estimate the same target ATE using weighted treated-control outcome means. Report bias, RMSE, nominal 95% interval coverage, interval width, ESS and maximum weight.

## Safety gate (critical invariant)
Compute gate eligibility using **raw, untruncated** weights only. If raw ESS < 100, status is ABSTAIN regardless of capped-weight ESS. Capped ESS is diagnostic only and may never clear the gate. This prevents a mitigation from manufacturing its own evidence of adequate overlap.

The threshold 100 is benchmark-specific, not universal. No cap is declared a generally valid correction; clipping changes the weighting target and may induce bias.

## Limitations
Synthetic randomized source trial; no treatment confounding; one continuous modifier; no real-world external validity. Plug-in influence-function intervals are approximate, especially under heavy tails. This experiment evaluates a fixed set of caps, not data-adaptive optimal clipping.
