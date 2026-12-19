# ADGI-CT-EXP-004 — Measurement calibration and SIMEX

**Status:** Frozen before cloud execution.  
**Seed:** 20261225; replicate i uses seed + i + deterministic cell offsets.  
**Formal run:** 100 replicates per cell; 9 cells total.

## Question
Can validation-sample calibration plus SIMEX reduce transport-estimand bias caused by noisy effect modifiers, and how does correction degrade as measurement noise rises or validation data shrink?

## Data-generating process
Source true modifier X~Beta(2,2); target X~Beta(4,2). Observed W=X+e, e~Normal(0,sigma²), with independent classical additive error. Source treatment randomized P(A=1)=0.5. Outcome:
Y=1+0.8X+0.5X²+A(0.1+0.3X²)+Normal(0,1).
Target estimand: ATE_T=0.1+0.3 E_T[X²]=0.2428571429.

Estimators receive source (W,A,Y) and target W. True X is hidden except in a paired validation sample drawn across source and target. Validation sample estimates sigma by RMS paired measurement difference.

## Frozen grid
- Measurement SD: 0.10, 0.20, 0.30.
- Validation sample n: 0, 250, 1,000.
- Source/target sample sizes: 6,000 each.
- SIMEX lambda grid: 0, 0.5, 1, 1.5, 2; 6 noise replicates per lambda.
- Methods: naive polynomial outcome regression; SIMEX using known sigma (oracle upper bound); SIMEX using validation-estimated sigma (only when n_validation>0).

## SIMEX
Fit Y on [1,W,W²,A,A×W,A×W²]. Add independent Normal(0,lambda×sigma²) noise to W for each lambda; average treatment coefficient estimates; fit a quadratic coefficient path versus lambda; extrapolate to lambda=-1. Correct target second moment using E[X²]=E[W²]-sigma². The validation-based arm uses only paired validation observations to estimate sigma.

## Metrics
Bias, RMSE, empirical standard deviation, estimated versus true measurement SD. No nominal confidence interval claim is made because this version does not yet include a validated SIMEX variance estimator.

## Preregistered criteria
1. At every nonzero measurement SD, oracle-SIMEX should reduce absolute bias versus naive regression in at least 2/3 of the replicate distribution as assessed by aggregate absolute bias.
2. Validation-SIMEX should have lower RMSE than naive in at least 6 of 9 cells; report failures without tuning.
3. At sigma=0.30 and validation n=250, if calibration noise causes validation-SIMEX to worsen RMSE, preserve that as a calibration-sample limitation rather than silently switching to oracle sigma.
4. No result may be described as proof that SIMEX solves nonclassical, differential, nonlinear, or unknown measurement error.

## Limitations
Synthetic randomized trial; one continuous modifier; classical additive Gaussian measurement error; pooled validation measurement mechanism; quadratic extrapolation; no cross-fitting, heavy-tail robust variance or external validation. This is a measurement-correction experiment, not production readiness.
