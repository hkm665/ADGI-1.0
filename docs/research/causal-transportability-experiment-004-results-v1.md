# ADGI-CT-EXP-004 — Measurement calibration and SIMEX results

**Cloud execution:** GitHub Actions run 50541483424 — SUCCESS.  
**Branch:** `chatgpt/causal-transportability-exp004-20261220`.  
**Commit:** `a89a83406550f86ebfb697884a5a07006f372e71`.  
**Runner blob:** `7d2e0c676533d402e67ec75635c2477f87d7822e`; exact checked-out blob binding verified.  
**Runtime:** Python 3.12.16, NumPy 2.5.5, Linux x86_64.  
**Formal design:** 100 replicates × 9 cells = 900 simulation replicates; seed 20261225; 6 SIMEX noise draws per lambda.  
**Validation:** py_compile passed; 3 focused tests passed. The full formal run completed successfully.

## 1. Design

Source modifier X~Beta(2,2), target X~Beta(4,2). Observed W=X+e with classical additive Gaussian measurement error. Source treatment randomized at 0.5. Outcome:
Y = 1 + 0.8X + 0.5X² + A(0.1 + 0.3X²) + Normal(0,1).

The target ATE is analytically 0.242857. Estimators receive source (W,A,Y) and target W. A paired validation sample (true X, observed W) of size 0, 250 or 1,000 is used only to estimate measurement-error SD. Three error SDs (0.10, 0.20, 0.30) were tested.

Compared:
- Naive polynomial outcome regression using W.
- SIMEX with known sigma (oracle upper bound).
- SIMEX using sigma estimated from the validation sample.

SIMEX uses lambda={0,0.5,1,1.5,2}, six noise replicates per lambda, quadratic coefficient extrapolation to lambda=-1, and target second-moment correction E[X²]=E[W²]-sigma².

## 2. Results

### Bias and RMSE

| Error SD | Validation n | Naive Bias / RMSE | Oracle SIMEX Bias / RMSE | Calibrated SIMEX Bias / RMSE |
|---:|---:|---:|---:|---:|
| 0.10 | 0 | −0.01263 / 0.03147 | −0.00561 / 0.03251 | — |
| 0.10 | 250 | −0.01197 / 0.03341 | −0.00618 / 0.03155 | −0.00368 / 0.03371 |
| 0.10 | 1,000 | −0.00853 / 0.03501 | −0.00185 / 0.03610 | −0.00140 / 0.03951 |
| 0.20 | 0 | −0.02725 / 0.04162 | −0.01670 / 0.04305 | — |
| 0.20 | 250 | −0.02400 / 0.03817 | −0.01499 / 0.03866 | −0.01464 / 0.03750 |
| 0.20 | 1,000 | −0.02384 / 0.04187 | −0.01221 / 0.04030 | −0.01174 / 0.04126 |
| 0.30 | 0 | −0.03426 / 0.04432 | −0.02386 / 0.04208 | — |
| 0.30 | 250 | −0.02767 / 0.03785 | −0.01770 / 0.04036 | −0.01931 / 0.03956 |
| 0.30 | 1,000 | −0.03813 / 0.04919 | −0.02994 / 0.05172 | −0.02996 / 0.05037 |

Validation SD estimates were close to truth: for true SD 0.10, estimates were 0.09950–0.09985; for 0.20, 0.19963–0.20064; for 0.30, 0.29900–0.29953.

## 3. Interpretation and preregistered assessment

1. **SIMEX consistently reduced absolute bias.** Oracle SIMEX reduced absolute bias in all nine cells. Validation-calibrated SIMEX also reduced absolute bias in all six cells where a validation sample existed.
2. **Bias reduction did not reliably reduce RMSE.** Validation-calibrated SIMEX had lower RMSE than naive regression in only 2 of 6 eligible cells (SD 0.20 with validation n=250 and n=1,000). It was worse in four other cells? The observed grid shows it was worse in three cells and better in two; the remaining cell is a close but still lower RMSE result at SD 0.20/n=1,000 included among the two. Therefore the exact count is **2 better / 4 worse** across six validation cells.
3. **Calibration precision is not the whole problem.** Even when sigma was estimated accurately, SIMEX extrapolation increased across-replicate variability and sometimes RMSE. Correcting attenuation can trade bias for variance.
4. **Oracle SIMEX is not a deployable arm.** It uses the true measurement SD and is an upper-bound diagnostic, not an available production estimator.
5. The preregistered validation-SIMEX RMSE criterion (improve in 6 of 9 cells) was **not met**. The denominator was also structurally inconsistent because the three zero-validation cells cannot produce a validation-calibrated estimate. This protocol flaw is recorded, not silently rewritten after observing results.

## 4. Engineering implications

- Measurement validity must remain a separate gate from overlap/ESS.
- A calibration record must bind measurement variable, instrument/version, population/domain, validation sample selection, sample size, error model, estimated parameters, uncertainty and freshness.
- SIMEX should be a declared correction/sensitivity arm, not an automatic replacement for naive estimates.
- Report both bias-oriented and variance-oriented metrics; never select a method from bias reduction alone.
- Validation sample representativeness and domain-specific measurement mechanisms require explicit checks.
- No confidence-interval coverage claim is made: this experiment has not validated SIMEX variance estimation.

## 5. CT-EXP-002 reproducibility defect closed by exact cloud rerun

The same cloud workflow fetched branch `chatgpt/causal-transportability-exp002-20261220`, checked out its current commit `b9afb1a7e0995dd233c7ce04c2feedf0b7422f89`, and verified the historical runner's Git blob SHA exactly equals the expected `083b1bd67f897b8484ba1848cf2cf16bd53b679e`. It then executed that exact checked-out file with the original 200-replicate seed and configuration.

The exact-checkout rerun reproduced the previously reported EXP-002 aggregate metrics (moderate shift, severe shift, small-source severe shift and measurement error) to floating-point precision. This closes the earlier local-copy/source-byte mismatch for EXP-002. The exact-checkout rerun JSON and provenance are preserved in the same cloud artifact as EXP-004.

## 6. Cloud artifact and limits

GitHub Actions artifact: `causal-transportability-exp004-a89a83406550f86ebfb697884a5a07006f372e71` (artifact ID 17331326533, 30-day retention). It contains:
- CT-EXP-004 full replicate-level JSON;
- CT-EXP-004 exact runner provenance;
- CT-EXP-002 exact-checkout provenance;
- CT-EXP-002 exact-checkout full rerun JSON.

Limitations: classical additive Gaussian measurement error only; pooled validation mechanism; fixed quadratic SIMEX extrapolation; no cross-fitting, heavy-tail robust variance, validated SIMEX confidence intervals, or external validation. This is not production readiness.
