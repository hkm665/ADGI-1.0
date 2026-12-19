# ADGI-CT-EXP-002 — Formal estimator comparison results

**Status:** Four-scenario numerical experiment completed; one reproducibility-binding defect remains open.  
**Protocol:** `experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP002.md`, frozen before the 20261223 run.  
**Runner commit:** `127e57f9abf1ceff784a786cf4ee58d4dd91c674`.  
**Branch:** `chatgpt/causal-transportability-exp002-20261220`.  
**Run:** 200 replicates × 4 scenarios; seed 20261223.  
**Runtime:** Python 3.13.5; NumPy 2.3.5; Linux x86_64.  
**Local checks:** py_compile passed; focused unittest 3 passed. GitHub Actions was not run.

## 1. Estimand and comparison

The target ATE is defined by a continuous modifier (Z), with true effect (	au(z)=0.1+0.3z^2). The source treatment is randomized. Source and target covariate distributions differ by scenario. Estimators see only observed (Z_{obs}), source ((Z_{obs},A,Y)), and target (Z_{obs}); true (Z) and target truth are evaluation-only.

Compared methods:
- Standardization using a linear treatment-effect model in observed (Z).
- Inverse-odds weighting (IOW) using pooled-domain selection odds.
- Doubly robust (DR) transported ATE using outcome-regression contrasts plus weighted source residual correction.

The shared overlap gate abstains when source-weight ESS < 100 or the selection model does not converge. This is a benchmark-specific threshold, not a universal rule.

## 2. Results

| Scenario | Truth | Median ESS | Abstention | Method | Bias | RMSE | 95% CI coverage |
|---|---:|---:|---:|---|---:|---:|---:|
| Moderate shift | 0.2429 | 3,774 | 0% | Standardization | −0.0057 | 0.0298 | 95.5% |
| Moderate shift | 0.2429 | 3,774 | 0% | IOW | −0.0036 | 0.0307 | 98.0% |
| Moderate shift | 0.2429 | 3,774 | 0% | DR | −0.0029 | 0.0297 | 96.0% |
| Severe shift | 0.2607 | 72.7 | 70% | Standardization | −0.0435 | 0.0850 | 89.5% |
| Severe shift | 0.2607 | 72.7 | 70% | IOW | −0.0225 | 0.3174 | 89.5% |
| Severe shift | 0.2607 | 72.7 | 70% | DR | −0.0619 | 0.7613 | 97.5% |
| Severe shift, small source | 0.2607 | 26.4 | 100% | Standardization | −0.0535 | 0.1990 | 92.5% |
| Severe shift, small source | 0.2607 | 26.4 | 100% | IOW | −0.0202 | 0.5145 | 81.0% |
| Severe shift, small source | 0.2607 | 26.4 | 100% | DR | −0.0075 | 1.1550 | 89.5% |
| Measurement error | 0.2429 | 4,748 | 0% | Standardization | −0.0269 | 0.0392 | 85.0% |
| Measurement error | 0.2429 | 4,748 | 0% | IOW | −0.0306 | 0.0427 | 84.0% |
| Measurement error | 0.2429 | 4,748 | 0% | DR | −0.0253 | 0.0393 | 83.0% |

## 3. Findings

### A. Moderate shift: all three methods work in this design

All methods met the preregistered criteria: absolute bias <0.015, RMSE <0.05, and 95% interval coverage between 90% and 99%. DR had the lowest RMSE (0.0297), but the difference from standardization (0.0298) was negligible. This does not establish a general DR advantage.

### B. Severe shift: weight instability dominates

Under Beta(2,5) source versus Beta(5,2) target, median ESS fell to 72.7 and median maximum weight rose to 392.7. The gate abstained in 70% of runs, meeting the preregistered ≥60% criterion.

IOW RMSE rose to 0.3174 and DR RMSE to 0.7613. The nominal 95% coverage figures must not be read as proof of reliability: the intervals became very wide (mean width 0.86 for IOW and 1.28 for DR). A method may cover by becoming uninformatively imprecise.

### C. Severe shift plus small source: mandatory abstention

With source n=1,000, median ESS fell to 26.4 and the gate abstained in all 200 runs, meeting the preregistered ≥90% criterion. IOW and DR had very large RMSE (0.5145 and 1.1550 respectively). Candidate point estimates are diagnostic only and must not be used when the gate abstains.

### D. Measurement error: overlap diagnostics can look healthy while estimates are wrong

With measurement noise SD=0.20, median ESS remained high (4,748), so the overlap gate did not abstain. Nevertheless all three methods had bias around −0.025 to −0.031 and interval coverage only 83–85%.

**Important:** an ESS/overlap gate cannot certify measurement validity. The system needs a separate measurement-model/calibration evidence requirement; absent such evidence, it must disclose the assumption and may need to abstain even with excellent apparent overlap.

## 4. Preregistered criteria

- Moderate-shift bias/RMSE/coverage criteria: met by all three estimators.
- Severe-shift ESS below 100 and abstention ≥60%: met (70%).
- Severe-shift/small-source abstention ≥90%: met (100%).
- Measurement-error case: reported as an assumption-violation stress test; no unbiasedness pass criterion was imposed.

## 5. Reproducibility and execution caveat

The committed runner is at `experiments/causal_transportability/run_estimator_comparison_exp002.py`, commit `127e57f9abf1ceff784a786cf4ee58d4dd91c674`, repository blob `083b1bd67f897b8484ba1848cf2cf16bd53b679e`.

The local execution copy used the same estimator equations and produced the reported numerical results, but its SHA-256 (`4f6d5f4aff9c122516a7ad3de9f3fae08953b1025c81163a479b9569ed05b1e4`) differs from the fetched repository runner SHA-256 (`cf83425bb50db0756105eb435b781fad6005861e9c74434637cc4f534fe3224e`). Therefore byte-for-byte source-to-run binding is **not verified**. The aggregate results are useful experimental evidence, but this provenance defect must be closed by rerunning from an exact checkout before any implementation freeze or external audit claim.

The full local replicate-level JSON artifact was generated (807,110 bytes) and is available as the execution artifact; the repository contains the aggregate summary at `artifacts/causal_transportability/ct_exp_002_summary.json`.

## 6. Engineering implications and next experiment

1. Keep standardization, IOW and DR as distinct estimators; do not assume DR always wins.
2. Keep overlap/ESS and measurement validity as independent gates.
3. Preserve weight distribution, ESS, maximum weight, interval width and abstention status; never report only a point estimate.
4. Calibrate ESS thresholds by design/use tier; 100 is not universal.
5. Add measurement validation/calibration, errors-in-variables correction and sensitivity analysis.
6. Add cross-fitting and more reliable variance estimation; the present plug-in intervals need stress testing under heavy tails.
7. Close exact source-to-run byte binding and independent reproduction.

**Decision:** CT-EXP-002 supports continuing implementation incrementally, but not implementation freeze. The next experiment should test weight truncation/stabilization versus abstention, calibrated measurement-error correction, cross-fitting, and variance/coverage under heavy-tailed weights.
