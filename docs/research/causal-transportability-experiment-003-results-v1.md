# ADGI-CT-EXP-003 — Weight truncation versus abstention

**Formal run:** 200 replicates × 3 scenarios; seed 20261224.  
**Runner:** `experiments/causal_transportability/run_weight_policy_exp003.py`.  
**Runner commit:** `5d543593452ddd8f20e0b9720fc6a27a6c6fb571`.  
**Exact source binding:** verified. Local `git hash-object` = `5b675cd234b2f980270fb5d2ba7a4aff6c7dbd51`, identical to the GitHub fetched runner blob SHA.  
**Local checks:** py_compile passed; focused unittest 2 passed. GitHub Actions was not run.

## Results

| Scenario / policy | Bias | RMSE | 95% coverage | Mean CI width | Median capped ESS | Raw-ESS abstention |
|---|---:|---:|---:|---:|---:|---:|
| Moderate / none | +0.0041 | 0.0315 | 97.5% | 0.133 | 3,774 | 0% |
| Moderate / cap 10,25,50 | Same as none | Same | Same | Same | Same | 0% |
| Severe / none | −0.0009 | 0.3066 | 91.0% | 0.860 | 72.7 | 70% |
| Severe / cap 10 | −0.0527 | 0.0953 | 90.0% | 0.316 | 625.5 | 70% |
| Severe / cap 25 | −0.0406 | 0.1060 | 95.0% | 0.405 | 379.6 | 70% |
| Severe / cap 50 | −0.0352 | 0.1214 | 95.0% | 0.491 | 256.8 | 70% |
| Severe, n=1k / none | −0.0253 | 0.4581 | 86.0% | 1.199 | 26.4 | 100% |
| Severe, n=1k / cap 10 | −0.0586 | 0.1887 | 97.5% | 0.754 | 104.7 | 100% |
| Severe, n=1k / cap 25 | −0.0461 | 0.2338 | 95.5% | 0.934 | 63.8 | 100% |
| Severe, n=1k / cap 50 | −0.0335 | 0.2829 | 93.0% | 1.064 | 43.3 | 100% |

## Findings

1. **Truncation trades variance for bias.** In severe shift, cap=10 reduced RMSE from 0.3066 to 0.0953, but introduced bias −0.0527. This is not a free correction; it changes the effective weighting target.
2. **Truncation must never clear the overlap gate.** In the small-source scenario, cap=10 raised median *capped* ESS to 104.7, above the nominal threshold, while median *raw* ESS remained 26.4. The system must still abstain in 100% of replicates. The gate is computed from raw weights before any mitigation.
3. **A better interval is not proof of identification.** Coverage improvements under caps occur with changed estimand weighting and do not establish unbiased recovery of the original target ATE.
4. Moderate-shift weights never reached the tested caps, so all cap policies were identical.

## Engineering decision

Keep weight truncation as an explicit, versioned sensitivity/mitigation policy, never as an automatic way to convert a failed overlap check into PASS. Preserve both raw and transformed weight diagnostics, and bind the gate decision to raw-weight evidence. Report the resulting estimand distortion and sensitivity across cap values. The ESS=100 threshold remains benchmark-specific.

## Limits

Synthetic randomized source trial, one continuous modifier and fixed Beta shifts. No treatment confounding, real-world validation, adaptive clipping, cross-fitting or independent CI run. Plug-in influence-function intervals remain approximate under extreme tails. This is not production readiness.
