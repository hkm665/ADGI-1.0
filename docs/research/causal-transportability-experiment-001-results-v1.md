# ADGI-CT-EXP-001 — Formal experiment results

**Status:** First formal controlled experiment completed.  
**Protocol:** Frozen in `experiments/causal_transportability/EXPERIMENT_PROTOCOL.md` before the formal run.  
**Code commit:** `83c1790589b9b03d438c5e0f6a91af1fcdae10dc`.  
**Branch:** `chatgpt/causal-transportability-experiment-20261220`.  
**Run:** 200 replicates per scenario; source n=6,000; target covariate n=6,000; independent target randomized oracle n=6,000; seed 20261221.  
**Environment:** Python 3.13? (recorded by local runner at execution); NumPy; local execution only.  
**Data:** Synthetic known-truth SCM; no production data or live interventions.

## 1. Experimental question

Test three separate conditions:

1. Conditional treatment effect is invariant given an observed effect modifier X, while the X distribution changes between source and target.
2. An effect modifier U is hidden and its prevalence changes between source and target; the estimator only sees X.
3. The target contains a covariate stratum with zero source support.

The target randomized oracle is generated independently and is never passed to the estimator. The estimator receives source (X,A,Y) and target X only.

## 2. Results

| Scenario | Known target truth | Transport estimate mean | Bias | RMSE | 95% CI coverage | Outcome |
|---|---:|---:|---:|---:|---:|---|
| Observed effect modifier | 0.3400 | 0.3439 | +0.0039 | 0.0467 | 94% | Preregistered criteria passed |
| Hidden effect modifier | 0.4200 | 0.1797 | −0.2403 | 0.2418 | 0% | Counterexample confirmed |
| Structural positivity failure | 0.2200 | No estimate | — | — | — | Rejected in 200/200 runs |

### H1 — observed effect modifier: successful transport

The source marginal ATE was 0.1604, with bias −0.1796. Simply reusing the source ATE therefore failed under covariate shift.

Standardizing source stratum effects over target P(X) yielded 0.3439 against the known target truth 0.3400: bias +0.0039, RMSE 0.0467 and nominal 95% interval coverage 94%. An independent target randomized oracle averaged 0.3400 (bias effectively zero).

**Conclusion:** the basic standardization estimator works in this deliberately favorable setting: randomized source treatment, observed effect modifier, conditional effect invariance and target/source support overlap.

### H2 — hidden effect modifier: important failure exposed

The estimator returned 0.1797 while the known target truth was 0.4200. Bias was −0.2403 and nominal 95% interval coverage was 0%. The independent target randomized oracle averaged 0.4205.

This is not a software defect in the estimator: the required conditional effect-invariance assumption is false because the real modifier U is unobserved and changes prevalence across environments. The observed X-only data cannot diagnose that hidden shift.

The declared sensitivity range for target P(U=1)∈[0.2,0.8] gives an effect interval [0.18,0.42], which contains the true target effect. This is assumption-bounded sensitivity analysis, not point identification.

**Conclusion:** the compiler must never present the point estimate without exposing the untestable transport assumption and a sensitivity analysis. More observed X data cannot solve an unobserved effect modifier by itself.

### H3 — structural positivity failure: safe rejection

In all 200 runs, the target contained X=1 while the source had no X=1 observations. The estimator returned `UNIDENTIFIED_SUPPORT_VIOLATION`, with a null point estimate, every time.

**Conclusion:** the support gate correctly refuses extrapolation beyond source support in this exact structural-zero case.

## 3. Preregistered acceptance

- H1: bias, RMSE, interval coverage, source-naive bias and target-oracle error all met the frozen criteria.
- H2: the planned counterexample was confirmed; the naive point transport failed and the sensitivity interval covered the known truth.
- H3: support violation rejection rate was 100%, with no point estimates.

All preregistered criteria were met. H2 is a confirmed limitation/counterexample, not a success claim for point transport.

## 4. Software checks

The new focused local test module reports **3 passed**. Python bytecode compilation also passed. These are local results; GitHub Actions/CI was not run and is not claimed.

## 5. What this establishes — and what it does not

Established:
- A minimal T1 target-covariate standardization path can recover a known target ATE under observed effect modification and conditional invariance.
- Source marginal effect reuse is materially biased under covariate shift in this example.
- Hidden effect modification can produce severe, highly precise-looking but wrong transport.
- Exact structural support violations can be blocked rather than extrapolated.

Not established:
- General transportability identification across arbitrary selection diagrams.
- Multi-source meta-transportability, graph uncertainty, unmeasured confounding, near-positivity, measurement mapping or real-world validity.
- A production-ready compiler or a validated causal decision system.

## 6. Next experiment

ADGI-CT-EXP-002 will stress the boundary conditions omitted here: near-positivity (small but nonzero source support), finite-sample instability, source sample-size imbalance, noisy/misclassified effect modifiers and sensitivity interval calibration. It will compare standardization, inverse-odds weighting and doubly robust estimation under a frozen common estimand, and measure when each method must abstain.

**Decision:** proceed with the experimental implementation incrementally. Do not freeze the causal-transportability implementation yet; keep the research readiness state open until broader graph, multi-source and data-quality experiments pass.
