# CT-EXP-018: First Paired Pilot Results

**Status:** exploratory pilot completed; candidate remains NOT ADOPTED pending stronger coverage validation.  
**Workflow:** Causal Transportability EXP-010 Run #19, SUCCESS.  
**Commit:** `0e06ddf52523aa081e2bd741f24c5954d4934b92`  
**Artifact:** `causal-transportability-ct-exp018-pilot-0e06ddf52523aa081e2bd741f24c5954d4934b92` (ID `17355249810`; SHA-256 `1a227b451658bb8c4c0f789d9e8f36264785cfa9b40e61bf3454c7a64d98d1f4`)

## 1. Design

- 30 paired replicates in each of the six frozen EXP-010 scenario/bandwidth cells (180 total).
- Same DGP, seed schedule, 512-per-domain subsamples, source ATE interval, and target interval construction for both methods.
- Existing McDiarmid bound compared against CT-EXP-018's weighted-embedding Hilbert empirical-Bernstein bound.
- Candidate uses fixed, prespecified RBF bandwidth within each cell and `alpha_MMD=0.025`, split equally across source and target.
- The CI ran the existing focused EXP-010 tests plus the new CT-EXP-018 tests, then executed this pilot and uploaded its JSON artifact.
- Formal simulation job was SKIPPED. No formal run was triggered.

## 2. Results

| Cell | McDiarmid mean MMD upper | Candidate mean MMD upper | McDiarmid target width | Candidate target width | Paired width change (candidate − old) |
|---|---:|---:|---:|---:|---:|
| Moderate, ell=1 | 0.4234 | 0.4018 | 0.4117 | 0.4030 | -0.00864 |
| Moderate, ell=2 | 0.4072 | 0.3201 | 0.4052 | 0.3703 | -0.03486 |
| Severe, ell=1 | 0.4546 | 0.4356 | 0.4242 | 0.4166 | -0.00758 |
| Severe, ell=2 | 0.4461 | 0.3644 | 0.4207 | 0.3881 | -0.03266 |
| Severe-small-source, ell=1 | 0.4550 | 0.4363 | 0.6307 | 0.6232 | -0.00750 |
| Severe-small-source, ell=2 | 0.4483 | 0.3668 | 0.6280 | 0.5954 | -0.03260 |

Both methods covered the analytic population MMD in 30/30 replicates in every cell. Both target intervals covered the analytic target ATE in 30/30 replicates in every cell.

## 3. Interpretation

1. The candidate reduced mean target interval width in all six cells. The gain is modest for `ell=1` (about 0.0075–0.0086) and larger for `ell=2` (about 0.0326–0.0349).
2. The pattern is consistent across moderate, severe, and severe-small-source scenarios; the bandwidth materially influences the gain.
3. These 30/30 outcomes are **not** evidence that nominal coverage has been established. With only 30 replicates per cell, Monte Carlo uncertainty is too large to certify a 97.5% MMD upper-bound coverage target or 95% combined target interval coverage.
4. This pilot verifies code-path integration, paired comparison, and absence of an obvious catastrophic undercoverage signal. It does not validate the candidate as a production confidence bound.
5. The exact conditional-effect invariance assumption is built into this synthetic DGP. The experiment says nothing about identifying that assumption in real environments.

## 4. Decision and next gate

**Keep the candidate isolated; do not replace McDiarmid yet.** The first pilot is promising enough to justify a preregistered, higher-replicate paired coverage study, but not enough to justify a formal replacement.

Before any formal study:
- verify the implementation against a second independent finite-dimensional reference calculation and test numerical behavior at larger caps;
- predeclare the replicate count and coverage acceptance rule;
- include a negative-control DGP with small covariate MMD but nonzero conditional-effect drift, and confirm the causal certification gate refuses unsupported invariance;
- retain McDiarmid as fallback and report all six cells separately.

No formal simulation is authorized by this result. The EXP-010 formal run gate and CT-EXP-017 formal workflow remain unchanged.

## 5. Zero-MMD / effect-drift negative control

A deterministic regression test now constructs identical source/target covariate samples (therefore weighted empirical MMD is exactly zero) while assigning a nonzero target conditional-effect shift of 0.15. The test verifies:
- the MMD calculation reports zero empirical covariate discrepancy;
- with conditional-effect invariance unaccepted and no finite drift bound, `certification_gate` rejects certification with `TARGET_EFFECT_DRIFT_UNBOUNDED`;
- `target_interval` returns the full real line when the drift bound is omitted;
- an explicitly supplied drift bound of 0.15 yields a sensitivity interval that contains the shifted target effect, without claiming the invariance premise has been proven.

This negative-control test passed in Run #21 (SUCCESS). Run #21 also reran the focused EXP-010/CT-EXP-018 test suite and the 30-replicate paired pilot successfully; the formal-simulation job remained SKIPPED.

This is a deterministic contract test of the causal gate, not a Monte Carlo study of drift-detection power. It establishes the intended fail-closed behavior: small or zero covariate MMD cannot by itself certify causal effect invariance.
