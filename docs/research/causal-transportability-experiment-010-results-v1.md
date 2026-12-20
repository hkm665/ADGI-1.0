# CT-EXP-010 Results and Independent Artifact Audit

**Status:** Cloud execution SUCCESS; artifact integrity and row-level deterministic audit PASS.  
**Runner commit:** `114c3a6ea908e51dfd00dd86b4eb57a79979825e`  
**Runner Git blob:** `4220337dbd00433877d6686764e10d485c36377f`  
**Workflow run:** `50586584934`  
**Artifact ID:** `17349029193`  
**Artifact ZIP SHA-256 (independently recomputed):** `4d8c062184bf0a1e9306dc7de13ae215ad0d455bb681e0a29dec41459a4c7d36`  
**Artifact size:** 554,361 bytes

## 1. Execution and integrity

The corrected workflow completed both jobs successfully:
- focused deterministic tests: SUCCESS;
- formal simulation: SUCCESS;
- exact runner-blob/provenance step: SUCCESS;
- artifact upload: SUCCESS.

Artifact files:
- `ct_exp_010_summary.json`
- `ct_exp_010_rows.json`
- `ct_exp_010_cloud_provenance.json`

The provenance manifest binds the run to the runner commit and Git blob above and sets `verified=true`. The ZIP SHA-256 was independently recomputed after download. The artifact contains exactly 6,000 raw rows: 3 scenarios × 2 bandwidths × 1,000 replicates. All 6,000 (scenario, bandwidth, replicate) keys are unique and complete. All numeric outputs are finite.

A separate deterministic audit recomputed, for every raw row:
1. the source ATE sub-Gaussian radius from the fixed arm counts;
2. the McDiarmid MMD upper bound from the empirical MMD and actual MMD subsample sizes;
3. both target interval endpoints from the source interval and (B_\tau D_U).

All 18,000 endpoint/formula checks passed (three checks per row). Every target interval contains the exact analytic target ATE. Every reported MMD upper bound exceeds the analytic population MMD in this synthetic benchmark. This is a row-level artifact consistency audit, not an external validation.

## 2. Primary results

Each cell has 1,000 outer replicates. Empirical MMD uses a prespecified random subsample of 512 source and 512 target covariate observations; its McDiarmid correction uses those actual subsample sizes. Source ATE intervals use all randomized source trial observations.

| Scenario | RBF \(\ell\) | Source coverage | Target coverage | Mean target interval width | Mean empirical MMD | Mean MMD upper |
|---|---:|---:|---:|---:|---:|---:|
| Moderate | 1 | 99.9% | 100.0% | 0.4115 | 0.0729 | 0.4230 |
| Moderate | 2 | 99.8% | 100.0% | 0.4052 | 0.0572 | 0.4073 |
| Severe | 1 | 99.9% | 100.0% | 0.4238 | 0.1036 | 0.4537 |
| Severe | 2 | 99.6% | 100.0% | 0.4209 | 0.0964 | 0.4464 |
| Severe-small-source | 1 | 99.8% | 100.0% | 0.6303 | 0.1039 | 0.4540 |
| Severe-small-source | 2 | 99.7% | 100.0% | 0.6275 | 0.0969 | 0.4470 |

The exact target ATE / population MMD audit oracles are unchanged from the preregistered analytic formulas:
- Moderate, \(\ell=1\): target ATE 0.0570602; population MMD 0.0452145.
- Moderate, \(\ell=2\): target ATE 0.1309774; population MMD 0.0368196.
- Severe, \(\ell=1\): target ATE 0.0476767; population MMD 0.0862719.
- Severe, \(\ell=2\): target ATE 0.1223624; population MMD 0.0852072.

The severe and severe-small-source Gaussian designs retain an infinite source-to-target density-ratio second moment; the MMD/RKHS route remains operational in this synthetic invariant-effect DGP without estimating that ratio.

## 3. Interpretation: valid but currently too conservative for precision use

All six target-interval cells achieved 100% empirical coverage in 1,000 replicates, and all six source intervals had 99.6–99.9% empirical coverage. The observed target coverage is consistent with the deliberately conservative union-bound construction; it does not demonstrate a sharp or efficient interval.

The central practical finding is interval width. Mean target interval widths are approximately 0.405–0.424 in the two full-source scenarios and 0.627–0.630 in the severe-small-source scenario. Mean MMD upper bounds (approximately 0.407–0.454) are far above the exact population MMD values (approximately 0.037–0.086). This gap is driven by the conservative McDiarmid correction at 512 observations per domain, not by an observed failure of the RKHS transport inequality.

Therefore EXP-010 establishes a first executable, conservative density-ratio-free transport interval under the stipulated assumptions; it does **not** establish useful precision at the present sample sizes. The next research task should target tighter finite-sample MMD uncertainty quantification and a controlled sample-size/compute trade-off, while retaining a valid coverage argument. Do not silently replace the current bound with an unproved tighter formula.

## 4. Scope and limitations

- Synthetic Gaussian covariate environments and known RBF kernel-section treatment effect only.
- Conditional treatment-effect invariance and RKHS norm bound are true by DGP construction, not inferred from observed data.
- The kernel bandwidths are prespecified; no adaptive kernel-selection claim is tested.
- The first runner does not implement AIPW comparison, effect-drift simulation, support-separation simulation, or the full adversarial protocol matrix.
- MMD does not certify causal identification, absolute continuity, support overlap, measurement invariance, or conditional-effect invariance.
- 1,000 replicates per cell provide Monte Carlo evidence, not production certification.

## 5. Decision

**EXP-010 primary runner execution: PASS.**  
**Artifact integrity and row-level audit: PASS.**  
**Practical precision at current sample sizes: NOT ESTABLISHED / intervals are wide.**  
**Overall implementation readiness: NOT READY FOR IMPLEMENTATION FREEZE.**

The earlier invalid run `50586447990` remains excluded; only corrected run `50586584934` is used here.
