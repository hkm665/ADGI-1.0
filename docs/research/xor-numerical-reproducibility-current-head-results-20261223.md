# XOR numerical reproducibility: current-head CPU and MKL paired results

Date: 2026-12-23  
Repository: `hkm665/ADGI-1.0`  
Branch: `chatgpt/xor-seed-reproducibility-audit-20261222`  
Tested HEAD: `91f5f40ac646b2579444d0c94969d4f26b036218`

This addendum records results read from GitHub Actions logs and artifacts. It does not modify production training behavior, rollback policy, or readiness gates.

## 1. Four-replica first-update numerical forensics

- Workflow: **ADGI XOR First-Update Numerical Forensics**
- Run: `51239292114`
- Comparison job: `158275814126`
- Comparison artifact: `17624018537`
- Seed batch: 20261329–20261344 (16 seeds)
- All four replica jobs and the comparison job completed successfully.

Recorded runner environments:

| Replica | CPU model | Python | PyTorch | MKL backend available | MKL backend enabled flag |
|---|---|---|---|---|---|
| A | AMD EPYC 9V45 96-Core | 3.12.16 | 2.16.0+cpu | true | not exposed |
| B | AMD EPYC 9V74 80-Core | 3.12.16 | 2.16.0+cpu | true | not exposed |
| C | Intel Xeon Platinum 8573C | 3.12.16 | 2.16.0+cpu | true | not exposed |
| D | AMD EPYC 9V45 96-Core | 3.12.16 | 2.16.0+cpu | true | not exposed |

All four runners reported the same PyTorch build configuration, including MKL linkage (`BLAS_INFO=mkl`), AVX512 CPU capability, one intra-op/inter-op thread, deterministic algorithms enabled, and MKLDNN disabled. The platform string was Azure Linux for all four. The environment variable `MKL_CBWR` was unset in this run.

Pairwise first-update comparison:

| Pair | Result over 16 seeds | First mismatch |
|---|---|---|
| A–B | exact, 0/16 mismatches | none |
| A–C | 16/16 mismatch | `first_update.forward_tensor_sha256.layer_000` |
| A–D | exact, 0/16 mismatches | none |
| B–C | 16/16 mismatch | `first_update.forward_tensor_sha256.layer_000` |
| B–D | exact, 0/16 mismatches | none |
| C–D | 16/16 mismatch | `first_update.forward_tensor_sha256.layer_000` |

For the first seed in each mismatching pair, numeric summary deltas are very small (for example, layer-000 forward max delta approximately `7.45e-9` and L2 delta approximately `3.07e-10`). Hash inequality therefore detects bitwise divergence, not by itself a meaningful quality regression.

Interpretation: this four-run sample shows exact agreement among the three AMD-assigned replicas and a consistent first-layer mismatch in all three Intel-vs-AMD pairs. This is an observed association, not proof of CPU-vendor causality. Host allocation, microarchitecture, instruction dispatch, numerical-library behavior, and unobserved runtime details are not independently controlled. The fact that MKL is available and linked in the PyTorch build does not prove that the specific divergent operator used an MKL kernel.

## 2. Same-host paired MKL_CBWR A/B/A experiment

- Workflow: **ADGI XOR Paired MKL Same-Host Reproducibility**
- Run: `51239292077`
- Comparison job: `158286408812`
- Comparison artifact: `17625183982`
- Per-host artifacts:
  - A: `17625710883`
  - B: `17624362373`
  - C: `17625477801`
  - D: `17624132959`
- Seed batch: 20261329–20261344 (16 seeds)
- All four paired runner jobs and the comparison job completed successfully.

Each host ran three fresh processes sequentially: default → `MKL_CBWR=COMPATIBLE` → default-after. Comparator output:

```json
{
  "compatible_to_default_mismatch_seed_counts": [16, 16, 16, 16],
  "default_repeat_mismatch_seed_counts": [0, 0, 0, 0],
  "default_to_compatible_mismatch_seed_counts": [16, 16, 16, 16]
}
```

Thus, on every one of the four allocated hosts:
- The two default-mode executions matched exactly for all 16 seeds.
- Every seed differed between default and compatible mode.
- Returning to default reproduced the default result exactly.

This is strong evidence that the `MKL_CBWR` environment-mode contrast changes the numerical execution result in this specific PyTorch CPU build and experiment. The PyTorch build reports MKL linkage and backend availability; the runtime `mkl_backend_enabled` diagnostic is not exposed. Therefore the experiment does not yet prove which exact operator dispatched through MKL or that MKL is the only mechanism affected by the environment variable.

The result does **not** show that compatible mode is more accurate, more stable in a general sense, or preferable for training. It shows repeatable mode-dependent numerical behavior under the tested setup.

## 3. Same-seed full-trajectory audit status

- Workflow: **ADGI XOR Same-Seed Reproducibility Audit**
- Run: `51239292049`
- The four replica jobs completed their 16-seed double-run reproducibility stage successfully.
- At the time this addendum was prepared, replicas C and D had completed the subsequent first-update capture; A and B were still capturing first-update traces.
- No complete final trajectory comparison conclusion is recorded here. Do not treat successful within-run repeatability as proof of cross-host trajectory equality.

## 4. Decision boundary and next experiment

1. Preserve the current finding as a reproducible environment-mode effect, not an endorsement of `MKL_CBWR=COMPATIBLE`.
2. Do not change production defaults, optimizer settings, training algorithms, rollback policy, or release gates based on synthetic XOR evidence.
3. Next isolate the first divergent operator and backend path: record operator-level dispatch where available, compare MKL and oneDNN availability/use, and add a same-host control that changes only the relevant backend setting while retaining identical parent/input/RNG fingerprints.
4. Keep PR #314 Draft/Open/unmerged. Do not merge or release until the complete trajectory audit and the follow-up controlled evidence are reviewed.
