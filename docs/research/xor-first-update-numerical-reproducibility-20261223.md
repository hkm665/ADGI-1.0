# XOR first-update numerical reproducibility: CPU-family follow-up

Date: 2026-12-23  
Repository: `hkm665/ADGI-1.0`  
Branch: `chatgpt/xor-seed-reproducibility-audit-20261222`  
Experiment commit: `8af1e23f69ce2d6e7cfed210f8cd55101dcc418b`

## Scope

This note records cloud-run evidence only. It does not claim that a CPU vendor, instruction set, BLAS dispatch path, or cloud provider caused the numerical divergence. No production training behavior or rollback policy is changed.

## 1. First-update four-replica run

- Workflow: **ADGI XOR First-Update Numerical Forensics**
- Run: `51203138602`
- Head: `8af1e23f69ce2d6e7cfed210f8cd55101dcc418b`
- Result: all four replica jobs and the comparison job succeeded.
- Comparison artifact: `17608013335`
- Replica artifacts:
  - A: `17608694130`
  - B: `17609835090`
  - C: `17609905436`
  - D: `17609066343`

All replicas used Python 3.12.16, PyTorch 2.16.0+cpu, one intra-op thread, one inter-op thread, deterministic algorithms enabled, MKLDNN disabled, and the same PyTorch build-config SHA256 `51a7e19a49d7124f8fbdb065c07e1d4feed0626cd3d3c4f82a663e64b74f2e52`. PyTorch reported CPU capability `AVX512` for all four replicas.

| Replica | CPU model | Pairwise first-update result |
|---|---|---|
| A | AMD EPYC 9V74 80-Core | Exact with B and D |
| B | AMD EPYC 9V45 96-Core | Exact with A and D |
| C | Intel Xeon Platinum 8573C | Differs from A, B and D |
| D | AMD EPYC 9V74 80-Core | Exact with A and B |

For all 16 seeds:
- A–B: exact first-update records, 0 mismatches.
- A–D: exact first-update records, 0 mismatches.
- B–D: exact first-update records, 0 mismatches.
- A–C, B–C and C–D: 16/16 seeds mismatch.
- In each Intel-vs-AMD comparison, 15 seeds first differ at `first_update.forward_tensor_sha256.layer_000`; one first differs at `first_update.loss_hex`.

This is a strong association in this four-run sample between the Intel runner and the observed first-update difference, while two distinct AMD CPU models agree exactly. It is not a causal CPU-vendor finding: runner allocation was not randomized or pinned, host/region details may differ, and CPU capability labels do not establish identical executed instruction paths.

## 2. Controlled MKL conditional-reproducibility experiment

A second workflow was added in the same commit:

- Workflow: **ADGI XOR MKL Conditional Numerical Reproducibility**
- Run: `51203138764`
- Four replicas under default mode and four under `MKL_CBWR=COMPATIBLE`.
- Frozen seed batch: 20261329–20261344.
- The runner records CPU capability and relevant runtime environment variables, including `MKL_CBWR`, `MKL_NUM_THREADS`, `MKL_DEBUG_CPU_TYPE`, and OpenMP/OpenBLAS thread controls.
- The comparator consumes all eight artifacts and emits pairwise first-mismatch stages.

At the time this note was written, all four default-mode artifacts had uploaded successfully (A `17608957408`, B `17607424576`, C `17607628820`, D `17607818946`). The four compatible-mode replica jobs were still running; therefore there is no result yet about whether `MKL_CBWR=COMPATIBLE` reduces or removes the cross-CPU mismatch.

The default-mode arm is a separate four-run sample from Run `51203138602`; replica labels are not CPU-pinning guarantees. Final interpretation must match actual recorded CPU models and runtime environment, not the A/B/C/D labels.

## 3. Same-seed trajectory repeatability

Workflow **ADGI XOR Same-Seed Reproducibility Audit**, Run `51203138584`, was still running when this note was prepared. It repeats each of the 16 seeds twice per runner and records every parent update, so the comparison can identify the exact earliest divergent update rather than the earliest point in a sparse sampling schedule. No conclusion is drawn until all replica artifacts and the comparison job complete.

## 4. Decision boundary

1. Do not infer a production determinism guarantee from these synthetic XOR experiments.
2. Do not attribute the effect to CPU vendor, MKL, oneDNN, compiler, host region, or cloud provider until a controlled contrast isolates that variable.
3. Do not enable automatic rollback or change the training readiness gate based on these results.
4. Keep PR #314 Draft/Open/unmerged. Continue with the MKL-compatible contrast and exact per-update trajectory comparison before choosing the next intervention.
