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


## 5. Current-head first-update replication (2026-12-23)

- Workflow: **ADGI XOR First-Update Numerical Forensics**
- Run: `51205999550`
- Exact tested HEAD: `515bd6ef9afd6e3ba01f24bf821152bf527c7649`
- All four replica jobs and the comparison job succeeded.
- Comparison artifact: `17611380181`
- Replica artifacts: A `17610875380`, B `17611161652`, C `17609607575`, D `17610815466`.

The comparator reports `all_pairs_exact=true`: all 6 pairwise comparisons match exactly for all 16 seeds, including first-update forward tensors, loss, backward tensors, gradients and update fingerprints recorded by this instrumented runner. The four recorded CPUs were AMD EPYC 9V74 (A), AMD EPYC 9V45 (B), AMD EPYC 9V74 (C), and AMD EPYC 9V74 (D). All report Python 3.12.16, PyTorch 2.16.0+cpu, AVX512, one intra-op/inter-op thread, deterministic algorithms enabled, MKLDNN disabled, and build-config SHA256 `51a7e19a49d7124f8fbdb065c07e1d4feed0626cd3d3c4f82a663e64b74f2e52`.

This is positive exactness evidence for the four recorded AMD runner instances and this exact HEAD/seed batch. It does not establish Intel/AMD parity, cross-cloud reproducibility, or exactness for later updates.

## 6. Completed MKL_CBWR matrix: result and design limitation

- Workflow: **ADGI XOR MKL Conditional Numerical Reproducibility**
- Run: `51205999579`
- Exact tested HEAD: `515bd6ef9afd6e3ba01f24bf821152bf527c7649`
- All eight replica jobs and the comparison job succeeded.
- Comparison artifact: `17611477344`
- The artifact contains 28 pairwise comparisons over the same 16 seed IDs.
- Pairwise summary: 3/28 comparisons exact; 25/28 comparisons mismatched. Every mismatching pair differed for all 16 seeds. First mismatch stages vary between first-layer forward tensors, embedding backward tensors, loss, and in a small number of cases post-update fingerprints.

**This run does not provide a valid controlled estimate of the effect of `MKL_CBWR=COMPATIBLE`.** The eight matrix cells ran as eight independently allocated GitHub-hosted jobs, not as default/compatible arms on the same host. The actual CPU assignments were not paired by replica label: compatible jobs ran on Intel Xeon Platinum 8573C, Intel Xeon 6973P-C, AMD EPYC 7763, and AMD EPYC 9V74; default jobs ran on AMD EPYC 7763, AMD EPYC 9V74, AMD EPYC 9V45, and AMD EPYC 7763. Thus, for example, `A-compatible` and `A-default` are different CPU models and cannot be treated as a within-host contrast. The environment variable being set also does not by itself prove the PyTorch CPU kernels in this wheel use MKL or that this setting changes the relevant kernels.

Accordingly:
1. Do not claim that MKL compatibility mode improves, worsens, or has no effect on reproducibility from this matrix.
2. Do not attribute any mismatch to Intel, AMD, MKL, or CPU dispatch based on the replica labels.
3. Treat this workflow as a heterogeneous exploratory matrix only; its artifact remains useful for identifying observed first-mismatch stages, not for estimating a treatment effect.

## 7. Earlier per-update trajectory result (different HEAD; do not conflate)

- Workflow: **ADGI XOR Same-Seed Reproducibility Audit**
- Run: `51203138584`
- Tested HEAD: `8af1e23f69ce2d6e7cfed210f8cd55101dcc418b` (not the current HEAD).
- Four replica jobs and comparison job completed successfully.
- Multi-replica artifact: `17611136096`; trajectory/first-update forensic comparison artifact: `17611490976`.

The multi-replica comparison found only A–D exact; the other five pairs differed for all 16 seeds, with earliest recorded divergence at update 1. The accompanying first-update comparator localized A–B and B–D differences to the embedding backward tensor for all 16 seeds; A–C, B–C and C–D first differed in layer_000 forward tensors for 15 seeds and loss for one seed. All four runners were inferred as Azure from platform strings, so no cross-cloud comparison occurred. This is evidence for that older HEAD and those particular allocated runners only.

Do not combine this old trajectory result with the current-head exact first-update result as if they were one matched experiment: they differ in tested commit and runner allocation. The current-head same-seed trajectory repeat audit is still running (Run `51205999510`); only replica B had completed at the time of this update.

## 8. Required next controlled experiment

Replace the current eight-independent-job treatment matrix with four paired runner jobs. Inside each single job, launch two fresh Python processes sequentially on the same allocated host and same checked-out tree: one with `MKL_CBWR` unset and one with `MKL_CBWR=COMPATIBLE`. Both processes must receive the identical frozen seeds, parent state, input batches, optimizer/RNG initialization and software environment. Record host identity/CPU model/flags, PyTorch build configuration, whether MKL is actually present in the build, loaded numerical backends where observable, environment variables, and per-stage fingerprints. Compare the two arms within each job first, then compare paired deltas across hosts. Keep the CPU assignment observational; do not claim a CPU-family causal effect unless allocation or host selection is independently controlled.

The paired workflow must also include a mode-order reversal or repeated A/B/A sequence to detect state/order effects, and must fail closed if the two arms do not prove identical parent/input/RNG fingerprints. Until that controlled run completes, no MKL intervention is selected.


## 9. Paired same-host MKL contrast and comparator ordering correction

The exploratory eight-job matrix above cannot estimate a mode effect because default and compatible jobs were not paired on the same host. A follow-up workflow has now been added to the PR branch:

- Workflow: `.github/workflows/native-transformer-xor-mkl-cbwr-paired.yml`
- Comparator: `scripts/compare_xor_paired_mkl_cbwr.py`
- Tests: `tests/test_compare_xor_paired_mkl_cbwr.py`
- Workflow design: four independently allocated host jobs; each job launches three fresh Python processes sequentially on that same host in `default → MKL_CBWR=COMPATIBLE → default` order, using the identical 16 frozen XOR seeds.
- The paired comparator checks the CPU model, platform, Python/PyTorch versions, PyTorch build-config fingerprint, CPU flags/capability, thread settings, MKLDNN and deterministic settings remain fixed across the three processes. It verifies the expected environment-variable mode and fails closed if initial model, optimizer, RNG or batch fingerprints differ.
- The first and final default runs act as an order/state control. The four host-level default-to-compatible deltas are reported separately rather than pooled as if the hosts were identical.

A separate comparator-order defect was found while reviewing the earlier matrix: the previous implementation checked loss before forward activations. Since loss is downstream of the forward pass, that could mislabel a seed whose forward tensor and loss both differed. The comparator and regression tests have been corrected so the earliest-stage order is now: initial model/optimizer/RNG and batch identity; forward tensors in execution order; loss; backward tensors; per-parameter gradients; clipping and optimizer/update fingerprints. Historical artifacts retain the old comparator's stage labels and must be reprocessed or rerun under the corrected comparator before fine-grained stage counts are treated as definitive.

The paired workflow, comparator and tests are committed at HEAD `55dae3f6343bb383deb5e8d88e1719f483dd6640`. The branch head and PR were verified, but no Actions run for this exact commit had appeared at the time this note was written. Therefore this is an implemented experiment protocol, not an executed or validated result. No MKL intervention is selected, and PR #314 remains Draft/Open/unmerged.


## 9. Paired same-host MKL environment contrast (implementation added; cloud run pending)

The independent-job eight-cell matrix in §6 cannot estimate the effect of `MKL_CBWR`, because treatment and host allocation were not paired. A replacement workflow has now been added:

- Workflow: **ADGI XOR Paired Same-Host MKL Environment Contrast**
- Runner: one GitHub-hosted job per replica; each job executes all treatment processes sequentially on its single allocated host.
- Frozen seed batch: 20261329–20261344.
- Sequence: default A1, `MKL_CBWR=COMPATIBLE` B1, default A2, compatible B2, default A3, compatible B3. This includes repeated A/B/A and B/A/B contrasts and checks order/repeat effects.
- Each arm is a fresh Python process, but uses the same checked-out source, fixed seeds and deterministic setup.
- The wrapper fails closed unless all six arms have identical initial model, optimizer, RNG and batch fingerprints for every seed.
- It compares within-mode repeatability and paired treatment differences at the full first-update fingerprint level.
- The forensic environment record now includes PyTorch's MKL backend availability, in addition to the build configuration and runtime environment.

Implementation:
- `scripts/audit_xor_paired_mkl_environment.py`
- `tests/test_audit_xor_paired_mkl_environment.py`
- `.github/workflows/native-transformer-xor-paired-mkl-environment.yml`

The tests cover exact agreement, detectable treatment differences, and fail-closed initial-state mismatch. The new workflow is wired to run those tests before the paired experiment.

The implementation has been committed to this Draft PR branch. Its exact-HEAD cloud run is queued; no experimental result is available yet. Even if the paired arms differ, attribution to MKL is allowed only if the PyTorch build/backend diagnostics establish that the relevant execution path actually uses MKL. A set environment variable alone is not evidence of kernel use. No production training or rollback policy is changed.
