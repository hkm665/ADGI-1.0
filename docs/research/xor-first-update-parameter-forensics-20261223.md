# XOR first-update per-parameter and optimizer-state forensics

Date: 2026-12-23  
Repository: `hkm665/ADGI-1.0`  
PR: #315 — `chatgpt/xor-per-parameter-update-forensics`  
Tested HEAD: `157f806ae49820c7ec7c190509294394a6be9525`  
Workflow run: `51314129000`  
Comparison artifact: `17655248584`  
Replica artifacts: A `17656955223`, B `17655004461`, C `17656725720`, D `17656386172`

## Scope and completion

All four replica jobs and the comparison job completed successfully. The runner and comparator compiled; comparator unit tests passed on all four replicas; all four captures reported `within_runner_exact_all=true`.

Frozen batch: 16 seeds, 20261329–20261344. Software: Python 3.12.16, PyTorch 2.16.0+cpu, same PyTorch build-config SHA256, one intra-op/inter-op thread, deterministic algorithms enabled, MKLDNN disabled.

## Environment mapping

| Replica | CPU | Platform |
|---|---|---|
| A | AMD EPYC 9V74 80-Core, AVX512 | Azure Linux |
| B | AMD EPYC 9V74 80-Core, AVX512 | Azure Linux |
| C | Intel Xeon 6975P-C, AVX512 | AWS Linux |
| D | AMD EPYC 9V74 80-Core, AVX512 | Azure Linux |

Correction to preliminary interpretation: replica D is **AMD EPYC 9V74**, not EPYC 7763. The actual four-way comparison has three AMD EPYC 9V74 replicas and one Intel Xeon 6975P-C replica.

## Exactness results

- A–B, A–D and B–D are fully identical across all 16 seeds and both repeats, including every captured forward/backward tensor, per-parameter gradient, parameter before/after/delta hash, optimizer slot, and aggregate state.
- A–C, B–C and C–D differ for all 16 seeds. Their earliest recorded forward mismatch is `layers.0` output for all 16 seeds.
- Every runner is internally bitwise repeatable across its two runs for all 16 seeds.

Thus the three AMD-assigned replicas are mutually exact in this run; the Intel-assigned replica differs from all three beginning at the first Transformer layer's recorded output. This remains an association between these allocated runner environments, not proof of CPU-vendor causality: CPU family, host allocation, cloud platform, and runtime execution path are not independently randomized or isolated.

## Parameter-update and optimizer-slot comparison

Comparing the full replica JSON artifacts directly (rather than relying only on the comparator's first-mismatch label):

| Pair class | Parameter delta hashes | Optimizer slot hashes |
|---|---:|---:|
| AMD–AMD (each of 3 pairs) | 0 mismatches | 0 mismatches |
| AMD–Intel (each of 3 pairs) | 5,479 mismatches across 16 seeds; 395 unique parameter names | 13,888 slot mismatches across 16 seeds; 868 unique parameter/slot pairs |

For AMD–Intel, the first parameter delta hash differences include the layer-0 attention K/O/Q/V projections and feed-forward down/gate/up projections. The optimizer-state differences include Adam `exp_avg` and `exp_avg_sq` slots. These are downstream manifestations after the already-observed layer-0 forward divergence; they do not identify the original arithmetic operation responsible.

Numeric summaries show that hash inequality here is a bitwise distinction and should not be read as a demonstrated quality regression. For example, the largest observed absolute difference among recorded parameter-update summary metrics was approximately `1.28e-6` (an L2 summary for `layers.27.attention.v_proj.weight` in the first-update delta). Summary statistics are not elementwise error bounds and do not establish training-quality impact.

## Engineering decision

1. **Stop repeating this same cross-runner XOR comparison.** The current evidence is sufficient to establish within-runner exactness and the observed AMD-vs-Intel environment association for this frozen one-update workload.
2. Do not require bitwise-identical optimizer trajectories across different hardware/runtime environments as a general model correctness criterion.
3. Treat the execution environment as part of training provenance. A training run/checkpoint should identify its runtime and numerical execution profile, parent checkpoint, data/sampler identity, RNG state, optimizer state and training configuration.
4. Distinguish three guarantees in ADGI:
   - **same-profile replayability**: exact replay under a matching software/hardware/backend profile and matching inputs/state;
   - **cross-profile numerical compatibility**: bounded and measured differences in activations, gradients, updates and task metrics, not necessarily bitwise equality;
   - **checkpoint integrity/recovery**: exact verification that saved model, optimizer, RNG, data cursor and continual-learning state are restored without corruption.
5. Do not enable `MKL_CBWR=COMPATIBLE`, alter optimizer/training defaults, change rollback policy, or relax release gates based on this synthetic XOR experiment alone.

## Next implementation direction

Move from repeated forensic replicas to a training-provenance contract in the native checkpoint lifecycle. First inspect and specify a backward-compatible optional execution-profile record; validate that resume can distinguish a matching profile from a changed profile and require an explicit policy for cross-profile continuation. Preserve old checkpoint loading. This is an engineering integration task, not another XOR experiment. No production behavior is changed by this evidence note.
