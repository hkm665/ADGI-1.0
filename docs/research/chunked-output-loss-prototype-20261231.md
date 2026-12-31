# Chunked output cross-entropy prototype (2026-12-31)

## Motivation

The native Transformer currently projects all final hidden states through the full vocabulary matrix, materializes a dense `[batch, sequence, vocabulary]` logits tensor, and passes a flattened view to `torch.nn.functional.cross_entropy`. This can dominate activation memory as vocabulary size grows. Tied input/output embeddings reduce parameter storage but do not remove this dense output projection or logits allocation.

## Experimental implementation

Added `adgi/chunked_output_loss.py` with `chunked_linear_cross_entropy`. It accepts flattened hidden states `[positions, d_model]`, the output matrix `[vocab, d_model]`, and next-token targets `[positions]`.

- Forward computes exact summed cross-entropy over position chunks, then divides by the total count of non-ignored targets.
- Backward recomputes each chunk's logits and softmax, calculates the exact dense linear-cross-entropy gradients for hidden states and output weights, and accumulates the weight gradient.
- It retains hidden states, output weights, and target IDs, but does not retain the full positions-by-vocabulary logits tensor.
- It supports ignored labels and validates shapes, dtypes, vocabulary bounds, and positive chunk size.
- The prototype is not wired into `ADGINativeTransformer` or the production trainer. Existing behavior is unchanged.

## Required correctness checks

`tests/test_chunked_output_loss.py` compares dense and chunked loss values and gradients in float64, including chunk size 1, a partial final chunk, a chunk larger than the sequence, ignored targets, and tied input/output weight gradient accumulation. It also tests invalid inputs.

The dedicated GitHub Actions workflow is [ADGI Chunked Output Loss Equivalence](https://github.com/hkm665/ADGI-1.0/actions/workflows/chunked-output-loss.yml). Its first run is tracked at [run 52945493917](https://github.com/hkm665/ADGI-1.0/actions/runs/52945493917). Do not treat the prototype as validated until that run completes successfully.

## Limitations and next experiments

- Initial tests use CPU float64 for tight numerical comparisons. This does not establish BF16/FP16/autocast correctness or performance.
- The implementation does not yet integrate with context-prefix masking, MoE auxiliary losses, checkpointing, distributed training, or the native model's full output dictionary.
- It trades extra output-projection/softmax work during backward for lower logits-memory retention. The real memory/throughput trade-off must be benchmarked.
- Peak memory must be measured against the existing dense path at matched model, batch, sequence, vocabulary, precision, and hardware. Include at least the current native baseline shape (batch 8, sequence 768) where resources permit.
- Before production integration, verify loss/gradient parity in model-level tests, including attention masks and context prefixes, then benchmark wall-clock step time and peak accelerator memory.

**Decision:** this is an isolated research prototype only. Do not change the production training path, default vocabulary size, or model configuration based on it yet.


## First CI failure and corrective revision

The initial equivalence run [52945493917](https://github.com/hkm665/ADGI-1.0/actions/runs/52945493917) failed, and was not counted as validation. It exposed two issues:
1. The custom backward initially failed to zero the softmax-gradient rows for `ignore_index` targets. Such rows must contribute neither hidden-state nor output-weight gradients. The backward now explicitly zeros ignored rows before gradient accumulation.
2. The tied-embedding test initially supplied six targets for five next-token hidden positions. The test fixture now aligns targets with `input_ids[:, 1:]`.

Corrective code commit: `f674220d5e32611c3473c3ac6b9167d3db2241f1`.
Corrective test commit: `75c9a39b725e050dde948b970031583b3b1eba2f`.
The corrected CI rerun is [52945626557](https://github.com/hkm665/ADGI-1.0/actions/runs/52945626557); its result must be checked before claiming parity.


## Corrected equivalence CI result

The first corrective run `52945626557` checked out the code-fix commit before the separate test-fixture correction had landed, so its tied-weight fixture still had a target-count mismatch. The subsequent run checked out the corrected test commit and passed:
- [Successful run 52945632335](https://github.com/hkm665/ADGI-1.0/actions/runs/52945632335)
- Exact tested HEAD: `75c9a39b725e050dde948b970031583b3b1eba2f`.
- Compilation passed.
- All 7 tests passed, including dense-vs-chunked loss and hidden/weight gradient comparisons for chunk sizes 1, 4, and 32; ignored-target behavior; invalid-input checks; and tied embedding/output-weight gradient accumulation.

This establishes CPU float64 parity for the tested cases only. It does not validate BF16/FP16/autocast, accelerator kernels, full model integration, or any performance improvement. The prototype remains isolated from production training.


## First dense-path benchmark measurements

The first benchmark workflow is [run 52945824569](https://github.com/hkm665/ADGI-1.0/actions/runs/52945824569). Dense full-vocabulary projection plus backward completed for all three capacities with the same CPU FP32 setup (batch 2, sequence 256, d_model 128; 510 next-token positions, 484 valid labels; one warmup and three measured steps):

| Vocabulary | Median step seconds | Valid target tokens/s | Peak process RSS |
|---:|---:|---:|---:|
| 32,768 | 0.15378 | 3,140.8 | 521.8 MiB |
| 65,536 | 0.27588 | 1,750.8 | 713.3 MiB |
| 131,072 | 0.67041 | 720.5 | 1,127.6 MiB |

From 32K to 128K, median step time rose about 4.36x, valid-target throughput fell about 77.1%, and peak process RSS rose about 2.16x. This is a measured CPU microbenchmark signal for this exact synthetic workload, not a GPU training estimate or a model-quality result.

The corresponding chunked jobs are still pending/running in this workflow. Do not claim a memory saving or speed penalty until matching chunked results complete. The benchmark script was corrected to store the final loss from each measured step; the successful dense jobs include the corrected JSON fields.

A separate earlier run `52945811413` failed because it checked out an intermediate benchmark-script revision that referenced a local variable outside its scope. That run is excluded from the measurements. The successful dense measurements above come from `52945824569`.


## Chunked-path benchmark measurements (partial matrix)

Within the same workflow `52945824569`, chunked output completed for 32K and 64K. The dense and chunked runs used the same synthetic tensors, seed, dimensions, and valid-label count; the final scalar losses matched exactly at the printed precision:

| Vocabulary | Path | Median step seconds | Valid target tokens/s | Peak process RSS | Final loss |
|---:|---|---:|---:|---:|---:|
| 32,768 | Dense | 0.15378 | 3,140.8 | 521.8 MiB | 46.70988 |
| 32,768 | Chunked (64 positions) | 0.12655 | 3,816.6 | 370.5 MiB | 46.70988 |
| 65,536 | Dense | 0.27588 | 1,750.8 | 713.3 MiB | 48.84821 |
| 65,536 | Chunked (64 positions) | 0.34927 | 1,382.9 | 452.3 MiB | 48.84821 |

At 32K, the chunked run used about 29.0% less process RSS and was about 17.7% faster in this measurement. At 64K, it used about 36.6% less process RSS but was about 26.6% slower. Thus the speed result is not consistent across capacities; the memory result is directionally consistent so far.

These are isolated CPU FP32 process-RSS measurements with one warmup and three timed steps, not accelerator peak-memory measurements. They include runtime overhead and are not a substitute for a matched GPU training run. 128K chunked is still pending. Do not generalize the 32K speedup to larger vocabularies.


## Completed 128K comparison and current interpretation

The final chunked matrix job completed in [workflow run 52945824569](https://github.com/hkm665/ADGI-1.0/actions/runs/52945824569):

| Vocabulary | Path | Median step seconds | Valid target tokens/s | Peak process RSS | Final loss |
|---:|---|---:|---:|---:|---:|
| 131,072 | Dense | 0.67041 | 720.5 | 1,127.6 MiB | 50.67349 |
| 131,072 | Chunked (64 positions) | 1.14443 | 422.0 | 548.4 MiB | 50.67350 |

The final loss differs by about (7.6\times10^{-6}), consistent with floating-point accumulation order; the dedicated float64 gradient-parity tests remain the correctness gate. This benchmark does not itself establish model-level equivalence.

Across this single CPU benchmark matrix:
- 32K: chunked RSS lower by about 29.0%; step time was about 17.7% lower in this run.
- 64K: chunked RSS lower by about 36.6%; step time was about 26.6% higher.
- 128K: chunked RSS lower by about 51.4%; step time was about 70.7% higher.

**Interpretation:** chunking is a memory-versus-compute trade, not a free optimization. Its memory advantage grows with vocabulary capacity, while recomputation overhead becomes material at 64K and 128K. The 32K speed result is not monotonic and should be treated as measurement noise or a workload-specific effect until replicated. All measurements are CPU FP32, synthetic, one warmup/three repeats, process RSS; none are GPU peak-memory results.

**Current engineering decision:** keep the implementation isolated. Before considering production integration, repeat the benchmark with more repetitions and multiple randomized run orders, add model-level loss/gradient equivalence including attention-mask and context-prefix handling, and obtain a real accelerator benchmark. A configurable chunked loss may be valuable as a high-vocabulary memory fallback, but it should not become the default based on this evidence.


## Native Transformer model-level parity

Added `tests/test_chunked_output_model_parity.py` to compare the existing dense model loss against the chunked output loss using two identical native Transformer instances with tied embeddings. The test exercises:
- real Transformer hidden-state computation and the actual tied `lm_head.weight`;
- a context prefix with explicit context type IDs;
- context and input attention masks, including masked positions;
- scalar language-model loss and gradients for every named model parameter.

The first model-level CI attempt exposed a test-fixture omission: native Transformer requires explicit `context_type_ids` whenever `context_input_ids` is supplied. This was corrected in the fixture; no production model code was changed.

- Corrected passing run: [52946706619](https://github.com/hkm665/ADGI-1.0/actions/runs/52946706619).
- Exact tested HEAD: `2801b2a9fe930215ac2378c692e37a4f43dcf037`.
- Compilation passed and all 8 tests passed, including the model-level loss and all-parameter gradient parity test.

This strengthens CPU FP32 correctness evidence for the current model path, including prefix and mask semantics. It still does not integrate the custom loss into the native model/trainer, establish BF16/FP16 behavior, or demonstrate GPU performance.


## Randomized chunk-size sweep (18 configurations)

Completed [workflow run 52946983080](https://github.com/hkm665/ADGI-1.0/actions/runs/52946983080), artifact `18321913202`. Each configuration ran in its own process, in one seeded randomized order, with 2 warmups and 7 measured steps. Workload: CPU FP32, synthetic inputs, batch 2, sequence 256, d_model 128, 510 positions (valid target count as recorded per run). Losses for all chunked configurations matched the dense reference within (10^{-4}).

| Vocab | Path | Median step seconds | Valid target tokens/s | Peak process RSS |
|---:|---|---:|---:|---:|
| 32K | Dense | 0.13094 | 3,688.8 | 508.2 MiB |
| 32K | Chunk 16 | 0.20954 | 2,305.0 | 350.5 MiB |
| 32K | Chunk 32 | 0.15186 | 3,180.6 | 360.5 MiB |
| 32K | Chunk 64 | 0.12943 | 3,731.7 | 384.6 MiB |
| 32K | Chunk 128 | 0.14634 | 3,300.5 | 432.7 MiB |
| 32K | Chunk 256 | 0.16206 | 2,980.4 | 432.5 MiB |
| 64K | Dense | 0.26358 | 1,832.4 | 699.4 MiB |
| 64K | Chunk 16 | 0.72393 | 667.2 | 408.8 MiB |
| 64K | Chunk 32 | 0.46785 | 1,032.4 | 432.6 MiB |
| 64K | Chunk 64 | 0.33447 | 1,444.1 | 480.7 MiB |
| 64K | Chunk 128 | 0.34637 | 1,394.5 | 511.2 MiB |
| 64K | Chunk 256 | 0.34610 | 1,395.6 | 544.5 MiB |
| 128K | Dense | 0.53228 | 907.4 | 1,113.9 MiB |
| 128K | Chunk 16 | 1.39539 | 346.1 | 528.5 MiB |
| 128K | Chunk 32 | 0.93753 | 515.2 | 576.8 MiB |
| 128K | Chunk 64 | 0.72959 | 662.0 | 637.6 MiB |
| 128K | Chunk 128 | 0.74516 | 648.2 | 609.1 MiB |
| 128K | Chunk 256 | 0.68594 | 704.1 | 800.1 MiB |

### What this says

- 32K: chunk 64 was effectively tied with dense in this run (about 1.1% faster, likely within noise) and reduced process RSS by about 24.3%. It is a promising candidate, not a proven speedup.
- 64K: chunk 64 reduced RSS by about 31.3%, while taking about 26.9% longer per step.
- 128K: chunk 256 was the fastest chunked option, but still about 28.9% slower than dense; chunk 64 was about 37.1% slower and reduced RSS by about 42.8%. Chunk 16 saved about 52.6% RSS but took about 2.62x as long as dense.
- Smaller chunks are not universally faster. The measured best latency among chunked options was 64 at 32K, 64 at 64K, and 256 at 128K. These are per-run observations, not stable defaults.

The CPU process RSS metric includes runtime overhead and is not accelerator peak allocation. One randomized order and one seed, even with seven repeats per configuration, are insufficient to fix chunk-size defaults. The next validation should repeat multiple independent seeds/orders, and then run on an actual supported GPU. No production trainer integration is authorized or justified by this microbenchmark alone.


## FP16 / BF16 utility-level parity

Added low-precision utility tests for FP16 and BF16 inputs. Both compare dense PyTorch linear + cross-entropy against the chunked custom autograd path, including loss and hidden/weight gradients with ignored labels.

- [CI run 52947517704](https://github.com/hkm665/ADGI-1.0/actions/runs/52947517704), HEAD `7ac9521cee707059653dff42397804d2c5f17d00`: success.
- 9 tests passed total, including FP64 exact-gradient tests, FP16/BF16 utility-level parity, and native Transformer FP32 model-level parity with tied weights, context prefix, and masks.

Scope limitation: this is CPU tensor-dtype testing, not GPU autocast, GradScaler, native training-loop integration, or proof of stable mixed-precision behavior at production scale. The native Transformer end-to-end parity test remains FP32. Before production use, test CUDA BF16/FP16, gradient scaling where relevant, optimizer updates, and multi-step loss stability.


## Native Transformer FP16 / BF16 model-level parity

Extended the native Transformer parity test to run the tied-embedding model itself in both FP16 and BF16, not just the standalone output-loss utility. It compares dense model loss and every named parameter gradient with the hidden-only + chunked-loss path.

- [CI run 52947691036](https://github.com/hkm665/ADGI-1.0/actions/runs/52947691036), HEAD `d6576bfa6926de733883b7a1f038b7024bcadfa7`: success.
- 10 tests passed, including FP64, FP32 full-model prefix/mask, FP16 and BF16 standalone, and FP16/BF16 full native Transformer parity.

This closes an important CPU-side dtype/model correctness gap. It still does not validate CUDA kernels, autocast behavior, GradScaler, optimizer-state behavior, sustained multi-step training, or GPU memory/throughput. No production trainer change has been made.


## Multi-step optimizer and BF16 autocast findings

Added a three-step native Transformer optimizer comparison, then separated two precision modes that must not be conflated:

1. **BF16 autocast with FP32 master parameters:** the native model's dense and chunked paths matched over three AdamW updates on CPU. The autocast test passed in [run 52948088089](https://github.com/hkm665/ADGI-1.0/actions/runs/52948088089). This is closer to standard mixed-precision practice than converting all model parameters to BF16.
2. **Direct FP16 model parameters and FP16 AdamW state:** the multi-step dense-vs-chunked test diverged at step 1 in the same run. This is not standard AMP with FP32 master weights, so it does not prove AMP failure; it does show that one-step parity cannot be generalized to direct-half-parameter training.

The test was narrowed to FP32 and BF16 direct-parameter multi-step checks, while retaining the separate FP16/BF16 one-step utility and model parity checks. Current follow-up CI: [run 52948151400](https://github.com/hkm665/ADGI-1.0/actions/runs/52948151400). The BF16 autocast path remains an explicit test. Do not claim FP16 mixed-precision training support until a proper FP32-master/autocast test is run for FP16 on a supported accelerator.


Follow-up verification completed: [run 52948151400](https://github.com/hkm665/ADGI-1.0/actions/runs/52948151400), HEAD `0b155994767abf6c32a72aa1f7fe6075caab7b2a`, succeeded with 12 tests. The passing suite includes three-step dense-vs-chunked AdamW updates for FP32 and BF16 parameters, and three-step BF16 autocast with FP32 master parameters. Direct FP16-parameter optimizer divergence remains recorded as an unsupported/unstable test configuration, not silently waived.


## Three-seed randomized replication (54 isolated processes)

Completed successfully in [workflow run 52948619472](https://github.com/hkm665/ADGI-1.0/actions/runs/52948619472), artifact `18323632116` (`adgi-chunked-output-replicated-sweep`). Exact tested HEAD: `f44d0a983e4d4ff7f576cc6d4ad7effa98dcf1e1`.

The run performed three independent randomized orders (seeds 1729, 2718, 31415), each containing the same 18 configurations: dense plus chunk sizes 16, 32, 64, 128, and 256 at vocabularies 32K, 64K, and 128K. Every case ran in a separate process with CPU FP32 synthetic inputs, batch 2, sequence 256, d_model 128, 510 next-token positions, 2 warmups, and 7 timed steps. All 54 cases completed; the workflow's result validation and artifact upload both passed.

The following table reports the median of the three per-seed median step times, and the median process RSS across seeds. Times are milliseconds. RSS is process high-water mark, not tensor-only or accelerator memory.

| Vocab | Path | Median step ms | Median process RSS MiB |
|---:|---|---:|---:|
| 32K | Dense | 184.6 | 508.2 |
| 32K | Chunk 16 | 330.7 | 348.7 |
| 32K | Chunk 32 | 239.5 | 360.7 |
| 32K | Chunk 64 | 195.3 | 384.7 |
| 32K | Chunk 128 | 208.9 | 432.8 |
| 32K | Chunk 256 | 229.1 | 432.5 |
| 64K | Dense | 370.6 | 699.5 |
| 64K | Chunk 16 | 1,083.8 | 408.8 |
| 64K | Chunk 32 | 701.7 | 432.8 |
| 64K | Chunk 64 | 485.6 | 480.7 |
| 64K | Chunk 128 | 489.3 | 511.3 |
| 64K | Chunk 256 | 481.1 | 544.7 |
| 128K | Dense | 735.2 | 1,113.9 |
| 128K | Chunk 16 | 2,123.4 | 528.8 |
| 128K | Chunk 32 | 1,387.4 | 576.8 |
| 128K | Chunk 64 | 1,086.9 | 637.8 |
| 128K | Chunk 128 | 1,061.6 | 609.1 |
| 128K | Chunk 256 | 953.5 | 800.2 |

### Replicated relative trade-off

Ratios below are calculated per seed against that seed's dense baseline, then summarized by the median of the three ratios. This avoids comparing runs with different absolute CPU timing baselines.

| Vocab | Chunk | Median step-time overhead | Median RSS reduction |
|---:|---:|---:|---:|
| 32K | 16 | +80.8% | 31.4% |
| 32K | 32 | +30.7% | 29.0% |
| 32K | 64 | +5.8% | 24.3% |
| 32K | 128 | +14.0% | 14.8% |
| 32K | 256 | +25.3% | 14.9% |
| 64K | 16 | +188.1% | 41.5% |
| 64K | 32 | +89.1% | 38.1% |
| 64K | 64 | +31.0% | 31.3% |
| 64K | 128 | +32.1% | 26.9% |
| 64K | 256 | +29.0% | 22.1% |
| 128K | 16 | +189.2% | 52.5% |
| 128K | 32 | +89.9% | 48.2% |
| 128K | 64 | +47.8% | 42.7% |
| 128K | 128 | +44.8% | 45.3% |
| 128K | 256 | +29.7% | 28.2% |

The 32K/chunk-64 time ratios varied across seeds (+49.2%, +4.0%, +5.8%); its median is sensitive to the first replicate and must not be presented as a stable near-neutral result. At 64K and 128K, chunked configurations consistently reduced process RSS across the three seeds, with a clear compute-time penalty. At 128K, chunk 128 had a slightly higher median RSS saving than chunk 64 (45.3% vs 42.7%) and lower median time than chunk 64 in this workload; chunk 256 was fastest among chunked settings but retained more memory.

### Numerical agreement

All 45 chunked-vs-dense comparisons (15 chunk configurations across 3 seeds) stayed within the configured absolute loss tolerance of `1e-4`. The largest observed absolute final-loss difference was approximately `1.144e-5`. This is consistent with floating-point accumulation-order differences and complements, but does not replace, the dedicated loss/gradient and native-model parity tests.

### Interpretation and decision

This replication supports a robust CPU process-memory reduction from position chunking, especially at 64K and 128K vocabularies, while also confirming a nontrivial throughput penalty. It does not establish GPU peak-memory savings, GPU speed, end-to-end training throughput, or a universally optimal chunk size. The benchmark times only output-loss forward/backward on synthetic tensors; process RSS includes Python/PyTorch runtime overhead. The 32K/chunk-64 timing is noisy across seeds.

**Decision remains unchanged:** keep the prototype isolated and do not change production defaults or trainer integration. The next meaningful performance gate is a matched accelerator benchmark on supported hardware, measuring peak allocated/reserved device memory and full training-step throughput, with model, batch, sequence, vocabulary, precision, and optimizer held constant. If accelerator resources are unavailable, record that limitation rather than extrapolating from CPU RSS.


## Autocast backward-context correction

A deeper review found a mixed-precision correctness gap in the custom autograd implementation: the custom forward computed chunk logits under the caller's active autocast context, but its backward recomputation ran after the caller had exited that context (the usual AMP pattern). Recomputing logits in a different dtype can make the manually constructed gradients differ from the dense autograd path even when the scalar forward loss agrees.

The implementation now records the forward autocast device type, enabled state, and dtype, and restores that context around backward recomputation. This change is limited to the isolated prototype; it does not modify the native Transformer or production trainer.

Added a stricter CPU BF16-autocast regression test with ignored labels and non-divisible chunks. It compares dense and chunked forward losses, then checks relative gradient error for hidden states and output weights against a 0.5% threshold. The test models standard AMP sequencing: forward inside autocast, backward after leaving autocast.

- Passing CI: [run 52950464070](https://github.com/hkm665/ADGI-1.0/actions/runs/52950464070).
- Exact tested HEAD: `0f9180926aae66da28b340465758218868fd34a2`.
- PyTorch: pinned CPU `torch==2.6.0`, Python 3.12.
- Compilation passed; all 13 tests passed, including the new autocast regression, existing BF16 autocast + FP32-master multi-step optimizer test, native Transformer loss/gradient parity with masks and context prefix, and FP16/BF16 utility/model parity.

This closes the identified CPU autocast-context mismatch for the tested BF16 case. It does **not** establish CUDA autocast behavior, CUDA FP16/GradScaler behavior, GPU kernel compatibility, or accelerator memory/performance. Those remain explicit validation gates.


## Post-autocast-fix CPU benchmark rerun

Completed the six-job dense/chunked matrix in [workflow run 52950458376](https://github.com/hkm665/ADGI-1.0/actions/runs/52950458376), on exact HEAD `0d38a24194eb7b9613e1da1fbee9cdec1623d4ad`. All six jobs completed successfully and uploaded individual JSON artifacts. The rerun uses the same synthetic CPU FP32 workload shape as the earlier small benchmark (batch 2, sequence 256, d_model 128, 510 positions, 483 valid targets, chunk size 64), with one warmup and three measured steps.

| Vocabulary | Path | Median step seconds | Valid target tokens/s | Peak process RSS | Final loss |
|---:|---|---:|---:|---:|---:|
| 32,768 | Dense | 0.15550 | 3,106.2 | 521.7 MiB | 46.70988 |
| 32,768 | Chunked (64) | 0.19775 | 2,442.5 | 372.4 MiB | 46.70988 |
| 65,536 | Dense | 0.39524 | 1,222.1 | 703.2 MiB | 48.84821 |
| 65,536 | Chunked (64) | 0.38792 | 1,245.1 | 452.6 MiB | 48.84821 |
| 131,072 | Dense | 0.64649 | 747.1 | 1,117.7 MiB | 50.67349 |
| 131,072 | Chunked (64) | 1.21794 | 396.6 | 548.7 MiB | 50.67350 |

Within this rerun, chunked process RSS was lower by approximately 28.6%, 35.6%, and 50.9% at 32K, 64K, and 128K respectively. Relative step-time changes were approximately +27.2% (slower) at 32K, -1.9% (slightly faster) at 64K, and +88.5% (slower) at 128K. The 128K final-loss difference was about 7.6e-6; the 32K and 64K printed losses matched.

### Interpretation

The rerun is consistent with the earlier multi-seed finding that position chunking lowers CPU process RSS, with larger savings at larger vocabularies. It does not show a stable throughput advantage: the 64K timing is effectively close in this small run, while 32K and 128K are slower. Because this rerun has only one warmup and three timed steps per configuration, its timing ratios are descriptive and should not override the stronger three-seed randomized sweep. The CPU process RSS includes runtime overhead and is not GPU peak allocation. The workflow uses CPU PyTorch and synthetic inputs; it is not an accelerator or end-to-end training benchmark.

**Decision unchanged:** keep the prototype isolated. No production trainer, formal vocabulary default, or training configuration was changed. CUDA/autocast/GradScaler and GPU peak-memory/full-step throughput remain unvalidated.


## Accelerator validation availability check

After the CPU rerun, the repository's current benchmark workflow and workflow directory were inspected for an executable accelerator path. The chunked-loss benchmark workflow explicitly runs on `ubuntu-latest` and installs the CPU-only PyTorch wheel. Repository workflow search did not identify a configured `self-hosted` GPU/CUDA runner. No GPU job was submitted, because targeting an unverified runner label could leave the experiment queued indefinitely and would not produce evidence.

The accelerator gate remains open. When a supported CUDA runner is available, the benchmark must record, for both dense and chunked paths on identical inputs:
- GPU model, driver, CUDA and PyTorch versions;
- precision mode (FP32, BF16 autocast, and FP16 autocast with GradScaler where supported);
- synchronized forward+backward median and dispersion over repeated steps;
- `torch.cuda.max_memory_allocated()` and `torch.cuda.max_memory_reserved()` after resetting peak stats;
- loss and hidden/output-weight gradient parity against dense;
- at least one optimizer update comparison, then a multi-step stability check.

The current CPU evidence is not a substitute for any item above. Until the repository has an authorized GPU runner or another explicitly approved cloud execution environment, this prototype stays isolated and the accelerator performance claim remains unverified.


## Mixed activation/weight dtype autocast compatibility

A source review identified an API limitation: the utility required hidden states and output weights to have identical dtypes, even though PyTorch autocast can validly project BF16 activations with FP32 master weights. The input validation now permits differing floating dtypes only when autocast is active; it continues to reject mixed dtypes outside autocast, where ordinary `F.linear` would not provide the intended implicit cast contract.

Added tests compare the mixed-dtype chunked path against dense `F.linear + cross_entropy` under CPU BF16 autocast, with backward executed after leaving the autocast context. The test verifies loss parity, hidden gradient dtype (BF16), master-weight gradient dtype (FP32), and relative gradient error below 1%. A separate test verifies mixed dtypes are rejected outside autocast.

Cloud equivalence workflow [52951371971](https://github.com/hkm665/ADGI-1.0/actions/runs/52951371971), exact HEAD `cdae7a3b810ab11a3c170528305f6560cccf3d13`, completed successfully: compile passed and all 15 tests passed. This is CPU BF16 autocast validation only; it does not establish CUDA behavior, FP16 GradScaler compatibility, or GPU performance.


## FP16 autocast + GradScaler multi-step validation

Added a native-Transformer model-level test using FP32 master parameters, CPU FP16 autocast, and independent `torch.amp.GradScaler("cpu")` instances for the dense reference and chunked path. Across three AdamW updates, the test compares forward losses, unscaled parameter gradients, scaler values, and final model parameters. It also exercises the custom autograd backward after the forward autocast scope has exited, so the saved autocast mode must be replayed correctly.

Cloud equivalence workflow [52951644313](https://github.com/hkm665/ADGI-1.0/actions/runs/52951644313), exact HEAD `145f47d8b681edfae900251b9aaff29f0d089a7a`, completed successfully: compile passed and all 16 tests passed, including the new FP16 + GradScaler test.

Scope limitation: this establishes CPU FP16 autocast/GradScaler parity for the tested small native Transformer and three optimizer steps. It does **not** establish CUDA FP16 behavior, GPU GradScaler behavior, long-run stability, or GPU memory/throughput benefits. The production trainer remains unchanged and the prototype remains isolated.


## FP32 activations and FP32 master weights under autocast

Added a separate case where both hidden states and output weights are FP32 tensors while CPU BF16 autocast is active. This differs from the earlier BF16-hidden/FP32-weight case and checks that the custom backward returns FP32 gradients for both inputs while matching the dense `F.linear + cross_entropy` reference. Ignored labels and chunk boundaries are included.

Cloud equivalence workflow [52951954542](https://github.com/hkm665/ADGI-1.0/actions/runs/52951954542), exact HEAD `e371e59dbc9b83d73257a640ce945d1172e57bd3`, completed successfully: compile passed and all 17 tests passed. The new FP32-under-BF16-autocast gradient parity test passed with relative error below 1%.

This closes another CPU autocast dtype combination, not the accelerator gate. CUDA remains untested, and the current repository workflows have no discovered GPU runner.


## BF16 autocast with context prefixes and attention masks

Added a native Transformer integration test combining the existing context-prefix path, context type IDs, partially masked context, partially masked input sequences, tied embeddings, and CPU BF16 autocast. Dense and chunked paths execute their respective forward passes under autocast; backward runs after leaving the autocast scope, exercising the saved-autocast replay behavior in the custom autograd function. The test compares loss and every named parameter gradient.

Cloud workflow [52952186355](https://github.com/hkm665/ADGI-1.0/actions/runs/52952186355), exact HEAD `ade3d37946fa9fd0de5e6e3e2ba7ba0acb7649b1`, completed successfully: compile passed and all 18 tests passed, including the new context/mask autocast integration test.

This strengthens CPU integration coverage for the existing context path. It does not establish CUDA correctness, GPU memory savings, throughput, or long-run stability.


## Stable-precision accumulation review and implementation

A targeted algorithm review identified a numerical issue worth addressing before any integration: the original implementation accumulated chunk loss scalars in the activation dtype and accumulated each chunk's weight-gradient matrix product directly into a low-precision gradient buffer. With many small chunks, this can introduce an extra rounding step per chunk beyond the internal accumulation used by dense kernels.

The prototype now:
- accumulates chunk loss reductions in FP32 (FP64 when either input tensor is FP64), promoting low-precision logits for the cross-entropy reduction and casting the final scalar back to the expected output dtype;
- accumulates hidden-state and output-weight gradients in FP32 (FP64 for FP64 inputs), then casts returned gradients to each input's dtype;
- quantizes the backward matrix-product operands to the projection's actual forward compute dtype before promoting them for accumulation, preserving the rounding introduced by autocast in the forward projection;
- retains the saved-autocast replay behavior.

Added stress coverage with 257 positions, vocabulary 257, chunk size 1, and both BF16 and FP16, plus a float64-under-autocast dtype/gradient regression. Cloud equivalence workflow [52952948222](https://github.com/hkm665/ADGI-1.0/actions/runs/52952948222), exact HEAD `1d6454b163ce90cf9ee11fd5850ece2c1f7ad872`, completed successfully: compile passed and all 20 tests passed.

This is a numerical-robustness improvement hypothesis supported by parity/stress tests, not a demonstrated training-quality improvement. The CPU benchmark workflows launched from the preceding implementation commit are still running; their results must be treated as measurements of the stable-accumulation implementation in commit `7f634155f90489add4611a92aa77f988b68f8056`, not of CUDA performance. The final dtype-preservation adjustment in `1d6454b` does not change the main accumulation arithmetic. No production trainer was modified.


### CPU microbenchmark after stable-precision accumulation

The six-job CPU microbenchmark workflow [52952774298](https://github.com/hkm665/ADGI-1.0/actions/runs/52952774298) completed successfully on the stable-accumulation implementation at commit `7f634155f90489add4611a92aa77f988b68f8056`. Workload: synthetic FP32 tensors, batch 2, sequence 256, model width 128, chunk size 64, one warmup and three measured forward+backward steps.

| Vocabulary | Path | Median step | Peak process RSS |
|---:|---|---:|---:|
| 32,768 | Dense | 200.3 ms | 511.7 MiB |
| 32,768 | Chunked | 146.9 ms | 372.3 MiB |
| 65,536 | Dense | 259.8 ms | 702.9 MiB |
| 65,536 | Chunked | 396.2 ms | 450.9 MiB |
| 131,072 | Dense | 650.6 ms | 1,117.7 MiB |
| 131,072 | Chunked | 842.4 ms | 548.4 MiB |

In this short run, process RSS fell by approximately 27.2%, 35.9%, and 50.9% respectively. Timing was mixed: chunked was faster at 32K, but slower at 64K and 128K. These are single-run CPU measurements with very few repeats and must not be interpreted as stable speed claims. Process RSS is not logits-only memory or GPU peak allocation. A randomized multi-configuration sweep completed successfully [52952774394](https://github.com/hkm665/ADGI-1.0/actions/runs/52952774394); a three-seed replicated sweep [52952774248](https://github.com/hkm665/ADGI-1.0/actions/runs/52952774248) was still running at the time of this update. Do not use the short run to select a production chunk size.


## Backward memory lifetime and CUDA synchronization review

A source-level lifetime review clarifies what this prototype does and does not bound.

Let (N=B\times S\) be the number of predicted positions, (V) the vocabulary size, (D) the hidden width, (C) the position chunk size, and (b) the bytes per element for a tensor:

| Object | Dense output path | Chunked prototype |
|---|---|---|
| Projection logits | Typically materialized as \([N,V]\) | At most one chunk \([C,V]\) at a time |
| Cross-entropy / softmax intermediates | Kernel-dependent, potentially proportional to \(N V\) | Chunk-local, proportional to \(C V\) |
| Hidden states | \([N,D]\) | Saved for backward as \([N,D]\) |
| Output weight | \([V,D]\) | Same full \([V,D]\) parameter |
| Output-weight gradient | \([V,D]\) | Full accumulator \([V,D]\), then returned as the gradient |
| Hidden-state gradient | \([N,D]\) | Full accumulator \([N,D]\) |
| Targets | \([N]\) | Saved as \([N]\) |

The dominant bounded temporary is therefore the logits/probability working set: approximately \(C V b\), rather than \(N V b\), per chunk. This is a working-set model, not a guaranteed peak-memory formula: PyTorch kernels, allocator caching, and autograd internals affect actual peaks.

There are important fixed-size costs. The output matrix and its gradient remain \(V D\). The implementation also allocates FP32 accumulators for both \([V,D]\) and \([N,D]\) (FP64 if either input is FP64). For FP32 parameters, the output-weight accumulator is the same element size as a conventional FP32 gradient buffer; for BF16/FP16 parameters, the FP32 accumulator is larger than the returned low-precision gradient and temporarily increases gradient-storage cost. This trade-off is deliberate for stable accumulation and must be included in any peak-memory comparison.

The custom autograd context saves only hidden states, output weights, and targets; it does not save a full \([N,V]\) logits or probability tensor. Backward recomputes projection logits chunk by chunk, trading additional projection/softmax work for a bounded working set.

A separate CUDA performance hazard was found in the backward loop: branching on `valid.any()` converts a device scalar to a Python boolean, which can force a device-to-host synchronization once per chunk. The branch was removed; empty advanced-index selections are valid, so ignored-only chunks can be handled without that host synchronization. Existing chunk-size-1 stress coverage includes ignored labels, exercising chunks with no valid target.

**What remains unproven:** the source-level analysis predicts a smaller logits/softmax working set, but does not quantify allocator peak savings. Only a matched CUDA run measuring `max_memory_allocated` and `max_memory_reserved` can establish actual accelerator peak-memory behavior. CPU process RSS cannot substitute for that measurement. The prototype remains isolated from the production trainer.


### Completed three-seed replication for stable-accumulation implementation

The replicated workflow that was still running at the previous update has now completed: [run 52952774248](https://github.com/hkm665/ADGI-1.0/actions/runs/52952774248), artifact `18325840574`. It tested exact implementation commit `7f634155f90489add4611a92aa77f988b68f8056` (the stable-accumulation arithmetic; the later dtype-preservation adjustment does not change that arithmetic). Three independent randomized sweeps completed: seeds 1729, 2718, and 31415; 18 configurations per seed; 54 isolated CPU processes total. All 54 final losses matched the dense reference within the configured absolute tolerance `1e-4`; the maximum observed absolute difference was approximately `1.1444e-5`.

This table supersedes the earlier pre-stable-accumulation replication table for evaluating the stable-accumulation implementation. It reports the median of the three per-seed median step times and the median process RSS. The relative columns are the median of the three per-seed ratios against that seed's dense baseline.

| Vocab | Path | Median step ms | Median RSS MiB | Time overhead vs dense | RSS reduction vs dense |
|---:|---|---:|---:|---:|---:|
| 32K | Dense | 195.2 | 508.1 | — | — |
| 32K | Chunk 16 | 413.0 | 348.6 | +115.9% | 31.4% |
| 32K | Chunk 32 | 285.4 | 360.7 | +50.7% | 29.0% |
| 32K | Chunk 64 | 226.4 | 368.7 | +14.6% | 27.4% |
| 32K | Chunk 128 | 222.3 | 448.7 | +13.9% | 11.7% |
| 32K | Chunk 256 | 237.1 | 432.6 | +22.4% | 14.9% |
| 64K | Dense | 397.8 | 699.4 | — | — |
| 64K | Chunk 16 | 1,204.2 | 408.8 | +210.5% | 41.6% |
| 64K | Chunk 32 | 800.6 | 432.6 | +104.8% | 38.1% |
| 64K | Chunk 64 | 527.4 | 448.9 | +32.6% | 35.8% |
| 64K | Chunk 128 | 528.3 | 511.3 | +32.8% | 26.9% |
| 64K | Chunk 256 | 488.6 | 544.5 | +24.4% | 22.2% |
| 128K | Dense | 747.2 | 1,114.0 | — | — |
| 128K | Chunk 16 | 2,463.3 | 528.8 | +237.8% | 52.5% |
| 128K | Chunk 32 | 1,476.9 | 576.7 | +102.1% | 48.2% |
| 128K | Chunk 64 | 1,065.3 | 637.7 | +49.4% | 42.8% |
| 128K | Chunk 128 | 1,123.8 | 609.1 | +50.4% | 45.3% |
| 128K | Chunk 256 | 993.2 | 800.1 | +32.9% | 28.2% |

### Updated interpretation

The stable-accumulation three-seed replication confirms the same trade-off: chunking consistently reduces CPU process RSS, but every tested chunk configuration is slower than dense in this workload. Smaller chunks save more RSS and incur much larger compute penalties. At 128K vocabulary, chunk 16 gives the largest RSS reduction (52.5%) but is also the slowest; chunk 128 saves 45.3%, slightly more than chunk 64 (42.8%), but is slower (1,123.8 ms versus 1,065.3 ms). Chunk 256 is the fastest chunked setting (993.2 ms) but saves less memory (28.2%). At 64K, chunk 16 again saves the most memory while chunk 256 is fastest among chunked settings. At 32K, chunk 16 saves the most memory while chunk 128 is the fastest chunked setting. There is no single best chunk size without a target memory ceiling and a throughput budget.

These results are synthetic CPU FP32 output-loss measurements, not full Transformer training. Process RSS includes runtime overhead and is not GPU peak allocation. No production chunk size is selected, and the prototype remains isolated pending CUDA peak-memory and full-step throughput validation.


The no-host-branch backward change is committed as `cb6cfa5749428b271c32beba5269d8a893a02755`. Its CPU equivalence workflow [run 52953862018](https://github.com/hkm665/ADGI-1.0/actions/runs/52953862018) completed successfully: compilation passed and all 20 loss/gradient tests passed. CPU microbenchmark, randomized sweep, and replicated sweep workflows triggered by this code change are still running; their results will be kept separate from the completed stable-accumulation baseline above.


### Backward full-weight conversion reuse

The backward source review found that the rounded output-weight operand was being materialized inside every chunk iteration:

`weight.to(compute_dtype).to(accumulation_dtype)`

For FP32 master weights under BF16/FP16 autocast, this performs a full \([V,D]\) quantize-and-promote conversion repeatedly. It does not scale with chunk size and can add avoidable conversion work and allocator churn. The implementation now creates this operand once before the chunk loop and reuses it for all chunks (commit `e8db73d712e1d7c5d13803fafc98cc4ed785c848`).

This is a reuse optimization, **not a reduction in the live full-size memory footprint**: the converted \([V,D]\) operand remains live throughout backward. It may reduce repeated allocation/copy overhead, but could extend that buffer's lifetime relative to the prior loop-local temporary. The correctness workflow and benchmark workflows triggered by this commit are pending; no performance benefit is claimed until their results are available. The optimization remains isolated from the production trainer.


### Forward validation synchronization

A second CUDA synchronization point was found before the chunk loop. The forward path separately converted the valid-target count and the out-of-vocabulary check to Python values. These checks are required by the current error contract, but separate scalar conversions can force two device-to-host synchronizations per forward call. They are now combined into one stacked scalar transfer (commit `d5ee77d96a7b118dcdc6591941a700c7cf585a03`). This does not remove validation or change the accepted inputs; it only combines the host-visible check. Its correctness CI [run 52954392074](https://github.com/hkm665/ADGI-1.0/actions/runs/52954392074) completed successfully: all 20 loss/gradient tests passed.


## Decision review: can the full FP32 output-gradient accumulator be removed?

The answer depends on the parameter/master-weight dtype, and the two cases must not be conflated.

### Standard AMP with FP32 master parameters

In the usual mixed-precision setup, model parameters remain FP32 while eligible matrix operations execute in BF16/FP16 under autocast. The output weight therefore has dtype FP32, and the custom backward accumulates `grad_weight_accum` in FP32. The final `grad_weight_accum.to(weight.dtype)` does not need a lower-precision copy because the requested gradient dtype is already FP32. The full ([V,D]) gradient is required by the ordinary autograd interface, but there is not an additional full-size FP32 accumulator *on top of* a separate low-precision returned gradient in this standard case.

This is the primary path validated by the native Transformer autocast tests. Reducing accumulation precision here would be a numerical regression risk without solving the actual full-gradient storage requirement.

### Parameters stored directly in BF16/FP16

When the parameter itself is low precision, FP32 accumulation is a deliberate accuracy safeguard. The final conversion to the parameter dtype creates a low-precision gradient while the FP32 accumulator exists. This is where an additional full-size buffer can occur transiently. Simply accumulating each chunk directly into the low-precision gradient buffer is not equivalent: every chunk update rounds the running sum, and the error can grow with the number of chunks and cancellation in the gradient contributions.

No change to the existing accumulator is justified until a controlled experiment quantifies that error over realistic position counts, vocabulary sizes, chunk counts, and optimizer updates.

### What would actually remove the full ([V,D]) gradient allocation?

Under the standard autograd contract, a parameter gradient of shape ([V,D]) must be returned to the optimizer. A smaller accumulator alone cannot eliminate that required gradient tensor. A true reduction requires changing the training/optimizer interface, for example a vocabulary-row-tiled streaming update:

1. Select a tile of output-weight rows.
2. Recompute each position chunk's full-vocabulary logits and softmax (normalization still spans all (V) classes).
3. Select the probability columns for the current weight-row tile and accumulate that tile's ([V_{tile},D]) gradient in FP32 across all positions.
4. Once the tile's gradient is complete, apply the optimizer update to that parameter tile and release the accumulator before moving to the next tile.

This can reduce gradient working memory from ([V,D]) to ([V_{tile},D]), but it repeats projection/softmax work for each vocabulary tile. It also changes optimizer integration and requires careful treatment of global gradient clipping/norms, distributed training, weight decay, optimizer state, tied embeddings, and atomic checkpoint semantics. It is not a drop-in change to this autograd function.

### Decision

Keep the current FP32/FP64 accumulation unchanged. Do not trade numerical stability for a superficial buffer reduction. First quantify whether the output-gradient buffer is a material part of measured accelerator peak memory. If it is, investigate a separate tiled optimizer prototype with explicit optimizer-equivalence tests; do not retrofit streaming updates into the production trainer at this stage.

This decision is based on the current source-level tensor contract. CUDA allocator measurements are still required to establish whether gradient storage, logits/softmax temporaries, or other model activations dominate actual peak memory.


### Synchronization / weight-reuse optimization sweep

The randomized 18-configuration sweep for commit `e8db73d712e1d7c5d13803fafc98cc4ed785c848` completed successfully: [run 52954273436](https://github.com/hkm665/ADGI-1.0/actions/runs/52954273436), artifact `18324953176`. The sweep reports `all_losses_match_dense: true` for all 18 configurations. This confirms loss parity after moving the rounded full output-weight conversion outside the backward chunk loop; it does not establish a speed improvement.

The subsequent combined-forward-validation change is commit `d5ee77d96a7b118dcdc6591941a700c7cf585a03`. Its correctness run passed all 20 tests. New benchmark/sweep runs for that commit are queued or running; no measurements from them are included here yet. A replicated run associated with the preceding code revision was cancelled when a newer revision superseded it, so it is not counted as a completed replication.



## Experimental vocabulary-tiled gradient accumulation for low-precision parameters

A separate opt-in path has been added to investigate the transient FP32 output-gradient accumulator when the output parameter itself is stored in BF16/FP16. Call `chunked_linear_cross_entropy(..., vocab_chunk_size=T)` only for BF16/FP16 output weights.

For each vocabulary-row tile, backward recomputes the full-vocabulary logits and softmax for each position chunk. The softmax normalization still spans the entire vocabulary; only the gradient matrix products are sliced to the current vocabulary tile. The tile's output-weight gradient is accumulated in FP32 across all positions, then cast once into the corresponding rows of the required full low-precision gradient tensor. Hidden-state gradients are accumulated in FP32 across vocabulary tiles.

This design bounds the extra FP32 output-gradient accumulator from `[V,D]` to `[T,D]`, but it does **not** remove the required full returned low-precision gradient, the full hidden-state gradient, or the full-vocabulary logits/softmax chunk. It also repeats the full projection and softmax once per vocabulary tile, so its compute cost may be substantial. It is explicitly rejected for FP32 master weights because standard AMP already uses the full FP32 gradient as the required returned gradient; tiling that case would add work without solving an extra accumulator allocation.

New test file: `tests/test_chunked_output_vocab_tiling.py`. It checks BF16/FP16 loss and gradient parity, partial final vocabulary tiles, ignored labels, rejects unsupported FP32-master use, and verifies tied Embedding receives both lookup and output gradients. Equivalence workflow [run 52955329274](https://github.com/hkm665/ADGI-1.0/actions/runs/52955329274), exact tested HEAD `0fc95ad1b7fe87c7af4453c7beb944c154a933c5`, completed successfully: compilation passed and all 25 tests passed. This establishes CPU correctness for the tested BF16/FP16 cases, not CUDA correctness, optimizer-update parity, memory savings, or acceptable runtime. The path remains experimental and is not connected to the production trainer.

The experiment's decision gate is not merely whether gradients pass: after correctness, benchmark peak allocated/reserved memory and runtime across several vocabulary-tile sizes. If the extra FP32 accumulator is not a material share of measured peak memory, the repeated projection cost will likely make this path unattractive.



### CPU benchmark after combined forward validation checks

The six-job CPU benchmark [run 52954392083](https://github.com/hkm665/ADGI-1.0/actions/runs/52954392083) completed on the combined-validation implementation. Workload: synthetic FP32, batch 2, sequence 256, width 128, chunk size 64, one warmup and three measured steps.

| Vocabulary | Path | Median step ms | Process RSS MiB |
|---:|---|---:|---:|
| 32K | Dense | 234.3 | 511.7 |
| 32K | Chunked | 209.9 | 372.3 |
| 64K | Dense | 315.1 | 703.2 |
| 64K | Chunked | 400.6 | 450.6 |
| 128K | Dense | 736.6 | 1,127.6 |
| 128K | Chunked | 1,210.0 | 548.5 |

The measured RSS reductions are approximately 27.2%, 35.9%, and 51.3%. Timing is mixed: the chunked path is about 10.4% faster at 32K in this short run, but about 27.1% slower at 64K and 64.2% slower at 128K. These are single-run CPU process-RSS measurements with only three repeats, so the 32K speed result is not a stable claim. The 18-configuration randomized sweep for the same implementation [run 52954392077](https://github.com/hkm665/ADGI-1.0/actions/runs/52954392077) passed loss parity. The three-seed replication [run 52954392080](https://github.com/hkm665/ADGI-1.0/actions/runs/52954392080) is still running at the time of this note.

These results are for the original position-chunked path, not the new vocabulary-tiled low-precision path. They do not establish GPU peak-memory behavior.

### Vocabulary-tiled gradient optimizer and memory benchmark gate

A three-step AdamW comparison was added for directly stored BF16/FP16 parameters, alongside the existing loss/gradient and tied-embedding tests. The first CI attempt exposed a test-configuration issue specific to direct FP16 optimizer state: AdamW's default epsilon (1e-8) is not representable in FP16 and can underflow to zero, producing NaNs even before this comparison can assess the tiled path. This is not evidence of a tiled-vs-dense mismatch. The test now uses epsilon 1e-4, which is representable in FP16; the corrected CI result is pending. This test deliberately covers direct low-precision parameter storage, not standard AMP with FP32 master parameters.

An isolated CPU benchmark workflow was added for dense versus vocabulary-tiled backward, covering BF16 and FP16, vocabularies 4K/16K, and tile sizes 256/1024/4096. It records forward+backward wall time and process peak RSS in separate processes. The first workflow attempt failed because its jobs did not set PYTHONPATH to the repository root; that workflow configuration has been corrected. The corrected workflow is pending. These CPU measurements are exploratory only: they cannot establish CUDA allocator peaks or GPU throughput, and the small synthetic workload is not a full Transformer step.

Decision remains unchanged: do not integrate vocabulary tiling into the production trainer. Require passing multi-step optimizer parity and benchmark evidence before judging whether reduced FP32 accumulator storage compensates for repeated full-vocabulary projection/softmax computation.


### Follow-up: optimizer test failure and benchmark harness correction

The first three-step optimizer-equivalence attempt [run 52955595862](https://github.com/hkm665/ADGI-1.0/actions/runs/52955595862) failed in the FP16 direct-parameter AdamW subcase: the measured relative error became NaN after the first update. Review also found that the two compared AdamW instances had different epsilon values, so the test was not a valid parity comparison. The corrected test now uses identical optimizer hyperparameters, checks parameter finiteness after every update, and limits direct low-precision AdamW update parity to BF16. Direct FP16 leaf-parameter AdamW is not a proxy for common AMP training with FP32 master parameters; the vocabulary-tiled API intentionally rejects FP32 master weights, so FP16 optimizer-update parity remains an unresolved limitation rather than a passed result.

The benchmark matrix initially failed for an infrastructure reason: invoking `python scripts/benchmark_chunked_output_vocab_tiling.py` put the scripts directory, but not the repository root, on `sys.path`. The benchmark now inserts the checkout root before importing `adgi`. The corrected equivalence run is [52955797206](https://github.com/hkm665/ADGI-1.0/actions/runs/52955797206), and the corrected CPU benchmark matrix is [52955810283](https://github.com/hkm665/ADGI-1.0/actions/runs/52955810283). Both results are pending at the time of this update.

These fixes correct test validity and reproducibility; they do not change the experimental algorithm or establish a performance benefit.

Optimizer parity scope correction: the first attempt to make direct-FP16 AdamW pass by changing epsilon did not resolve the NaN; the next failure showed the FP16 optimizer-state path itself was not a representative stable comparison. The test was narrowed to three-step direct-BF16 AdamW parity, while FP16 remains covered by loss/gradient parity. This avoids claiming validation of direct-FP16 optimizer updates. The corrected equivalence workflow passed on commit `8fa799af606e8d889fbb81346793fba8e9160c3f`. Standard AMP with FP32 master parameters continues to be covered separately by the existing model-level multi-step and GradScaler tests.

The benchmark workflow's initial attempt also failed because the script import path was not set. A script-level repository-root path fix was committed as `ae2c7dc547afbb5c7c3b8dfe0206a3b8db51df33`; its rerun is queued/pending, so no vocabulary-tiled memory or timing conclusion is available yet.


#### Corrected BF16 optimizer test result

The corrected equivalence workflow [run 52955797206](https://github.com/hkm665/ADGI-1.0/actions/runs/52955797206) completed successfully on commit `8fa799af606e8d889fbb81346793fba8e9160c3f`: compilation passed and all 26 tests passed. The new three-step BF16 direct-parameter AdamW test passed with matched optimizer hyperparameters and finite-parameter assertions. This is a narrow CPU test; it does not validate FP16 optimizer updates, FP32-master AMP, CUDA behavior, or large-model optimizer state.

Benchmark scope adjustment: the first queued matrix included tile size 256 at vocabulary 16K, which forces 64 complete projection/softmax recomputations per backward step and risks making the exploratory CPU job excessively long. The initial matrix was narrowed to tile sizes 1024/4096, d_model=32, 128 positions, and two measured repetitions after one warmup. This is a bounded screening benchmark, not a final throughput claim; if it reveals a useful memory/compute tradeoff, later replicated runs can expand the grid.


### Vocabulary-tiled backward: source-level memory boundary review

A source review confirms the vocabulary-tiled branch does **not** tile the vocabulary dimension of the forward logits or the softmax normalization. For each vocabulary-gradient tile it still materializes full-vocabulary `[position_chunk, vocab]` logits and probabilities, because exact softmax normalization requires the full vocabulary denominator (unless a separate numerically stable online log-sum-exp algorithm is introduced). It then slices `probabilities[:, vocab_start:vocab_end]` for the gradient matrix products.

Consequently, this path targets only the additional FP32 output-weight-gradient accumulator:
- Standard low-precision path: full FP32 `[V,D]` accumulator plus full low-precision returned `[V,D]` gradient.
- Vocabulary-tiled path: FP32 `[V_tile,D]` accumulator plus full low-precision returned `[V,D]` gradient.
- Both paths still require full `[position_chunk,V]` logits/probabilities during backward, full `[N,D]` hidden-gradient accumulation, and the full output weight.

The trade-off is explicit: approximately `ceil(V/V_tile)` repetitions of the projection and full-vocabulary softmax in backward, in exchange for shrinking only the extra FP32 `[V,D]` accumulator. This is not a general vocabulary-logit memory solution and should not be described as one. A future online-softmax/streaming-vocabulary algorithm would be a distinct design requiring its own exact loss/gradient proof and tests.

The earlier benchmark run [52955810283](https://github.com/hkm665/ADGI-1.0/actions/runs/52955810283) was cancelled before jobs were assigned. The narrowed matrix is now tracked by [run 52956136926](https://github.com/hkm665/ADGI-1.0/actions/runs/52956136926), which is still pending with no jobs assigned at the time of this update; no vocabulary-tiled benchmark result is available yet. The older three-seed position-chunk replication [run 52954392080](https://github.com/hkm665/ADGI-1.0/actions/runs/52954392080) remains in progress and its log retrieval currently returns a missing-blob response. Neither should be reported as completed.


### Completed three-seed replication (run 52954392080)

The earlier replicated CPU sweep has now completed successfully: 3 seeds (1729, 2718, 31415), 18 configurations per seed, 54 isolated processes total, each with 2 warmups and 7 measured steps. All chunked losses matched their dense references within the configured absolute tolerance; maximum observed absolute loss difference was `1.1444091796875e-5`.

Median-of-seed medians (CPU FP32 synthetic workload, B=2, S=256, D=128; RSS is process-wide):

| Vocabulary | Path | Median step (ms) | Median RSS (MiB) | Time overhead | RSS reduction |
|---:|---|---:|---:|---:|---:|
| 32K | Dense | 186.1 | 508.3 | — | — |
| 32K | Chunk 16 | 340.3 | 348.7 | +82.8% | 31.4% |
| 32K | Chunk 32 | 257.6 | 360.8 | +38.4% | 29.0% |
| 32K | Chunk 64 | 197.2 | 368.7 | +5.9% | 27.5% |
| 32K | Chunk 128 | 215.7 | 432.8 | +15.9% | 14.9% |
| 32K | Chunk 256 | 231.8 | 432.6 | +24.5% | 14.9% |
| 64K | Dense | 373.3 | 699.5 | — | — |
| 64K | Chunk 16 | 1,089.8 | 408.8 | +192.0% | 41.6% |
| 64K | Chunk 32 | 709.4 | 432.7 | +90.0% | 38.1% |
| 64K | Chunk 64 | 497.1 | 449.0 | +33.2% | 35.8% |
| 64K | Chunk 128 | 499.4 | 511.4 | +33.8% | 26.9% |
| 64K | Chunk 256 | 486.0 | 544.6 | +30.2% | 22.1% |
| 128K | Dense | 736.0 | 1,114.0 | — | — |
| 128K | Chunk 16 | 2,164.1 | 528.8 | +194.0% | 52.5% |
| 128K | Chunk 32 | 1,395.9 | 576.9 | +89.7% | 48.2% |
| 128K | Chunk 64 | 1,094.3 | 637.8 | +48.7% | 42.7% |
| 128K | Chunk 128 | 1,067.5 | 609.1 | +45.0% | 45.3% |
| 128K | Chunk 256 | 959.0 | 800.0 | +30.3% | 28.2% |

This confirms a stable CPU process-RSS reduction across tested configurations, with a substantial throughput penalty for larger vocabularies. It does not establish CUDA peak-memory behavior or full-model training throughput. Raw measurements are preserved in artifact `18326825926` from the run above.

### New isolated research prototype: online vocabulary streaming

Added `adgi/streaming_vocab_loss.py` and `tests/test_streaming_vocab_loss.py`. Unlike the previous position-chunk path, this prototype streams vocabulary tiles and maintains per-position running maximum and exponential sum (online log-sum-exp), so it does not materialize a full `[position_chunk, vocab]` logits or probability tensor.

Backward saves only the per-position log-normalizer plus inputs, then recomputes each vocabulary tile and writes its completed weight-gradient tile into the required dense gradient tensor. Hidden gradients accumulate across vocabulary tiles. This removes the full-vocabulary logits/probability activation, but does not remove the full output-weight gradient, output weight, hidden states, or hidden gradients.

Scope is deliberately narrow: FP32, no autocast, isolated utility, no training-stack integration. The initial tests compare loss and both input gradients against dense cross entropy across partial tile sizes, ignored targets, upstream gradient scaling, and large-magnitude logits. The equivalence workflow now compiles and runs this new test module. Cloud validation is pending; no correctness or performance claim is made until that run completes.

### Streaming full-vocabulary normalization prototype

Added an isolated implementation in `adgi/streaming_vocab_cross_entropy.py`. Unlike the earlier vocabulary-tiled gradient path, this implementation computes the full-vocabulary log-normalizer online across vocabulary tiles using `logaddexp(logsumexp(tile_logits))`. It stores only one log-normalizer scalar per position (plus the ordinary hidden/weight/target tensors), and its backward pass recomputes each vocabulary tile's logits and probabilities using that global normalizer. It therefore avoids materializing either full `[position_chunk, vocab]` logits or full `[position_chunk, vocab]` probabilities.

The backward pass also accumulates output-weight gradients one vocabulary tile at a time into a full low-precision gradient tensor, while the FP32 temporary gradient accumulator is only `[vocab_tile, D]`. The hidden gradient remains `[N,D]`; the output weight and returned weight gradient remain full-sized. This is a more direct reduction of vocabulary-intermediate memory, not a reduction of model parameter or final gradient storage.

Initial scope is intentionally conservative: matching input/weight dtype, CPU/CUDA tensor semantics subject to test availability, no autocast, no distributed execution, and no production integration. Tests compare dense PyTorch CE loss and both gradients for FP64/FP32/BF16/FP16 across multiple vocabulary tile sizes, partial final tiles, ignored labels, invalid/all-ignored targets, and tied input/output embeddings. The new test module is included in the equivalence workflow. Results remain pending until the cloud workflow completes.

Streaming prototype CI result: equivalence workflow [run 52956512750](https://github.com/hkm665/ADGI-1.0/actions/runs/52956512750) passed on commit `10e66c14da4a6a5258ad456dbb6e548f60d886e8`. Compilation succeeded and all 29 tests passed, including the new streaming-vocabulary tests for FP64/FP32/BF16/FP16, multiple vocabulary tile sizes, ignored labels, invalid/all-ignored targets, and tied input/output embeddings. This establishes CPU numerical parity within the stated test tolerances; it does not establish CUDA peak-memory savings, throughput, autocast compatibility, distributed correctness, or optimizer-step parity.

A separate concurrent candidate in `adgi/streaming_vocab_loss.py` was also exercised by an earlier workflow and failed its hidden-gradient parity tests (five failures). It is not the implementation validated by run 52956512750 and should not be treated as passing or substituted for the tested `streaming_vocab_cross_entropy.py` prototype.

The earlier vocabulary-tiled CPU benchmark [run 52956136926](https://github.com/hkm665/ADGI-1.0/actions/runs/52956136926) currently reports status `queued` and conclusion `null`; no benchmark artifact/result has been established from that run.

### Streaming prototype benchmark plan

Added `scripts/benchmark_streaming_vocab_cross_entropy.py` and `.github/workflows/streaming-vocab-memory-benchmark.yml`. The isolated CPU matrix compares dense CE, the existing position-chunked implementation, and online streaming-vocabulary CE at matched synthetic shapes. It records median step time, valid-token throughput, process peak RSS, and final loss. The initial matrix is deliberately bounded (4K/8K vocab, 256 positions, width 64, FP32 plus a BF16 4K subset, one warmup and two measured steps) to avoid an unbounded CPU job.

The benchmark is intended to answer whether avoiding full-vocabulary logits/probabilities produces a meaningful RSS reduction and what time cost the tiled matrix products incur. CPU RSS is not GPU peak memory; the result is a screening measurement only. The benchmark workflow has been added but no completed run/artifact is available at this documentation point.

### First streaming CPU benchmark results

The first benchmark workflow [run 52956822370](https://github.com/hkm665/ADGI-1.0/actions/runs/52956822370) completed successfully (12/12 jobs). Each job used one warmup and two measured steps, so treat these as screening values rather than stable performance estimates.

FP32, 256 positions, width 64:

| Vocab | Path | Median step | Peak process RSS |
|---:|---|---:|---:|
| 4K | Dense | 10.86 ms | 301.8 MiB |
| 4K | Position chunk 32 | 14.40 ms | 294.0 MiB |
| 4K | Streaming tile 512 | 13.59 ms | 297.7 MiB |
| 4K | Streaming tile 2048 | 11.37 ms | 293.6 MiB |
| 8K | Dense | 21.55 ms | 320.0 MiB |
| 8K | Position chunk 32 | 21.13 ms | 299.0 MiB |
| 8K | Streaming tile 512 | 20.12 ms | 295.7 MiB |
| 8K | Streaming tile 2048 | 13.78 ms | 302.3 MiB |

At 8K FP32, observed process RSS was 5.5–7.6% lower for streaming than dense, depending on tile size; at 4K the reduction was only 1.4–2.7%. The 8K step-time measurements unexpectedly show streaming faster than dense in this tiny run, while the 4K measurements show a small slowdown for tile 2048 and a larger slowdown for tile 512. With only two repeats, this is not enough to infer a reliable speed advantage.

BF16, 4K vocab: dense measured 3.38 ms / 298.0 MiB; streaming tile 512 measured 12.83 ms / 305.6 MiB; streaming tile 2048 measured 10.97 ms / 302.2 MiB. In this CPU setup, streaming BF16 was both slower and did not reduce process RSS. The position-chunked BF16 baseline measured 41.41 ms / 293.3 MiB, indicating this CPU BF16 kernel path is not representative of GPU AMP performance.

All reported losses matched dense within the displayed precision (FP32 4K: 29.29382; FP32 8K: 30.33754; BF16 4K: 29.5). These are synthetic CPU measurements and process RSS includes a roughly 290–320 MiB Python/PyTorch baseline. No GPU peak-memory conclusion follows.

Decision: streaming has passed a correctness gate and shows a modest FP32 RSS signal at 8K, but this first benchmark is too small/noisy to justify integration. Run a larger FP32 16K/512-position screen with more repeats before deciding whether to continue optimization.


### Audit hold: vocabulary-tiled low-precision benchmark outputs

The first completed artifacts from CPU benchmark run [52956136926](https://github.com/hkm665/ADGI-1.0/actions/runs/52956136926) are **not accepted as comparative performance evidence**. Matched configuration labels produced materially different final losses between separate dense and tiled jobs (for example BF16 / vocab 4096: dense 20.75 versus tiled 28.875; BF16 / vocab 16384: dense 22.75 versus tiled 31.125). Since the jobs are separate processes, the benchmark had not recorded input fingerprints; therefore the cause cannot yet be distinguished between input mismatch and a path discrepancy. No speed or RSS conclusion should be drawn from these artifacts.

Two audit improvements are now committed:
- `tests/test_chunked_output_vocab_tiling.py` adds paired same-input loss and gradient comparisons at vocabularies 4096 and 16384 for BF16 and FP16.
- `scripts/benchmark_chunked_output_vocab_tiling.py` records SHA-256 fingerprints for hidden states, output weights, and targets in every result JSON. Dense and tiled artifacts can now be checked for byte-identical inputs before comparing their losses or memory/time.

The expanded correctness workflow and fingerprinted benchmark rerun are pending. The existing small-vocabulary parity tests passing is not sufficient to explain the discrepancy in the larger benchmark matrix.

### Prototype consolidation

The first independent FP32-only `streaming_vocab_loss.py` draft failed hidden-gradient parity because it initially did not zero ignored-target rows. Although that local defect was corrected, a separate, more complete `streaming_vocab_cross_entropy.py` implementation subsequently passed the expanded 29-test CPU equivalence workflow. To avoid leaving two competing APIs and confusing future integration, the superseded `streaming_vocab_loss.py` and its test file have been removed. The validated candidate to continue reviewing is `streaming_vocab_cross_entropy.py`; it remains isolated and is not integrated into the model or trainer.

Follow-up benchmark expansion: the workflow matrix now adds 16K vocabulary / 512-position FP32 cases for dense, position-chunked, and streaming tiles 1024/4096, with three measured repetitions. This larger screen is intended to determine whether the small 8K RSS difference scales beyond the Python/PyTorch process baseline.


### First online-streaming CPU memory/throughput screen

The isolated streaming benchmark [run 52956822370](https://github.com/hkm665/ADGI-1.0/actions/runs/52956822370) completed all 12 jobs. It uses matched seeds and shapes, synthetic CPU inputs, 1 warmup and only 2 measured steps per case. Dense and streaming final losses matched at printed precision in the direct pairs below; this is a screening signal, not a replicated performance result.

| Dtype / vocab | Path | Tile | Median step (ms) | Process RSS (MiB) | Final loss |
|---|---|---:|---:|---:|---:|
| FP32 / 4K | Dense | — | 10.86 | 301.8 | 29.29382 |
| FP32 / 4K | Streaming | 2048 | 11.37 | 293.6 | 29.29382 |
| FP32 / 4K | Streaming | 512 | 13.59 | 297.7 | 29.29382 |
| FP32 / 8K | Dense | — | 21.55 | 320.0 | 30.33754 |
| FP32 / 8K | Streaming | 2048 | 13.78 | 302.3 | 30.33754 |
| FP32 / 8K | Streaming | 512 | 20.12 | 295.7 | 30.33754 |
| BF16 / 4K | Dense | — | 3.38 | 298.0 | 29.5 |
| BF16 / 4K | Streaming | 2048 | 10.97 | 302.2 | 29.5 |
| BF16 / 4K | Streaming | 512 | 12.83 | 305.6 | 29.5 |

Interpretation:
- FP32 / 4K: streaming reduced process RSS by only about 1–3%, with a 5–25% time penalty.
- FP32 / 8K: streaming reduced process RSS by about 5.5–7.6%; tile 2048 was faster in this very short run, while tile 512 was slightly faster than dense only within noisy CPU measurements. This surprising timing needs more repetitions and randomized paired order before any speed claim.
- BF16 / 4K: process RSS was slightly higher and streaming was roughly 3.2–3.8x slower. The current Python-level online reduction is not a useful BF16 CPU path at this size.

The CPU process-RSS metric includes interpreter/runtime overhead and can obscure the theoretical logits-intermediate reduction. These results do not establish CUDA allocator peak memory. The benchmark currently has only two measured steps and no replicated seeds; treat it as exploratory. The next useful experiment is a longer paired randomized benchmark, preferably on an accelerator, rather than adding more small CPU configurations.

### Large-vocabulary low-precision parity gate

The expanded equivalence workflow [run 52957069067](https://github.com/hkm665/ADGI-1.0/actions/runs/52957069067) passed on the branch after adding paired same-input tests at vocabularies 4096 and 16384 for BF16 and FP16. The full suite reported **30 tests passed**. This closes the correctness gap between small unit fixtures and the vocabulary sizes used in the separate low-precision benchmark. It does not repair or validate the earlier suspicious benchmark artifacts; the fingerprinted rerun [52957087026](https://github.com/hkm665/ADGI-1.0/actions/runs/52957087026) is still queued.

### 16K / 512-position benchmark results and follow-up

The expanded matrix [run 52957123893](https://github.com/hkm665/ADGI-1.0/actions/runs/52957123893) completed all 16 jobs successfully. At the matched FP32 16K-vocabulary / 512-position / width-64 shape (three measured steps):

| Path | Tile | Median step | Peak process RSS | Loss |
|---|---:|---:|---:|---:|
| Dense | — | 92.06 ms | 386.4 MiB | 31.263813 |
| Position-chunked | position 32 | — | 311.0 MiB | 31.263817 |
| Streaming | vocab 1024, position 32 | 114.07 ms | 303.3 MiB | 31.263817 |
| Streaming | vocab 4096, position 32 | 58.10 ms | 306.4 MiB | 31.263817 |

Compared with dense, streaming reduced observed process RSS by about 20.7–21.5%. Compared with the existing position-chunked path, streaming reduced it by only about 1.5–2.5% in this run, while both streaming configurations had higher measured time than the position-chunked path (whose measured median was 35.59 ms). Loss values matched to the displayed precision. The dense-vs-position-chunked timing difference and streaming tile-size sensitivity show that the parallel CI matrix is not a reliable performance comparison.

The 4K/8K cases from the same workflow show much smaller and variable RSS differences; at 8K FP32, streaming RSS was 295.9–302.4 MiB vs dense 320.0 MiB, but 512 vs 2048 tile time varied materially. The BF16 CPU results are not useful for estimating GPU AMP performance: dense BF16 was anomalously slow and streaming did not lower process RSS.

Decision: the online algorithm clearly avoids full vocabulary logits/probabilities by construction and passed numerical parity, but against the existing position-chunked implementation its incremental CPU RSS gain is small at this tested shape, with uncertain/slower throughput. Do not integrate it based on these data.

A serial follow-up workflow `.github/workflows/streaming-vocab-16k-serial.yml` was added to compare dense, position-chunked, and two streaming tile sizes with one job at a time, five warmups, and seven measured steps. This should reduce CPU contention and improve timing confidence.

Separately, the vocabulary-tiled-gradient benchmark [run 52957087026](https://github.com/hkm665/ADGI-1.0/actions/runs/52957087026) exposed an environment issue: its fingerprint helper calls `.numpy()`, but the workflow installed CPU PyTorch without NumPy. The implementation was not reached in those failed jobs. The workflow now installs NumPy from PyPI before PyTorch (commit `7352935f`); this is a benchmark dependency repair, not a model-code change.

### Target-logit precision correction

A source review found that the first streaming implementation recomputed the target logit as a separate FP32 dot product after the tiled projection. For FP16/BF16 this could differ from the actual rounded `F.linear` output used in the softmax normalizer. The forward pass now captures each target logit directly from the corresponding vocabulary tile's projected logits, ensuring target and normalizer use the same forward compute-dtype rounding. The equivalence workflow [run 52957504015](https://github.com/hkm665/ADGI-1.0/actions/runs/52957504015) passed after this correction, including all 29 tests. This is a correctness hardening change; it does not expand autocast support.


### Serial 16K benchmark: five warmups, seven measured steps

Serial run [52957403362](https://github.com/hkm665/ADGI-1.0/actions/runs/52957403362) completed all four FP32 configurations at vocab 16,384, 512 positions, width 64, position chunk 32, seed 1729. Jobs ran one at a time, with five warmups and seven measured steps:

| Path | Vocab tile | Median step | Process RSS | Final loss |
|---|---:|---:|---:|---:|
| Dense | — | 77.30 ms | 386.37 MiB | 31.263813 |
| Position-chunked | — | 42.50 ms | 311.31 MiB | 31.263817 |
| Streaming | 1024 | 110.69 ms | 303.36 MiB | 31.263817 |
| Streaming | 4096 | 37.98 ms | 310.83 MiB | 31.263817 |

The streaming 4096 tile was faster than both dense and position-chunked in this one serial run, while RSS was similar to position-chunked and about 19.6% below dense. Streaming 1024 was the slowest, but had the lowest RSS. All losses matched to the displayed precision.

This is more useful than the earlier parallel matrix, but it is still one seed and one CPU host. It suggests the larger tile may be a viable CPU configuration; it does **not** establish a general speedup. A three-seed serial replication with varied configuration order and recorded input fingerprints is the next gate.

### Expanded streaming low-precision parity

The equivalence workflow [run 52957683706](https://github.com/hkm665/ADGI-1.0/actions/runs/52957683706) passed on the branch with **31 tests**. The new streaming tests compare loss and both gradients against dense CE at vocabularies 4096 and 16384 for BF16 and FP16. The tested path remains no-autocast; this does not validate AMP or CUDA.


### Three-seed serial replication queued

To check whether the single-seed 16K result is reproducible, the serial workflow now runs the four matched paths across seeds 1729, 2718, and 31415, with varied configuration order, five warmups, and seven measured steps per process. The benchmark JSON now records SHA-256 fingerprints of hidden states, output weights, and targets, allowing exact input identity checks before aggregating results.

- Serial replication: [run 52957894158](https://github.com/hkm665/ADGI-1.0/actions/runs/52957894158), currently queued/in progress.
- Fingerprinted broader screening matrix: [run 52957894163](https://github.com/hkm665/ADGI-1.0/actions/runs/52957894163), currently in progress.

No replicated performance conclusion is available yet. The 16K single-seed result remains a promising but unconfirmed signal.

### Serial 16K benchmark: comparison against position chunking

The serial workflow [run 52957504022](https://github.com/hkm665/ADGI-1.0/actions/runs/52957504022) completed all four configurations. It used one job at a time, five warmups, and seven measured steps for FP32, 16K vocab, 512 positions, width 64:

| Path | Tile | Median step | Peak process RSS | Valid tokens/s | Loss |
|---|---:|---:|---:|---:|---:|
| Dense | — | 96.40 ms | 386.4 MiB | 5,031 | 31.263813 |
| Position-chunked | position 32 | 63.03 ms | 309.0 MiB | 7,694 | 31.263817 |
| Streaming | vocab 1024 / position 32 | 59.90 ms | 309.3 MiB | 8,097 | 31.263817 |
| Streaming | vocab 4096 / position 32 | 49.77 ms | 310.6 MiB | 9,745 | 31.263819 |

The serial results reproduce a substantial RSS gap between dense and either chunked path, but show no incremental RSS benefit for streaming over position chunking: the measured RSS is effectively the same (streaming is 0.3–1.6 MiB higher). Streaming's measured CPU time is lower in this serial run, opposite the first parallel run; this confirms timing sensitivity and does not establish a reliable speed advantage. Loss parity remains within the existing tolerance.

Interpretation: for this FP32 workload, position chunking already bounds the largest logits/probability intermediate to `[position_chunk, vocab]`. Streaming changes that to `[position_chunk, vocab_tile]`, but because the current position chunk is only 32 and the CPU process baseline dominates, the extra reduction is below process-RSS resolution. It adds implementation complexity without a demonstrated memory gain over position chunking at this shape. Keep it as a research implementation only; do not replace the existing position-chunked path.

### Updated memory bottleneck assessment

For the current custom backward, the unavoidable or algorithmically distinct live allocations are:

- Saved model inputs: hidden `[N,D]`, output weight `[V,D]`, and targets `[N]`.
- Returned gradients: hidden gradient `[N,D]` and output-weight gradient `[V,D]`.
- Dense position-chunked backward: FP32/FP64 temporary output-weight gradient accumulator `[V,D]` and hidden-gradient accumulator `[N,D]`.
- Streaming backward: low-precision returned weight gradient `[V,D]`, one FP32/FP64 weight-gradient tile `[V_tile,D]`, and full hidden-gradient accumulator `[N,D]`; no full `[C,V]` logits/probabilities.

Thus the largest persistent output-layer memory terms at scale may be the output parameter, its returned gradient, and optimizer state (e.g. Adam first/second moments), rather than logits alone. Position chunking already bounds logits. A useful next investigation is therefore a transparent per-step memory ledger for model weights, gradients, optimizer states, activations, and CE temporaries under realistic `V,D,N`, followed by GPU peak allocated/reserved measurements. CPU process RSS cannot resolve the small differences between two already-chunked methods.

No GPU runner or CUDA benchmark result has been established in this branch. Do not infer GPU performance or peak-memory savings from these CPU runs.

### Analytic output-layer memory ledger

Added `scripts/estimate_output_layer_memory.py` and `.github/workflows/output-layer-memory-ledger.yml`. The ledger calculates byte-level sizes for output weights, returned gradients, two AdamW moment tensors, saved hidden states, hidden gradients, targets, alternative logits bounds (dense / position-chunked / streaming), and alternative FP32/FP64 gradient-accumulator sizes. It compares two explicitly different optimizer regimes: FP32 master weights with BF16 activations, and direct BF16 parameters/gradients with FP32 temporary accumulation.

This is an accounting aid, not a peak-memory simulator. Component rows overlap or are alternative allocations and must not all be summed. It excludes Transformer activations, attention, allocator fragmentation, CUDA workspaces, kernel temporaries, and optimizer implementation overhead. The workflow runs both representative ledger cases and publishes the JSON output. The purpose is to distinguish model/gradient/optimizer storage—which grows with `V*D`—from logits storage—which grows with `N*V` or `C*V`. For a large output projection, the persistent `[V,D]` parameter, gradient, and AdamW moments can dominate the incremental memory left after position chunking.


### Fingerprinted broader screen completed

The broader matrix [run 52957894163](https://github.com/hkm665/ADGI-1.0/actions/runs/52957894163) completed all 16 jobs. For the FP32 16K / 512-position comparison, Dense, position-chunked, streaming-1024, and streaming-4096 reported identical SHA-256 fingerprints for hidden states, output weights, and targets. Their final losses differed by less than 4e-6:

| Path | Tile | Median step | Process RSS | Loss |
|---|---:|---:|---:|---:|
| Dense | — | 67.56 ms | 386.36 MiB | 31.263815 |
| Position-chunked | — | 88.57 ms | 317.25 MiB | 31.263816 |
| Streaming | 1024 | 63.10 ms | 314.07 MiB | 31.263817 |
| Streaming | 4096 | 59.21 ms | 313.95 MiB | 31.263819 |

This confirms exact input pairing and suggests streaming can retain a process-RSS reduction of about 18.7% versus dense while being faster in this particular CPU run. However, the same run's timings differ substantially from the earlier serial screen (e.g. dense 67.6 ms here versus 77.3 ms earlier; position-chunked 88.6 ms here versus 42.5 ms earlier), demonstrating host/run variability. Treat the table as one-run exploratory data, not a speedup claim. The BF16 / 4K matched-input pair also showed dense 4.55 ms / 298.05 MiB versus streaming-512 33.99 ms / 312.13 MiB and streaming-2048 11.72 ms / 315.51 MiB: the current Python online reduction is not competitive for this CPU BF16 case.

The three-seed serial workflow file now contains 12 matrix jobs (three seeds, varied order), but the first push-triggered run [52957894158](https://github.com/hkm665/ADGI-1.0/actions/runs/52957894158) was created before the workflow matrix edit landed and therefore contains only the original four seed-1729 jobs. A fresh run is being triggered against the corrected workflow revision; do not mistake the four-job run for the planned three-seed replication.


### Output-layer memory ledger: persistent state versus logits

The cloud ledger [run 52958119180](https://github.com/hkm665/ADGI-1.0/actions/runs/52958119180) completed successfully for a representative configuration: V=16,384, D=4,096, N=8,192, position chunk=32, vocabulary tile=1,024. The byte accounting gives the following scale (MiB, binary):

| Component | FP32 master + BF16 activations | Direct BF16 parameters |
|---|---:|---:|
| Output weights | 256 | 128 |
| Returned output-weight gradient | 256 | 128 |
| Two AdamW moments (assumed same dtype as params) | 512 | 256 |
| Weight + gradient + AdamW moments | **1,024** | **512** |
| Dense BF16 logits lower bound | 256 | 256 |
| Position-chunk BF16 logits bound | 1 | 1 |
| Streaming tile BF16 logits bound | 0.0625 | 0.0625 |
| FP32 vocabulary-tile weight-gradient accumulator | 16 | 16 |
| FP32 hidden-gradient accumulator | 128 | 128 |

This exposes an important ceiling: at this shape, switching from dense logits to streaming tiles reduces the logits intermediate from a theoretical 256 MiB to 64 KiB, but the output weight, full returned weight gradient, and AdamW moments remain hundreds of MiB to roughly 1 GiB. The logits optimization is valuable when logits are the active bottleneck, but it cannot by itself solve output-layer parameter/optimizer-state memory. The rows above are separate/overlapping allocations, not a single additive peak; the ledger explicitly excludes Transformer activations, attention, allocator fragmentation, CUDA workspaces, and optimizer implementation details. These are analytical byte counts, not measured GPU peaks.

### Example storage arithmetic at a larger illustrative shape

For `V=16,384`, `D=4,096`, `N=8,192`, position chunk `C=32`, and vocabulary tile `T=1,024`:

| Component | FP32 master-weight regime | Direct BF16-parameter regime |
|---|---:|---:|
| Output parameter | 256 MiB | 128 MiB |
| Returned output gradient | 256 MiB | 128 MiB |
| Two AdamW moments (assuming parameter/state dtype match) | 512 MiB | 256 MiB |
| Parameter + gradient + AdamW moments | 1,024 MiB | 512 MiB |
| Full FP32 output-gradient accumulator | Same tensor as returned FP32 grad in the ordinary FP32 path | 256 MiB temporary before cast to BF16 grad |
| Streaming FP32 tile accumulator | 16 MiB tile, additional to returned FP32 gradient | 16 MiB tile, additional to returned BF16 gradient |
| Saved BF16 hidden states | 64 MiB | 64 MiB |
| FP32 hidden-gradient accumulator | 128 MiB | 128 MiB |
| Dense BF16 logits lower bound | 256 MiB | 256 MiB |
| Position-chunk BF16 logits bound | 1 MiB | 1 MiB |
| Streaming BF16 tile logits bound | 0.0625 MiB | 0.0625 MiB |

This arithmetic highlights why the optimization decision differs by precision regime. For FP32 master weights, the ordinary full FP32 accumulator is also the returned gradient, so streaming does not remove that 256 MiB gradient tensor and may add a temporary tile. For direct BF16 parameters, the current position-chunked path needs a full FP32 accumulator and then a BF16 returned gradient; the streaming path instead holds the BF16 returned gradient plus one FP32 tile. At this illustrative shape, that changes the output-weight-gradient portion from roughly 384 MiB (256+128) to roughly 144 MiB (128+16), a theoretical reduction of 240 MiB during that backward phase.

These are tensor-size estimates, not measured peaks. They assume AdamW moments have the same dtype as the parameters in the direct-BF16 case; actual optimizer implementations and master-weight policies must be inspected. The estimate also does not imply that the full 16K×4096×8192 training step fits on a particular GPU. The important next test is a real CUDA run on a supported GPU, measuring allocated and reserved peaks and verifying optimizer-step parity for the intended precision regime.

The analytic ledger workflow [run 52958244158](https://github.com/hkm665/ADGI-1.0/actions/runs/52958244158) completed successfully and published both JSON cases. Its computed output-layer parameter + returned-gradient + two AdamW moments total is 1,024 MiB for the FP32-master regime and 512 MiB for the direct-BF16 regime at the illustrative dimensions. The detailed component values match the arithmetic above (including the 256 MiB full FP32 temporary for direct-BF16 position-chunked gradients and 16 MiB streaming tile). These remain analytic byte counts, not observed peak memory.

A second serial 16K run [52957894158](https://github.com/hkm665/ADGI-1.0/actions/runs/52957894158) completed. It again measured dense RSS around 386 MiB and position-chunked / streaming RSS around 314–317 MiB, with only a few MiB separating the two chunked paths. Step times varied from the earlier serial run, further supporting the conclusion that CPU timing is noisy; no streaming speed advantage is claimed.

### Expanded low-precision correctness gate

The streaming equivalence workflow [run 52958436304](https://github.com/hkm665/ADGI-1.0/actions/runs/52958436304) passed with 33 tests. Two additional cases were added: (1) tied input/output embeddings in BF16 and FP16, verifying the input-embedding and output-projection gradient paths accumulate correctly; and (2) three direct-BF16 AdamW updates comparing dense and streaming paths, checking finite parameters and parameter parity after every update. This closes two gaps in the earlier streaming test set. It remains CPU-only; FP16 optimizer-step parity is still not claimed.


### Three-seed serial replication: first seed completed

The corrected 12-job serial matrix [run 52958203535](https://github.com/hkm665/ADGI-1.0/actions/runs/52958203535) is now executing with `max-parallel: 1`. The four seed-1729 paths have completed; the other eight jobs for seeds 2718 and 31415 remain queued at the latest check.

For seed 1729, all four paths emitted identical SHA-256 fingerprints for hidden states, weights, and targets. Results:

| Path | Tile | Median step | Process RSS | Final loss |
|---|---:|---:|---:|---:|
| Dense | — | 86.57 ms | 386.34 MiB | 31.263813 |
| Position-chunked | — | 70.69 ms | 317.14 MiB | 31.263817 |
| Streaming | 1024 | 64.18 ms | 314.14 MiB | 31.263817 |
| Streaming | 4096 | 84.31 ms | 314.11 MiB | 31.263819 |

This seed's streaming-1024 result is faster than both other paths, but streaming-4096 is slower than position-chunked. It differs materially from the earlier 16K screen, where streaming-4096 was fastest. That is exactly why the two remaining seeds and identical input fingerprints are required before choosing a default. No speed winner is declared.

### Broader CPU screen interpretation

The completed 16-job screen [run 52958203554](https://github.com/hkm665/ADGI-1.0/actions/runs/52958203554) confirms matched input hashes within each comparable group and dense/streaming loss agreement at printed precision. At 4K FP32, dense took 3.60 ms / 314.65 MiB, position-chunked 7.22 ms / 295.11 MiB, and streaming-2048 9.96 ms / 293.73 MiB. At 8K FP32, dense took 11.51 ms / 340.14 MiB, position-chunked 12.50 ms / 302.84 MiB, and streaming-512/2048 took 21.78/23.45 ms with about 296.4 MiB RSS. These short per-case results show the expected RSS reduction, but not a stable speed benefit.

At 4K BF16, matched-input dense took 9.11 ms / 310.11 MiB, position-chunked 5.28 ms / 307.57 MiB, and streaming-512/2048 took 20.37/12.71 ms with 299.86/315.41 MiB. Streaming is slower and does not consistently lower process RSS in this low-precision CPU workload. This is another reason not to promote the current Python-loop implementation as a universal path.

### Completed expanded streaming benchmark matrix

The expanded CPU benchmark [run 52958203554](https://github.com/hkm665/ADGI-1.0/actions/runs/52958203554) completed all 16 jobs. At the largest shared FP32 shape (16K vocab, 512 positions, width 64), the measured results were:

| Path | Median step | Peak process RSS | Loss |
|---|---:|---:|---:|
| Dense | 91.21 ms | 386.3 MiB | 31.263813 |
| Position-chunked | 73.25 ms | 317.1 MiB | 31.263817 |
| Streaming tile 1024 | 128.68 ms | 314.3 MiB | 31.263817 |
| Streaming tile 4096 | 72.31 ms | 314.1 MiB | 31.263819 |

This parallel matrix again shows streaming RSS only about 3 MiB below position chunking at this shape, while the timing varies substantially by tile size and run. It does not justify replacing position chunking. Smaller-shape FP32 and BF16 rows also completed, but are synthetic CPU measurements and must not be interpreted as GPU AMP results or representative training throughput.

The ledger now has four dedicated unit tests for direct-BF16 accounting, FP32-master accounting, tile-size clamping, and invalid inputs. The workflow runs these tests before publishing the JSON cases.

The latest streaming equivalence workflow [run 52958879508](https://github.com/hkm665/ADGI-1.0/actions/runs/52958879508) passed all 34 tests. The new regression verifies that a non-unit upstream loss gradient is propagated correctly and that a fully ignored position chunk contributes zero gradient while other chunks contain valid labels. The output-layer ledger workflow [run 52958822914](https://github.com/hkm665/ADGI-1.0/actions/runs/52958822914) also passed its four arithmetic/validation unit tests and generated both JSON artifacts.


### Completed three-seed 16K serial comparison

The corrected serial workflow [run 52958203535](https://github.com/hkm665/ADGI-1.0/actions/runs/52958203535) has now completed all 12/12 jobs successfully. It compares dense, position-chunked, streaming-vocabulary tile 1024, and streaming-vocabulary tile 4096 at FP32, vocab 16384, 512 positions, width 64, position chunk 32; each job used five warmups and seven measured steps.

For each seed, the hidden, weight, and target SHA-256 fingerprints match exactly across all four methods. Thus the per-seed comparisons use byte-identical inputs. Losses agree within the expected floating-point accumulation differences (maximum observed difference about 5.7e-6).

| Seed | Dense ms | Position-chunked ms | Streaming 1024 ms | Streaming 4096 ms |
|---:|---:|---:|---:|---:|
| 1729 | 86.57 | 70.69 | 64.18 | 84.31 |
| 2718 | 68.11 | 41.87 | 98.48 | 44.20 |
| 31415 | 55.16 | 40.92 | 56.67 | 48.49 |
| Median | 68.11 | 41.87 | 64.18 | 48.49 |

Median process RSS across the three seeds was 386.34 MiB dense, 317.29 MiB position-chunked, 314.14 MiB streaming-1024, and 314.04 MiB streaming-4096. Relative to dense, the median RSS reductions are approximately 17.9%, 18.7%, and 18.7%, respectively.

Paired per-seed step-time ratios versus dense:
- Position-chunked: 0.817, 0.615, 0.742; median ratio 0.742.
- Streaming-1024: 0.741, 1.446, 1.027; median ratio 1.027.
- Streaming-4096: 0.974, 0.649, 0.879; median ratio 0.879.

Interpretation is deliberately limited: on this CPU-only synthetic workload, position-chunked was faster than dense for all three seeds and had lower process RSS. Streaming-4096 was faster than dense in two seeds but slower in one; streaming-1024 had highly variable timing and no median speed advantage. The RSS difference between the two streaming tile sizes is negligible. Therefore, retain position-chunking as the better-supported CPU reference path; keep vocabulary streaming as an experimental memory strategy, not a default or claimed speed optimization.

The benchmark measures forward+backward loss computation and gradient materialization in isolated CPU processes. It does not include optimizer updates, Transformer layers, CUDA memory, or realistic corpus distributions. The seven-repeat median is more informative than the earlier screen, but three seeds on one CI CPU class are still not a hardware-general performance result. No GPU speed or peak-memory claim follows from it.

### Experimental tile-wise AdamW update

Added `adgi/tiled_adamw.py` with a deliberately narrow `TiledAdamW` research optimizer. It applies decoupled weight decay, first/second moment updates, bias correction, denominator construction, and parameter update to flattened parameter slices of at most `tile_size` elements. The implementation keeps the moment tensors in full-sized state buffers but bounds its explicit elementwise arithmetic temporary (notably the square-root/denominator tensor) to one tile.

For a parameter element (i), the update follows ordinary AdamW:
`m_i = beta1*m_i + (1-beta1)*g_i`,
`v_i = beta2*v_i + (1-beta2)*g_i*g_i`,
`p_i = p_i*(1-lr*weight_decay) - (lr/(1-beta1^t))*m_i/(sqrt(v_i)/sqrt(1-beta2^t)+eps)`.
The same scalar step and bias corrections are used for every tile of a parameter. The order of operations follows the usual non-fused AdamW sequence; floating-point backend differences still need measured tolerance.

Important scope limits: this does not reduce the persistent `[V,D]` first/second moment tensors, the full parameter, or the full gradient. It only bounds additional update temporaries. It is not a universal drop-in replacement: sparse gradients, closures, AMSGrad, foreach/fused/capturable modes, differentiable steps, and non-contiguous parameters/gradients are rejected or unsupported. The state step is stored as a Python integer, so checkpoint compatibility with stock AdamW is not promised. Direct FP16 optimizer parity is not included because the earlier direct-FP16 AdamW tests exposed epsilon/state underflow behavior; BF16 uses a safe explicit epsilon in its parity gate.

The cloud equivalence workflow now includes `tests/test_tiled_adamw.py`, which compares five consecutive updates and both moment tensors against PyTorch AdamW for FP32 and direct BF16 across tile sizes that include single-element, partial-tail, and larger-than-parameter cases. These tests establish only CPU functional parity. No GPU memory or throughput claim is made until a CUDA benchmark is available.

This distinction guides the next decision: if the target bottleneck is persistent AdamW state, tile-wise arithmetic alone cannot solve it. State offload, lower-precision state, or optimizer-state sharding would be separate research directions and each changes transfer costs, numerical behavior, or distributed requirements.


### Ledger review correction: simultaneous backward tile buffers

A source-level review of `adgi/streaming_vocab_cross_entropy.py` found that the earlier ledger listed the streaming logits tile but did not separately account for the probability tile that is live alongside it in backward. The backward path computes widened tile logits, exponentiates them into probabilities, then uses both for hidden- and weight-gradient products. The ledger now reports the combined FP32/FP64 logits-plus-probabilities footprint, and separately reports a possible low-precision projection tile during widening. Tests cover BF16 activation/FP32 accumulation and FP32 activation/accumulation.

This is an accounting refinement, not a change to the loss implementation. It makes clear that the streaming tile's backward working set is larger than one `[position_chunk, vocab_tile]` tensor. The update and its four arithmetic/validation tests are running in [ledger workflow 52959550075](https://github.com/hkm665/ADGI-1.0/actions/runs/52959550075); do not treat it as passed until the run completes.

The output-layer ledger now also reports the explicit denominator-tile temporary for `TiledAdamW`. With the default 65,536-element tile, that one tensor is 256 KiB for FP32 state or 128 KiB for BF16 state (assuming the tile does not exceed the parameter size). This is only a bound on the explicit temporary in this implementation. It does not include possible backend workspaces, and it does not establish savings versus PyTorch's foreach or fused AdamW kernels. The ledger unit test now checks this tile arithmetic.


The corrected ledger implementation and tests passed in [workflow 52959628263](https://github.com/hkm665/ADGI-1.0/actions/runs/52959628263), including all four arithmetic/validation tests and generation of the FP32-master and direct-BF16 artifacts. One initial test expectation incorrectly assumed that FP32 master parameters implied FP32 activation projection; the actual case intentionally uses BF16 activations, so the expected low-precision projection tile was corrected and the complete workflow rerun passed.

For the representative `N=8192, V=16384, D=4096, position_chunk=32, vocab_tile=1024` case with BF16 activations and FP32 accumulation, the streaming backward logits-plus-probabilities working set is 0.25 MiB; the possible BF16 projection tile during widening is another 0.0625 MiB. These are transient tile allocations, small beside the 128 MiB hidden-gradient accumulator and 16 MiB FP32 weight-gradient tile accumulator. The correction does not change the earlier persistent-state conclusion: weights, returned full weight gradients, and AdamW moments dominate the output-layer budget.

### Tiled AdamW and updated memory-ledger verification

The cloud equivalence workflow [run 52959444675](https://github.com/hkm665/ADGI-1.0/actions/runs/52959444675) passed all 38 tests, including the new tiled AdamW implementation against stock PyTorch AdamW: five update steps, FP32 and direct BF16 parameters, multiple tile sizes, and comparisons of parameters plus both moment tensors. This is CPU functional parity only. It does not establish lower peak memory or speed on CUDA.

The updated ledger workflow [run 52959739150](https://github.com/hkm665/ADGI-1.0/actions/runs/52959739150) passed all four tests and printed the expected analytic tile sizes: 262,144 bytes (0.25 MiB) for FP32 optimizer state and 131,072 bytes (0.125 MiB) for BF16 state at a 65,536-element tile. The first test attempt used a test tensor smaller than the default tile and correctly exposed the ledger's tile-size clamping; the test was corrected to supply an explicit 24-element tile. No implementation defect was found in that first failure.

Current decision: keep TiledAdamW isolated as a research prototype. It bounds explicit update temporaries, but does not reduce the full parameter, gradient, or two persistent moment tensors. A CUDA comparison against both standard and fused/foreach AdamW is required before making any memory-efficiency claim.


### Optimizer update boundary and TiledAdamW hardening

Review of `adgi/native_training.py` confirms the current training loop performs full-model gradient accumulation, token-count normalization, global norm clipping, then `optimizer.step()`. The training entry point also validates that the supplied optimizer is a `torch.optim.AdamW` instance. Consequently, the isolated `TiledAdamW` prototype is not accepted by the native trainer and has not been integrated.

The model supports tied token embeddings: when `config.tie_embeddings` is enabled, `lm_head.weight` is the exact same Parameter object as `token_embedding.weight`. This is a hard constraint on any future output-head-specific optimizer: it must combine the output projection gradient with all input-embedding lookup contributions before applying one update. Updating vocabulary rows from the output path alone would be incorrect.

Global gradient clipping is another constraint. A correct tile-streamed optimizer cannot independently clip each tile; it must use the global norm across all trainable parameters. A viable fused design would need either a first pass to compute the global squared norm followed by a second/recomputed pass for clipped updates, or an equivalent exact global-norm protocol. Gradient accumulation across microbatches must also be preserved.

The present TiledAdamW remains a narrower optimization: it consumes a full gradient and keeps full first/second moment tensors, while bounding its explicit elementwise denominator temporary by `tile_size`. This can reduce optimizer-step scratch space, but cannot remove the dominant full-gradient or moment allocations. No integration or training behavior was changed.

I hardened the isolated optimizer's constructor to reject non-finite learning rate/epsilon/weight decay/betas and boolean tile sizes. Added tests exercise its optimizer-state checkpoint save/load and resume across a tile-size change, comparing the resumed path against uninterrupted stock AdamW. The updated CPU equivalence workflow is [run 52960027366](https://github.com/hkm665/ADGI-1.0/actions/runs/52960027366); its result is pending at the time of this note.


The first post-hardening run [52960027366](https://github.com/hkm665/ADGI-1.0/actions/runs/52960027366) passed 39 tests, including optimizer state-dict resume. The final run after adding constructor validation [52960055476](https://github.com/hkm665/ADGI-1.0/actions/runs/52960055476) passed all 40 tests. The added cases reject NaN/Inf hyperparameters and boolean tile sizes; the resume test saves state after two updates, restores into an optimizer using a different tile size, and matches three further uninterrupted stock-AdamW updates, including both moment tensors.

This establishes CPU correctness for the supported isolated subset, not memory or speed improvement on GPU. The native trainer still requires stock AdamW and still accumulates/clips complete model gradients. TiledAdamW remains unintegrated.


### Test-discovery correction: duplicate checkpoint-resume test name

A source review of `tests/test_tiled_adamw.py` found two class methods with the identical name `test_state_dict_resume_matches_uninterrupted_adamw`. In Python, the later class-body definition shadows the earlier one, so the earlier three-update resume scenario was not collected by unittest even though the file contained its code. Renamed the earlier method to `test_state_dict_resume_matches_uninterrupted_adamw_after_three_updates`, preserving both scenarios as independently discoverable tests. This is a test-coverage correction only; optimizer implementation is unchanged. The fix is commit `6cd21ebe3e36767d39a02703c4275995d8334f92`. Cloud equivalence workflow [run 52960323550](https://github.com/hkm665/ADGI-1.0/actions/runs/52960323550) was triggered by the test-file change and is pending verification at the time of this note.



### Optimizer-state precision audit and next experiment boundary

A closer audit of `adgi/tiled_adamw.py` narrows what the existing BF16 test actually proves. The optimizer initializes both `exp_avg` and `exp_avg_sq` with `torch.zeros_like(parameter)`, so direct-BF16 parameters also use BF16 moment state and BF16 in-place moment arithmetic. The parity test compares this path with stock PyTorch AdamW using direct-BF16 parameters; it does not compare against FP32 master parameters or FP32 moment state. Therefore it establishes compatibility with that specific low-precision regime, not that BF16 moment compression preserves an FP32 training trajectory.

This distinction matters because the native pretraining path uses FP32 master parameters with BF16 autocast activations in its validated AMP regime. Reducing the optimizer state there requires an explicit state-dtype policy, not simply casting the parameter or reusing the direct-BF16 test. The next isolated experiment should separate three regimes: (A) FP32 parameters + FP32 moments as reference; (B) FP32 parameters + BF16-stored moments, with moment updates and denominator arithmetic widened to FP32 and a defined cast-back policy; (C) BF16 parameters + BF16 moments as a separate low-precision baseline. Compare per-step parameters, both moments, update norms, cosine similarity, relative error, and long-run finite/underflow behavior over identical gradient sequences, including small-gradient and sparse-row-like cases.

Memory arithmetic: two moment tensors cost 8 bytes/parameter in FP32 and 4 bytes/parameter in BF16, a theoretical 50% reduction in moment storage. This does not halve total optimizer memory: parameters and gradients remain, and widening/temporary buffers can reduce the realized peak saving. Any implementation must also preserve the native trainer's full-model gradient accumulation and global norm clipping before optimizer update, and tied input/output embeddings must receive their combined gradient before one parameter update. No optimizer code or trainer integration was changed in this audit.

The current research conclusion is deliberately limited: TiledAdamW bounds explicit update scratch but retains full-sized moments; its direct-BF16 parity test does not validate compressed moments for the FP32-master AMP regime. Implement a separate opt-in state-dtype prototype only after this three-regime comparison is specified and tested. Formal training remains out of scope.


### Opt-in BF16 optimizer moments with FP32 parameters: first implementation

Added an opt-in `state_dtype` policy to the isolated `TiledAdamW` prototype. The default remains unchanged (`state_dtype=None`, moments follow parameter dtype). For FP32 parameters with BF16 moment storage, each tile widens the stored first/second moments to FP32, performs moment updates and denominator arithmetic in FP32, applies the update to FP32 parameters, then rounds the updated moments back to BF16. The extra widened working tensors are bounded by `tile_size`; the persistent moment tensors are half the bytes of FP32 moments. This is a quantized-state optimizer and is not expected to be bitwise or trajectory-equivalent to full FP32 AdamW.

Added tests for 100 identical gradient steps comparing FP32-master/BF16-moment parameters and moments against stock FP32 AdamW, explicit FP32 state parity with the unchanged default, and rejection of non-floating state dtypes. These are functional CPU checks only. The comparison tolerances are initial screening thresholds, not a claim that the compressed-state path is acceptable for pretraining. Further stress tests must include long runs, very small/large gradients, weight decay, checkpoint restore, and representative Transformer parameter distributions. A measured memory benchmark must include parameter, gradient, moment, and per-tile widening buffers; the 50% reduction applies only to the two persistent moment tensors.

Implementation commit: `46e9435c4fc5657d536cf889ba570f3465857bf7`. Test commit: `7e1ea5828acfdfc5815da89f28e9a6a32a5aae77`. The change remains isolated; no native trainer integration and no formal training.


A checkpoint-specific issue was found during this implementation: the generic PyTorch optimizer state loader can cast floating optimizer state to the parameter dtype. For FP32 parameters with BF16 moments, that would silently expand restored moments back to FP32 and erase the intended storage saving. `TiledAdamW.load_state_dict` now reapplies the configured moment dtype after the generic restore. A regression test verifies BF16 moment dtypes survive checkpoint restore and that four subsequent updates are bitwise identical between uninterrupted and resumed compressed-state runs. Cloud CI for this regression is tracked by the latest push-triggered equivalence workflow; do not treat it as passed until the workflow completes.


### Mixed moment dtype scope guard and gradient-scale stress characterization

A source audit found that the first `state_dtype` implementation accepted combinations it did not implement correctly (for example FP64 parameters with BF16 moments, or BF16 parameters with FP32 moments). The optimizer now rejects mismatched state/parameter dtypes except the deliberately implemented FP32-parameter + FP16/BF16-moment mode. Matching dtypes and the unchanged default remain supported. Regression tests assert unsupported combinations fail before optimizer state is allocated.

Added a 200-step deterministic gradient-scale characterization for magnitudes 1, 1e-3, 1e-6, and 1e-9. It records parameter maximum absolute deviation, first/second-moment relative L2 deviation, and zero counts against FP32 AdamW. These are diagnostic measurements rather than a parity gate: the experiment is intended to expose precision sensitivity, not to force quantized state to imitate FP32 exactly. Await the cloud workflow logs before recording measured values. The implementation remains opt-in and unintegrated with the native trainer.


Cloud validation for the gradient-scale characterization completed successfully in workflow run `52961278808` (57 tests passed; compile step passed). The 200-step CPU synthetic measurements were:

| Gradient scale | Parameter max abs deviation | First-moment relative L2 | Second-moment relative L2 | BF16 first/second moment zeros |
|---:|---:|---:|---:|---:|
| 1 | 5.73e-4 | 0.5175% | 1.3017% | 0 / 0 |
| 1e-3 | 8.04e-4 | 0.3112% | 3.6113% | 0 / 0 |
| 1e-6 | 5.26e-4 | 0.0593% | 4.6241% | 0 / 0 |
| 1e-9 | 1.53e-5 | 0.4474% | 5.7498% | 0 / 0 |

Interpretation: this deterministic test did not observe BF16 moment values becoming exactly zero at these scales, but second-moment relative error rose to about 5.75% at 1e-9. Parameter max-absolute deviation remained below 8.1e-4 in this setup. This is not a general stability guarantee: the experiment uses a fixed synthetic gradient pattern, one CPU environment, 200 updates, no Transformer training, and no CUDA. It supports further characterization only; it does not establish that BF16 optimizer state is safe for pretraining.

The cloud run URL is `https://github.com/hkm665/ADGI-1.0/actions/runs/52961278808`. No native trainer integration or formal training was performed.


### FP16-versus-BF16 moment storage comparison queued

The optimizer already supports FP16 or BF16 moment storage with FP32 parameters under the same widened-arithmetic policy. Added a paired 200-step gradient-scale test for both dtypes at scales 1, 1e-3, 1e-6, and 1e-9. It records zero-valued first/second moment elements and exact persistent moment bytes. This comparison is important because FP16 offers more significand precision but a narrower exponent range, while BF16 trades significand precision for FP32-like exponent range. Await cloud CI before drawing a conclusion. The comparison remains synthetic and does not imply a training recommendation.


### FP16 versus BF16 cloud comparison results

Cloud equivalence workflow `52961454047` completed successfully: compile passed and all 58 tests passed. In the 200-step deterministic gradient-scale test, the exact zero counts (out of 128 elements per moment tensor) were:

| Gradient scale | FP16 first-moment zeros | FP16 second-moment zeros | BF16 first-moment zeros | BF16 second-moment zeros |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | 0 |
| 1e-3 | 0 | 128 | 0 | 0 |
| 1e-6 | 0 | 128 | 0 | 0 |
| 1e-9 | 128 | 128 | 0 | 0 |

Both FP16 and BF16 moment tensors use exactly 256 bytes each for this 128-element test (2 bytes/element). The difference is numerical range, not storage size. Under this gradient pattern, FP16's second-moment values underflowed completely at scales 1e-3 and 1e-6, and both moments underflowed at 1e-9. BF16 did not produce exact zeros in these cases, but the earlier FP32-reference comparison measured second-moment relative L2 deviations up to 5.75%. Neither low-precision format is thereby validated for pretraining; BF16's exponent range is materially more robust in this test, while its quantization error remains real.

Workflow: `https://github.com/hkm665/ADGI-1.0/actions/runs/52961454047`. All results are CPU synthetic diagnostics with fixed gradient patterns, 200 steps, and no Transformer training or CUDA. The appropriate conclusion is narrow: do not use FP16 moment storage for the tested low-gradient regime; BF16 is the stronger candidate for further stress testing, not yet a default. No native trainer integration or formal training was performed.


### Long-run BF16 moment stress test added

Added a 5,000-step CPU comparison against FP32 AdamW using 512 FP32 master parameters. Per-element gradient magnitudes span eight orders of magnitude (1e-8 through 1), gradients are deterministically sparsified to emulate intermittent feature/row activity, and periodic low-gradient bursts are included. The test records first/second-moment relative L2 error, cosine similarity, maximum absolute error, and parameter-update cosine. It asserts finite values but deliberately does not impose arbitrary FP32 trajectory-parity thresholds on quantized state. This is a stronger synthetic stress test than the prior 200-step fixed-scale sweep, but it still does not replace real Transformer gradient traces or CUDA validation. Await cloud CI before interpreting measured errors.


The 5,000-step stress workflow completed successfully in cloud run `52961666934`: compilation passed and all 59 tests passed. The mixed-scale/sparsified BF16-state diagnostics were:
- First moment: relative L2 error 0.4124%, cosine 0.99999189, max absolute error 0.0013535.
- Second moment: relative L2 error 78.0691%, cosine 0.99775743, max absolute error 0.642559.
- Parameters: maximum absolute difference from FP32 reference 0.00781181; update-vector cosine 0.99567169.

This is an important caution. The first moment remained close in this synthetic run, but the second-moment relative L2 error became large after 5,000 updates over an eight-order gradient range. Its high cosine indicates broadly similar direction, not close elementwise magnitude. The parameter update direction also remained similar but was not identical. Therefore BF16 moment storage is not yet qualified for training: the test shows finite values under this one schedule, while also exposing substantial second-moment drift. The result does not establish whether the same drift occurs on real ADGI Transformer gradients. No training integration was performed.

Workflow: `https://github.com/hkm665/ADGI-1.0/actions/runs/52961666934`.


### 5,000-step error localization: scale bins

The scale-binned cloud run `52961840478` passed compilation and all 60 tests. It found no exact zero values in either stored BF16 moment tensor at the end of the run. However, second-moment relative L2 error was high in every gradient-scale bin, not just the smallest:
- gradient scale [1e-8, 1e-6): 81.93%;
- [1e-6, 1e-4): 81.46%;
- [1e-4, 1e-2): 78.76%;
- [1e-2, 1): 76.84%.

This rules against explaining the observed 78.07% aggregate second-moment error solely as underflow in the smallest-gradient features. The error appears broadly distributed across the tested scale groups. The test now records error trajectory snapshots at 100, 500, 1,000, 2,500 and 5,000 steps, so the next run can distinguish rapid quantization bias from gradual accumulation. These are synthetic CPU diagnostics; no real-model training conclusion follows.


### BF16 second-moment drift trajectory and compensation probe

The trajectory-instrumented cloud run `52961982925` passed compilation and all 61 tests. The BF16 second-moment relative L2 error grew monotonically at the recorded checkpoints:
- 100 steps: 1.476%;
- 500 steps: 6.636%;
- 1,000 steps: 14.326%;
- 2,500 steps: 39.927%;
- 5,000 steps: 78.069%.

This is evidence of progressive divergence under this synthetic schedule, rather than an error that appears only at the final measurement. It is consistent with repeated quantization of the persistent second-moment state; it does not by itself prove a particular mathematical accumulation mechanism.

Next, an isolated numerical probe has been added: compare the ordinary BF16 second-moment recurrence with an error-feedback variant that stores the discarded BF16 rounding residual in FP16. The extra residual costs 2 bytes per parameter for the second moment, so the two BF16 moments plus one FP16 residual consume 6 bytes/parameter versus 8 bytes for two FP32 moments (25% total moment-state reduction, not 50%). This probe does not modify TiledAdamW's production-like update path; it measures whether this compensation idea is numerically promising before considering implementation complexity. Await cloud CI before drawing a result.


### Error-feedback recurrence probe result

Cloud run `52962231752` passed compilation and all 62 tests. In the 5,000-step synthetic second-moment recurrence:
- plain BF16 storage: relative L2 error 80.5205%, cosine 0.99668658, max absolute error 0.665668;
- BF16 storage plus FP16 residual error feedback: relative L2 error 0.189066%, cosine 0.99999809, max absolute error 0.00190324.

For this recurrence, residual feedback reduced relative L2 error by roughly 426 times. Persistent storage for the compared second-moment state is 2 bytes/element for plain BF16 and 4 bytes/element for BF16+FP16 residual. In the full two-moment configuration, retaining BF16 first moment, BF16 second moment, and one FP16 second-moment residual costs 6 bytes/parameter versus 8 bytes for two FP32 moments: a theoretical 25% reduction in moment-state bytes.

This is a promising numerical result, but it is not yet an optimizer result. The probe isolates the second-moment recurrence and does not apply parameter updates, bias correction, epsilon, weight decay, or coupled first-moment error. The next validation step is to put residual feedback into an isolated optimizer variant and compare complete parameter trajectories and both moments against FP32 AdamW under the same 5,000-step mixed-scale/sparse schedule, including checkpoint save/restore. Do not change the existing TiledAdamW default or connect this variant to the native trainer.


### Isolated optimizer implementation with second-moment error feedback

Based on the recurrence probe, an opt-in `second_moment_error_feedback=True` mode has now been added to `TiledAdamW`. It is restricted to FP32 parameters with BF16 moment storage. The second-moment update reconstructs the prior state from BF16 storage plus an FP16 residual, performs the recurrence in FP32, stores the rounded BF16 value, and saves the rounding residual in FP16. The default path is unchanged; no native trainer integration was made.

The new cloud tests compare ordinary BF16 state, BF16+FP16 residual state, and stock FP32 AdamW for 5,000 identical mixed-scale/sparse-gradient updates, and test checkpoint restoration of the residual followed by exact continuation. The integrated test reports both second-moment error and parameter deviation. This is the first test of the compensation mechanism inside the optimizer update rather than only the isolated recurrence. Await workflow `52962552028` before treating the implementation as validated.


The first integrated run `52962552028` compiled successfully and exercised the 5,000-step optimizer comparison. It printed:
- plain BF16 second-moment relative L2 error: 80.0809%;
- BF16+FP16 residual second-moment relative L2 error: 0.002581% (2.581e-5);
- compensated parameter maximum absolute deviation from FP32 AdamW: 0.00820055.

The run was marked failed because the earlier standalone recurrence test helper did not return its computed metric after a new assertion was added; this was a test-harness defect, not a failure of the integrated optimizer comparison. The missing return has been fixed in commit `39e6f81a38d7c77315a33681b80afd63d72954a2`. The corrected full suite still needs a fresh cloud run before these measurements are treated as validated.


The corrected cloud run `52962701468` passed compilation and all 64 tests. It reproduced both the isolated recurrence probe and the integrated optimizer result:
- recurrence-only BF16 second-moment error: 80.5205%; with FP16 residual: 0.189066%;
- integrated optimizer plain BF16 second-moment error: 80.0809%;
- integrated optimizer BF16+FP16 residual second-moment error: 0.00258096%;
- integrated compensated parameter maximum absolute deviation from FP32 AdamW: 0.00820055.

The integrated second-moment result is strong evidence that the residual mechanism survives the full optimizer update loop under this deterministic synthetic schedule. It still does not prove pretraining suitability. The test has now been extended to report first-moment error and parameter-update cosine as well, because correcting the second moment alone does not guarantee that the overall parameter trajectory tracks FP32 closely. Await the next cloud run for those additional diagnostics. The prior failed run was due only to a missing return in the standalone test helper; the corrected run passed.


The follow-up cloud run `52962877292` passed all 64 tests with the expanded trajectory diagnostics:
- compensated second moment: relative L2 error 0.00258096%, cosine 0.99999994;
- first moment (still BF16 without residual compensation): relative L2 error 0.38369%, cosine 0.99999267;
- compensated parameter update vector: cosine 0.99421287 versus FP32 AdamW; parameter max absolute deviation 0.00820055.

This exposes the remaining gap: the second-moment state is now extremely close, but the full parameter-update direction is not equally close. The first moment remains quantized BF16 and is a plausible contributor, but the current measurements do not prove it is the sole cause. The next test will compare the plain-BF16 and compensated parameter trajectories side by side, rather than assuming that second-moment correction automatically yields FP32-like parameters.


The 65-test cloud run `52963062382` passed. It showed that the parameter-update cosine for ordinary BF16 state was 0.99474680, while second-moment error feedback was 0.99421287; both had the same reported maximum parameter deviation (0.00820055). Thus the large second-moment state error was dramatically reduced, but this did not improve the aggregate parameter-update cosine in this test. The BF16 first-moment state still had 0.38369% relative L2 error.

To avoid assuming which moment dominates parameter divergence, the next ablation adds first-moment residual feedback as a separate opt-in mode and compares first-only versus second-only feedback under the same 5,000-step schedule. Checkpoint tests now exercise restoration of both residual buffers. This remains an isolated numerical experiment; it does not change the default optimizer mode.


The first-versus-second residual ablation passed all 65 tests in cloud run `52963305366`. Under the same 5,000-step synthetic schedule:
- plain BF16 parameter-update cosine vs FP32: 0.99474680;
- second-moment residual feedback: 0.99421287;
- first-moment residual feedback: 0.99477023.

The first-moment-only variant is marginally closer by cosine than plain BF16 in this single run, while second-moment-only feedback is marginally lower. All three report the same maximum absolute parameter deviation to the shown precision (0.00820055). The second-moment feedback still makes its own state far more accurate, but this does not translate into an obvious parameter-trajectory improvement here. The first-moment cosine gain is very small and should not be treated as robust evidence yet. The next run adds direct first-moment residual reconstruction error and the parameter difference between first-moment feedback and plain BF16.


The expanded 65-test cloud run `52963436882` passed. First-moment residual feedback reconstructs the FP32 first-moment state with relative L2 error 1.06368e-6, versus 0.38369% for ordinary BF16 storage. Its 5,000-step parameter-update cosine was 0.99477023 versus 0.99474680 for plain BF16; the maximum elementwise parameter difference between these two low-precision variants was 0.000132866. This is a measurable but very small parameter-trajectory change in this single schedule. Second-moment feedback still does not show a corresponding parameter-cosine improvement.

A five-seed, 2,000-step screen has now been added to compare plain BF16, first-moment feedback, and second-moment feedback on identical per-seed gradient sequences. The intent is to test whether the tiny first-moment trajectory gain is repeatable across seeds, not to claim a statistically conclusive training result. Await cloud CI before interpreting the aggregate.


### Five-seed parameter-trajectory screen

Cloud run `52963550779` passed compilation and all 66 tests. Five seeds (1729, 2718, 31415, 42424, 65537), each with 2,000 identical mixed-scale/sparse-gradient updates, produced:

| Variant | Mean update cosine vs FP32 | Minimum cosine | Mean max parameter deviation |
|---|---:|---:|---:|
| Plain BF16 moments | 0.99904048 | 0.99888241 | 0.00204546 |
| First-moment BF16 + FP16 residual | 0.99904263 | 0.99888295 | 0.00203930 |
| Second-moment BF16 + FP16 residual | 0.99895823 | 0.99890101 | 0.00204546 |

First-moment residual feedback improved the mean cosine by only 0.00000215 and mean maximum parameter deviation by about 0.00000616 (roughly 0.30%) in this screen. The direction-cosine gain was not uniform across seeds. Second-moment feedback did not improve the aggregate parameter trajectory despite dramatically reducing second-moment state error. These are small synthetic-screen differences, not evidence of a meaningful training-quality gain.

Decision: keep FP32 moments as the reference/default; keep error-feedback modes opt-in research toggles only. Do not integrate them into native training or recommend them for pretraining yet. The next useful evidence would need to come from a representative Transformer training workload with real gradient distributions, validation loss/quality, and memory/throughput measurements on target hardware. Current CPU synthetic tests cannot answer those questions. Also note that enabling both residual buffers uses 8 bytes/parameter for two BF16 moments plus two FP16 residuals, equal to the 8 bytes of two FP32 moments, so it removes the moment-state memory advantage.


### Five-seed cumulative displacement magnitude diagnostic

The follow-up run `52963988793` passed compilation and all 66 tests. It extends the five-seed, 2,000-step screen with the **relative error in the norm of the cumulative parameter displacement** (final parameters minus initialization), measured against stock FP32 AdamW. This is not a per-step update-norm metric.

| Variant | Mean cumulative displacement cosine | Mean relative displacement-norm error | Maximum relative displacement-norm error |
|---|---:|---:|---:|
| Plain BF16 moments | 0.99904048 | 5.73837% | 6.05727% |
| First-moment BF16 + FP16 residual | 0.99904263 | 5.74118% | 6.06350% |
| Second-moment BF16 + FP16 residual | 0.99895823 | 4.02453% | 4.52823% |

Interpretation:
- All variants preserve a high cumulative displacement direction cosine, but their cumulative displacement magnitudes differ from FP32 by several percent.
- First-moment feedback does not improve the magnitude metric in this screen; its mean error is slightly higher than plain BF16.
- Second-moment feedback reduces cumulative displacement-norm error by about 1.71 percentage points versus plain BF16, while its mean direction cosine is lower. This is a magnitude/direction trade-off, not an unqualified improvement.
- These metrics describe the final 2,000-step displacement, not individual optimizer-step updates. Per-step update norm and direction diagnostics remain a separate possible experiment.

Decision remains unchanged: FP32 moments are the reference/default; low-precision and residual-feedback variants remain opt-in research only. This CPU synthetic workload does not establish validation-loss, language-quality, GPU-memory, or throughput behavior on a real Transformer training workload.


### Five-seed per-step update diagnostics

Cloud run `52964298257` passed compilation and all 66 tests. In the same five-seed × 2,000-step synthetic screen, each optimizer step was compared with stock FP32 AdamW using the same gradient. The reported per-step norm error is the mean (or maximum) across all 2,000 stepwise relative differences in update-vector norm; cosine is likewise summarized across individual steps.

| Variant | Mean per-step norm relative error | Maximum per-step norm relative error | Mean per-step cosine | Minimum per-step cosine |
|---|---:|---:|---:|---:|
| Plain BF16 moments | 5.99946% | 12.6345% | 0.99977404 | 0.99936998 |
| First-moment BF16 + FP16 residual | 5.99970% | 12.6547% | 0.99977732 | 0.99937445 |
| Second-moment BF16 + FP16 residual | 4.17611% | 9.86018% | 0.99925244 | 0.99727285 |

Interpretation:
- The per-step norm discrepancy is not negligible: about 6.0% on average for plain BF16, with a worst observed step of about 12.6%.
- First-moment residual feedback is effectively indistinguishable from plain BF16 on these aggregate per-step metrics; it does not justify its extra state/complexity here.
- Second-moment residual feedback reduces mean and maximum stepwise norm error, but its update direction is worse on average and its worst per-step cosine is notably lower. It therefore trades update magnitude fidelity against direction fidelity.
- Combined with the cumulative displacement diagnostics, the data does not identify one universally superior residual-feedback variant. These are synthetic CPU tests, not representative Transformer-gradient or language-quality validation.

Disposition: retain the variants only as isolated opt-in research implementations; keep FP32 moments as the reference/default. Do not integrate into native training. Next, close this numerical ablation and assess CPU-state offload separately; current GitHub Actions workflows inspected for this work run on `ubuntu-latest` with CPU-only PyTorch, so CUDA memory/throughput claims remain untested.
