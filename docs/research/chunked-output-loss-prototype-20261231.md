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
