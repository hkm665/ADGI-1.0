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
