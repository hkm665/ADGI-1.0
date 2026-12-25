# ADGI model-output experiments — reproducible results

Date: 2026-12-20. Environment: PyTorch CPU, one thread for the reported microbenchmarks. These are isolated-prototype measurements, not repository CI or end-to-end model training.

## Correctness

Command: `python run_all.py`

- Tied factorized input/output: embedding lookup, materialized embedding, logits, and gradients agree in float64 — PASS.
- Hierarchical output: target log probability equals the selected entry in the complete distribution; total probability is 1; gradients are finite; ancestral samples are valid — PASS.
- Combined factorized hierarchical output: input embedding equivalence, target log-probability equivalence, full-distribution normalization, gradients against the dense reference, and ancestral sampling — PASS.
- Combined model maximum probability-normalization error in the test: `2.22e-16` (float64).

Tests use small synthetic vocabularies and do not test language understanding.

## Tied factorized input/output

Configuration: V=4096, D=1024, rank=64, groups=16.

- Full tied embedding matrix: 4,194,304 parameters.
- Factorized identities + group projections: 1,310,720 parameters.
- Parameter reduction: 68.75%.

Fresh single-thread CPU median measurements (ms; 5 warmups, 20 timed calls):

| Batch | Full materialized | Factorized grouped | Full / factorized |
|---:|---:|---:|---:|
| 1 | 0.8076 | 1.6564 | 0.488x |
| 8 | 3.0221 | 2.7848 | 1.085x |
| 32 | 6.5467 | 4.5823 | 1.429x |
| 128 | 12.9464 | 11.5451 | 1.121x |

Both paths materialize full vocabulary logits. The factorization reduces parameters but does not remove full-vocabulary output bandwidth/softmax cost; it is slower at batch 1 in this run.

## Standalone hierarchical output

Configuration: V=8192, D=512, groups=64. Fresh single-thread CPU medians (ms; 5 warmups, 15 timed calls):

| Batch | Dense full-distribution reference | Exact target-group NLL | Dense / target-only |
|---:|---:|---:|---:|
| 1 | 9.338 | 0.513 | 18.21x |
| 16 | 15.928 | 3.418 | 4.66x |
| 64 | 40.003 | 9.308 | 4.30x |
| 256 | 106.280 | 13.935 | 7.63x |

The paths do different amounts of work: training computes all group logits and only the target group's local softmax; the reference materializes all vocabulary probabilities. This is not a same-work benchmark or end-to-end training speedup.

## Combined tied-factorized hierarchical output

Configuration: V=8192, D=512, rank=64, groups=64.

- Dense tied reference including group router and biases: 4,235,328 parameters.
- Factorized hierarchical module: 2,662,464 parameters.
- Parameter reduction: 37.2%.

Fresh single-thread CPU medians (ms; 5 warmups, 21 timed calls):

| Batch | Dense full-distribution reference | Exact target-group NLL | Dense / target-only |
|---:|---:|---:|---:|
| 1 | 5.470 | 0.531 | 10.30x |
| 16 | 8.896 | 2.308 | 3.85x |
| 64 | 22.949 | 6.299 | 3.64x |
| 256 | 80.080 | 9.967 | 8.03x |

Again, the paths perform different amounts of work; this is a kernel microbenchmark, not end-to-end training speedup.

## Limitations

1. The combined design shares per-expression identity vectors and group projections between input embeddings and local output logits.
2. Parameter savings depend on V, D, rank, and group count. Too many groups or too large a rank can erase the benefit.
3. The benchmark uses modulo group assignment to isolate kernels; it does not demonstrate useful learned expression clusters.
4. No end-to-end Transformer training, validation perplexity, multilingual translation, compositional generalization, GPU benchmark, peak-memory profile, or generation-latency evaluation has been performed.
5. No compression claim is made; these experiments concern model-side representations and output computation, not the physical text codec.
6. No integration into ADGINativeTransformer, pretraining, or checkpoint lifecycle has been performed.

## Next acceptance gate

Compare the dense tied baseline and combined factorized hierarchical candidate on the same ADGI sequence corpus, Transformer body, optimizer, token budget, seeds, and validation splits. Evaluate validation NLL, training throughput, peak memory, and exact generation coverage. Compare random static, embedding-clustered static, and periodic reclustering. Do not select the architecture from these microbenchmarks alone.


## Current native-code integration status (2026-12-20)

The earlier limitation stating that no integration into
`ADGINativeTransformer`, pretraining, or checkpoint lifecycle exists is
historical and has been superseded by the native-code model path documented
in the fixed-width coding specification and experiment README. Native
Transformer, training, strict checkpoint, corpus-shard, and context-export
tests are now part of the targeted GitHub Actions workflow.

This does not establish large-scale training or language quality. No
representative multilingual held-out corpus run or same-budget comparison
against a conventional tokenizer baseline has been completed.

Do not conflate:
1. native ADGI model input sequence length (count of ADGI code units);
2. external serialization size (bytes, including framing and codebook
   metadata); and
3. conventional tokenizer token count.

The current repository research path has no declared conventional tokenizer
baseline. Any future comparison must name and pin the tokenizer version and
configuration, use identical raw-text documents, and report the three
metrics independently.
