# Three-level prefix-capacity hidden-window CPU benchmark

- Workflow run: `53240915283`
- Checked-out commit: `4a66bc4206578263da0cba8faf88805ed48c6de4`
- Runner: GitHub Actions `ubuntu-latest`, CPU-only PyTorch, Python 3.12
- Operator: `hidden_window_sparse_swiglu_residual`
- Shape: batch=2, sequence=32, representation width=128, FFN hidden width=256
- Warmup: 1; measured iterations: 2
- Correctness: output and all tested gradients compared against dense straight-through reference; all five window sizes passed.

| Hidden chunk size | Median forward+backward (ms) | Parity |
|---:|---:|---|
| 16 | 9.5646 | passed |
| 32 | 5.5435 | passed |
| 64 | 4.3281 | passed |
| 128 | 3.3944 | passed |
| 256 | 3.0669 | passed |

## Interpretation

For this small CPU workload, larger hidden chunks reduced Python/operator-loop overhead. The 256-wide chunk was fastest among the tested candidates, but it is not evidence that 256 is optimal on CUDA or at larger model sizes. The measurement excludes optimizer update, full Transformer layers, data loading, and end-to-end training throughput. It must not be presented as a GPU speedup.

The CPU run establishes dense-reference output/gradient parity and a baseline for subsequent scale tests. GPU memory/latency behavior remains unmeasured because this workflow uses a CPU runner.

## Next experiment

Extend the same parity-first benchmark to a larger shape (at least representation width 256 and FFN hidden width 1024), with chunk candidates spanning 32 through 1024. On an actual CUDA worker, repeat with CUDA synchronization and peak allocated/reserved memory, then benchmark the complete forward/backward/update path. Keep per-layer chunk tuning as a separate follow-up; the current native adapter tuner applies one shared chunk size to all layers.


## Larger-shape CPU scale check (CI run 53241192753)

- Shape: batch=2, sequence=16, representation width=256, FFN hidden width=1024
- Warmup: 1; measured iterations: 2
- Output and all tested gradients passed dense-reference parity for every candidate.

| Hidden chunk size | Median forward+backward (ms) | Parity |
|---:|---:|---|
| 32 | 12.7948 | passed |
| 64 | 8.4416 | passed |
| 128 | 5.8974 | passed |
| 256 | 4.7206 | passed |
| 512 | 4.3711 | passed |
| 1024 | 3.8866 | passed |

The larger CPU shape preserves the same direction: larger chunks reduce loop overhead in this measured range. The candidate range still does not establish a CUDA optimum; 1024 was the largest candidate, not a proven global optimum. This remains an operator microbenchmark rather than end-to-end Transformer training.
