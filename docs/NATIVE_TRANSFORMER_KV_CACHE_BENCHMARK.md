# Native Transformer KV-cache decode benchmark

Run from the repository root:

\`\`\`bash
PYTHONPATH=. python scripts/native_decode_benchmark.py --device auto --warmups 2 --repetitions 8 --output artifacts/native_decode_benchmark.json
\`\`\`

For a fast CI smoke run:

\`\`\`bash
PYTHONPATH=. python scripts/native_decode_benchmark.py --quick --output artifacts/native_decode_benchmark_smoke.json
\`\`\`

The benchmark compares greedy autoregressive decoding that recomputes the full
prefix on every step with prefill plus incremental KV-cache decoding. It runs
both without cognitive context and with a four-token typed cognitive prefix.
Every warmup and measured repetition asserts that both paths produce identical
greedy token sequences before reporting performance.

Reported metrics include full-context and cached tokens/second, per-step P50/P95,
KV prefill latency, and the raw K/V tensor payload size. The benchmark fixes the
seed, model shape, prompt length, generation length, batch size, and dtype
(default float32). CUDA is selected only when requested or available.

The quick CI run is a correctness/performance smoke test only. CI does not gate
on speedup because shared-runner timing is noisy. The full benchmark should be
run on the target deployment hardware and repeated there before making a
performance claim.

Limitations: random synthetic prompts, batch size one, fixed prompt length,
no padding/mixed-length batches, no context-window rollover, and no allocator
overhead in cache byte counts. It measures decode engineering behavior, not
language understanding or model quality.
