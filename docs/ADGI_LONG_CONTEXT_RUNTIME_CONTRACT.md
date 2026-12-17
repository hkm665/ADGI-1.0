# ADGI long-context runtime and evidence contract

## Scope

This is the bounded-window runtime/evidence contract. The previous 614,400-byte (600 KiB) ceiling is retired as a product constraint. Raw input has a configurable 4 MiB safety guard; the authoritative model request budget is 128K tokens for first stable acceptance and 256K tokens as the formal design target, as defined in `ADGI_48L_600KB_CONTEXT_ARCHITECTURE.md`.

Where this adapter is used, it tokenizes the accepted source without loss, runs
bounded windows through the model's normal complete forward path, and retains
immutable source bytes with exact token/byte evidence spans.

It does **not** claim dense global attention across the complete input. Each
window uses the model's configured bounded context and resets local positions.
Cross-window reasoning and learned causal-memory retrieval are separate
capabilities and must be integrated and tested independently.

## Invariants

1. Raw byte ingress accepts only valid UTF-8 and enforces the limit before decoding;
   text ingress is encoded strictly. The limit is measured in UTF-8 bytes, not
   characters or tokens.
2. Tokenizer pieces must reconstruct the original byte sequence exactly.
3. Every token belongs to exactly one inference window; no truncation, omission,
   duplication, or cross-window byte gaps are permitted.
4. Each window is passed through the model's ordinary forward method. The
   canonical configuration must contain exactly 48 physical Transformer layers.
5. The original source bytes and SHA-256 are retained. Retrieved evidence is
   materialized from those bytes, not reconstructed from summaries. Aggregate
   retained source bytes have a configurable hard cap (default 10 × 600 KiB);
   new input is rejected rather than silently evicting source evidence.
6. Evidence byte ranges are half-open, contiguous, and checked against retained
   immutable source content.
7. Lexical retrieval is a baseline index only; it is not represented as semantic
   understanding or learned causal memory.

## Causal-memory integration

When a `CausalMemoryRuntime` module is supplied, the model must have
`enable_lcsi=True` and matching `d_model`, device, and dtype. Before each
window, the runtime embeds the current window as a retrieval query, retrieves
only memory entries whose timestamps precede the current window, and injects
retrieved values through the model's cognitive-state cross-attention path.
After the window, its final hidden states are summarized and written to the
explicit request/session memory state. Parent memory IDs are recorded on the
new memory entry and mapped back to immutable source evidence spans.

The runtime does not silently share memory between sessions. Session state is
currently in-process only; durable cross-process/session restart requires a
separate versioned checkpoint/store adapter and is not claimed here. The learned
memory evidence map is pruned to entries still present in the causal-memory
capacity; original raw source retention is governed independently by the
aggregate byte cap. The
retrieval module's presence proves integration, not semantic quality. Its
weights must be trained and evaluated against held-out evidence queries before
claiming useful learned retrieval.

## Optional raw-byte safety measurement (not the model context roadmap)

The real-model benchmark is `scripts/benchmark_long_context_runtime.py`. Run
each size in a fresh process so `ru_maxrss` is attributable to that size:

```bash
python scripts/benchmark_long_context_runtime.py --bytes 131072 --chunk-tokens 512 --device cpu --output artifacts/runtime-128k-byte-tokenizer.json
python scripts/benchmark_long_context_runtime.py --bytes 524288 --chunk-tokens 512 --device cpu --output artifacts/runtime-512kib-raw.json
python scripts/benchmark_long_context_runtime.py --bytes 1048576 --chunk-tokens 512 --device cpu --output artifacts/runtime-1mib-raw.json
```

For GPU measurement, use `--device cuda`; the report includes peak allocated
and reserved CUDA bytes. Optional `--causal-memory` measures the integrated
LCSI path, but its default memory weights are random initialization. That mode
is a wiring/compute measurement only and must not be used as evidence of useful
retrieval. The benchmark reports exact source hash, byte/token/window coverage,
per-process peak RSS, throughput, hardware/software identity and model shape.
Do not combine runs from different hardware profiles into one capacity claim.

## Bounded-runtime acceptance stages

- Unit: exact UTF-8 reconstruction, multibyte boundary handling, complete
  token/byte coverage, over-limit rejection, duplicate source rejection,
  multi-turn source retrieval, exact evidence re-materialization.
- Layer proof: forward hooks on every physical Transformer block verify each
  configured layer executes exactly once for every window; skipped layers fail closed.
- Memory integration: verify prior-turn causal retrieval is injected into the
  next turn, parent IDs are valid, and returned memory IDs resolve to exact raw
  evidence spans. Test session isolation and causal timestamp exclusion.
- Model integration: run with the actual 48-layer ADGI model and assert all 48
  blocks execute for every window. The runtime's forward hooks verify this per
  window rather than trusting a model-reported layer count.
- CI includes multi-megabyte ingress/coverage tests using deterministic
  48-layer test doubles; these verify byte/window accounting, not production
  memory or latency. The real 48-layer integration test separately exercises
  LCSI causal-memory conditioning on later windows.
- Optional byte-compatibility profiling (not a context-window milestone): run 128 KiB, 512 KiB, and 1 MiB raw inputs while recording
  peak RSS/VRAM, throughput, latency, window count, and source/evidence hashes.
- Reasoning: add learned causal-memory/query integration and evaluate retrieval
  against held-out long-context evidence questions. Lexical baseline is the
  control, not the final result.

## Explicit non-goals

This compatibility adapter does not define or establish the 128K/256K token context milestones, does not make bounded-window processing equivalent to dense global self-attention, does not claim semantic retrieval from lexical overlap, and does not claim multi-turn memory persistence across process restarts.
