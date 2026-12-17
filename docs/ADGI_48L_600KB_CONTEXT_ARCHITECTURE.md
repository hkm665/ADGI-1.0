# ADGI canonical 48-layer base model and 600 KiB runtime context

**Status:** canonical architecture profile plus bounded long-input runtime implementation. The full 614,400-byte production-checkpoint runtime benchmark remains a separate, not-yet-passed acceptance gate.

## Architecture decision

- Canonical ADGI base profile: **48 Transformer blocks**.
- 80-layer profile: optional research comparison only; not the default and not a release acceptance target.
- Generic small configurations remain available for fast unit tests and development.
- The 48-layer profile uses the Native Transformer implementation: pre-normalized residual blocks, RoPE, grouped-query attention and SwiGLU by default. MoE remains opt-in.
- The canonical profile is created by `NativeTransformerConfig.adgi_48l_profile()`.

## Correct meaning of 600 KiB

600 KiB means the runtime must accept and process an exact UTF-8 request/context payload of at least **614,400 bytes**. It does **not** mean a 614,400-token dense-attention window, nor does it require one optimizer step to backpropagate through the entire 600 KiB sequence.

The bounded runtime contract is:

1. Preserve and verify the complete original byte payload.
2. Tokenize the complete source using the exact tokenizer artifact associated with the selected model checkpoint.
3. Split tokens into contiguous, non-overlapping windows without omission or duplication, preserving UTF-8 code-point boundaries in byte evidence.
4. Run every token window through the same complete 48-layer Transformer stack.
5. Where configured, read/write causal memory between windows and preserve parent IDs, timestamps and source-evidence references.
6. Keep exact source spans available for evidence recovery; latent compression is not lossless.

The active per-pass sequence window is bounded by `max_seq_len`; the canonical profile starts at 4,096 positions with a one-million-position RoPE capacity. Window positions reset locally. Cross-window CMR/evidence links do **not** make this equivalent to dense global attention over the entire 600 KiB payload.

## Runtime acceptance gate

The full 600 KiB runtime acceptance must use a fresh process and record:

- exactly 614,400 UTF-8 source bytes and source SHA-256;
- tokenizer class, vocabulary size, canonical metadata digest, tokenizer artifact provenance and actual token count;
- model checkpoint SHA-256 and model shape/parameter count;
- window count, exact byte/token coverage and reconstructed evidence digest;
- per-window execution counts proving every one of the 48 physical layers ran for every window;
- CMR configuration and checkpoint identity if learned causal memory is enabled; random CMR weights may prove wiring only, not retrieval quality;
- elapsed time, bytes/sec, tokens/sec, peak RSS/VRAM, hardware, Python and PyTorch versions.

Use `scripts/benchmark_long_context_runtime.py --bytes 614400 --input-file <source.txt> --checkpoint <trained-48l-checkpoint> --tokenizer-metadata <matching-tokenizer-metadata>` for a trained base-model checkpoint. To test trained causal-retrieval memory together with the model, use `--causal-memory-checkpoint <LONG_CONTEXT_CAUSAL_LM-checkpoint>` instead of `--checkpoint`; the script verifies the checkpoint identity against the model configuration, tokenizer metadata, chunk size and memory dimensions. Omit `--input-file` only for synthetic compute-control data. For a trained causal-retrieval checkpoint, set `--chunk-tokens`, `--memory-capacity` and `--memory-slots` to the exact values recorded in its training identity; mismatches are rejected. The long-context causal checkpoint includes both Transformer and causal-memory runtime state. The benchmark refuses model/tokenizer/checkpoint identity mismatches. Without a trained checkpoint it uses seeded random weights and is compute-path evidence only. Without a provenance-qualified tokenizer artifact, tokenizer metadata presence alone is not proof of production tokenizer status.

## Separate training and quality gates

Pretraining is a separate workload. It should use efficient length-bucketed, boundary-safe packed samples, with training sequence lengths selected for the target hardware and objective. Do not confuse the 600 KiB runtime request limit with a requirement to backpropagate through one 600 KiB training sample.

Training acceptance separately covers:
- finite loss and finite/nonzero gradients in all active model and memory modules;
- optimizer steps, learning-rate schedule and sample/target coverage;
- immutable checkpoint identity, tokenizer identity and exact resume/round-trip;
- leakage-safe train/validation/holdout splits;
- held-out Chinese multi-turn understanding, long-range dependency, correction, reference resolution and exact-detail retrieval.

Passing a short 48-layer gradient test or a synthetic runtime capacity benchmark does not establish semantic quality. Passing a small runtime smoke does not establish the 600 KiB resource gate.

## Resource and release rule

Chunking bounds active attention memory but does not remove the cost of processing every token through all 48 layers. If the named target hardware cannot complete the requested runtime, fail explicitly and report the resource boundary; never silently skip chunks or layers.

The alpha.89 candidate uses the 48-layer profile as its canonical base. Do not promote the 80-layer experiment to the default. Do not declare the 600 KiB requirement complete until the exact 614,400-byte runtime gate and separate held-out quality gates pass on named target hardware.
