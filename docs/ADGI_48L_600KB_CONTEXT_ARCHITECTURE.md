# ADGI canonical 48-layer base model and long-context architecture

**Status:** canonical 48-layer architecture; formal context-window target 256K tokens, first stable acceptance milestone 128K tokens. Raw UTF-8 ingress is protected by a configurable 4 MiB safety guard; it is not the model's context-window specification. Neither long-context milestone is considered achieved until measured with a real checkpoint and named target hardware.

## Architecture decision

- Canonical ADGI base profile: **48 Transformer blocks**.
- 80-layer profile: optional research comparison only; not the default and not a release acceptance target.
- Generic small configurations remain available for fast unit tests and development.
- The 48-layer profile uses the Native Transformer implementation: pre-normalized residual blocks, RoPE, grouped-query attention and SwiGLU by default. MoE remains opt-in.
- The canonical profile is created by `NativeTransformerConfig.adgi_48l_profile()`.

## Canonical context-window decision

ADGI adopts the following token-based context roadmap, aligned with the long-context range used by current leading model families while keeping quality and resource gates explicit:

- **128K tokens:** first stable end-to-end acceptance milestone.
- **256K tokens:** formal canonical design target for the first long-context generation.
- **512K tokens:** subsequent scale-up research target.
- **1M tokens:** long-term research ceiling, not a current capability claim or release gate.

The context window is the total token budget for one model request: system instructions, conversation history, current user input, retrieved memory, tool content and other prompt material all consume the same budget. Output reservation is accounted for separately within the serving budget. The user does not need to fill the window; shorter requests are normal.

The current 48-layer profile's `max_seq_len=4096` is the bounded active computation window used by chunked execution, not the total request context. `max_position_embeddings=1_000_000` is a positional-encoding ceiling, not evidence that the full 1M context is supported. Keep these concepts separate. Do not set `max_seq_len=256K` as a shortcut: that would change active attention memory and compute characteristics and bypass the bounded-window design.

## Separate raw UTF-8 ingress safety guard

The previous **614,400-byte** limit is retired as a product/context constraint. Raw request intake now has a configurable **4 MiB safety guard** to prevent unbounded allocations; this is only a byte-level resource guard and may be raised when deployment hardware and service policy permit. The authoritative request limit is the exact serialized-prompt token budget: 128K tokens for first stable acceptance and 256K tokens as the formal design target. It covers system instructions, history, current input, retrieved memory and tool content together. No byte count is a substitute for that token check.

UTF-8 byte length and token count are tokenizer- and content-dependent. Therefore raw-byte safety and token-window acceptance are separate tests. A request can fit the 4 MiB raw-input guard yet exceed the configured total token budget once system/history/tool content is included.

The bounded runtime contract is:

1. Preserve and verify the complete original byte payload.
2. Tokenize the complete source using the exact tokenizer artifact associated with the selected model checkpoint.
3. Split tokens into contiguous, non-overlapping windows without omission or duplication, preserving UTF-8 code-point boundaries in byte evidence.
4. Run every token window through the same complete 48-layer Transformer stack.
5. Where configured, read/write causal memory between windows and preserve parent IDs, timestamps and source-evidence references.
6. Keep exact source spans available for evidence recovery; latent compression is not lossless.

The active per-pass sequence window is bounded by `max_seq_len`; the canonical profile starts at 4,096 positions with a one-million-position RoPE capacity. Window positions reset locally. Cross-window CMR/evidence links do **not** make this equivalent to dense global attention over the complete admitted token context.

## Runtime acceptance gate

Raw-ingress safety acceptance must use a fresh process and record the actual byte count; model context acceptance must separately use a real tokenizer and record the actual serialized-prompt token count:

- exact UTF-8 source byte count and source SHA-256 (include cases above the retired 614,400-byte threshold);
- tokenizer class, vocabulary size, canonical metadata digest, tokenizer artifact provenance and actual token count;
- model checkpoint SHA-256 and model shape/parameter count;
- window count, exact byte/token coverage and reconstructed evidence digest;
- per-window execution counts proving every one of the 48 physical layers ran for every window;
- CMR configuration and checkpoint identity if learned causal memory is enabled; random CMR weights may prove wiring only, not retrieval quality;
- elapsed time, bytes/sec, tokens/sec, peak RSS/VRAM, hardware, Python and PyTorch versions.

Use `scripts/benchmark_long_context_runtime.py --bytes 131072 --input-file <source.txt> --checkpoint <trained-48l-checkpoint> --tokenizer-metadata <matching-tokenizer-metadata>` as the byte-tokenizer 128K first-milestone baseline, and record the actual tokenizer token count for a trained base-model checkpoint. To test trained causal-retrieval memory together with the model, use `--causal-memory-checkpoint <LONG_CONTEXT_CAUSAL_LM-checkpoint>` instead of `--checkpoint`; this checkpoint contains both Transformer and causal-memory runtime state. Set `--chunk-tokens`, `--memory-capacity` and `--memory-slots` to the exact values recorded in its training identity. The benchmark rejects model/tokenizer/checkpoint identity mismatches. Omit `--input-file` only for synthetic compute-control data. Without a trained checkpoint it uses seeded random weights and is compute-path evidence only. Without a provenance-qualified tokenizer artifact, tokenizer metadata presence alone is not proof of production tokenizer status.

## Separate training and quality gates

Pretraining is a separate workload. It should use efficient length-bucketed, boundary-safe packed samples, with training sequence lengths selected for the target hardware and objective. Do not confuse the 128K/256K runtime token-window targets with a requirement to backpropagate through one 128K/256K training sample.

Training acceptance separately covers:
- finite loss and finite/nonzero gradients in all active model and memory modules;
- optimizer steps, learning-rate schedule and sample/target coverage;
- immutable checkpoint identity, tokenizer identity and exact resume/round-trip;
- leakage-safe train/validation/holdout splits;
- held-out Chinese multi-turn understanding, long-range dependency, correction, reference resolution and exact-detail retrieval.

Passing a short 48-layer gradient test or a synthetic runtime capacity benchmark does not establish semantic quality. Passing a small runtime smoke does not establish 128K/256K context quality or target-hardware feasibility.

## Resource and release rule

Chunking bounds active attention memory but does not remove the cost of processing every token through all 48 layers. If the named target hardware cannot complete the requested runtime, fail explicitly and report the resource boundary; never silently skip chunks or layers.

The alpha.89 candidate uses the 48-layer profile as its canonical base. Do not promote the 80-layer experiment to the default. Do not declare the 128K milestone or 256K design target achieved until token-counted end-to-end tests, position correctness, long-range quality evaluation and named-hardware resource measurements pass. The 4 MiB raw-byte guard is a configurable service-safety policy, not a model capability milestone.


## Exact whole-request token budget implementation

`adgi/context_budget.py` defines the canonical 256K-token budget and an exact accounting helper. The helper requires the caller to provide the fully serialized prompt (system instructions, history, current input, retrieved memory, tool schemas/results, role markers and separators). It counts that complete string with the supplied production tokenizer and includes the output reserve inside the window. It fails closed on overflow and never truncates. Section-by-section token counts are intentionally not used for enforcement because BPE merges and message framing can change the total.

Integration status: `LongContextRuntime.process_request()` invokes this helper before model execution, validates the raw current-user UTF-8 payload separately against the configurable byte safety guard, verifies that the exact decoded user text is present in the canonical serialization, and then passes the complete serialized prompt through the bounded-window execution path. Unit and runtime integration tests cover the budget gate, fail-closed overflow, and production BPE boundary merges. This establishes API-level enforcement when callers use `process_request()`; it does not prove that an external serving/controller has adopted this API, nor does it establish 128K/256K semantic quality or target-hardware performance.


## Runtime integration update (2026-12-17)

`LongContextRuntime.process_request()` now applies the exact serialized-prompt token budget before any model forward, separately validates the raw current-user UTF-8 payload against `max_input_bytes`, verifies that the exact decoded user text is present in the canonical serialization, and then sends the complete serialized prompt through the existing bounded-window path. The resulting evidence spans cover the serialized prompt actually processed by the model. The context budget includes the output reserve. Over-budget requests fail before model execution or source/session state commit.

The independent `FullContextComputer` manifest adapter now applies the same token-count validation after its single full-source tokenizer call and before the first chunk forward. Its manifest must contain the complete canonical serialized request, not just the current-user payload. It reports prompt-token count, output reserve, total reserved tokens and remaining prompt budget. This keeps the two execution paths aligned without tokenizing the same manifest twice.

This is the runtime API integration point. Any higher-level serving/controller path must call `process_request()` with the exact canonical prompt serialization; legacy `process_text()` / `process_bytes()` remain lower-level source-processing APIs and do not enforce whole-request token budgets. The current candidate's exact-head full-suite and Native CI runs are pending/in progress as recorded in the release ledger. Passing these tests would establish software-contract behavior only, not 128K/256K semantic quality or target-hardware performance.
