# ADGI Native Language-Model Bootstrap Audit

Date: 2026-12-25  
Audited revision: `1d77a94b3cb59e89f81f4bab1d6609689c0f5f03`  
Scope: the eight prerequisites for a from-scratch, decoder-only natural-language model. This is a code-and-evidence audit, not a claim that language capability has passed.

## Status scale

- **Implemented**: code path exists and has relevant tests or runtime evidence.
- **Partial**: code exists, but a material capability, scale condition, or end-to-end proof is missing.
- **Missing**: no adequate implementation/evidence for the stated acceptance criterion.
- Code presence, unit-test success, falling loss, and workflow success are not equivalent to language competence.

## Eight-capability audit

| # | Capability | Status | Evidence and remaining gap |
|---|---|---|---|
| 1 | Lossless language encode/decode | **Partial** | `ByteBPETokenizer` uses UTF-8 byte fallback and deterministic BPE merges; tokenizer metadata is stored in checkpoints and restored for generation. However, tokenizer training takes the first `tokenizer_sample_bytes` from the training documents in their existing order, not a language-stratified/random sample. `decode()` uses UTF-8 replacement on malformed token byte sequences and silently skips special IDs. Need strict text round-trip tests across Chinese/English/mixed text, punctuation, digits, whitespace and Unicode edge cases, plus tokenizer sample coverage reporting. |
| 2 | Complete Transformer computation | **Implemented (architecture path); capability unproven** | Decoder-only stack includes token embeddings, RoPE, grouped-query causal attention, RMSNorm, residual paths, SwiGLU, final norm and tied LM head. Numerical/architecture tests exist. The actual language pilot is only 2 layers / d_model 128; this does not establish a 12–16-layer baseline or its resource feasibility. |
| 3 | Autoregressive next-token learning | **Implemented (objective path)** | Attention explicitly masks future key positions; labels are shifted against `logits[:, :-1]`; padding is excluded with `-100` and attention masks. The OASST1 run used this actual causal next-token objective from random initialization. Need a dedicated end-to-end contract that tests future-token invariance and exact target-token accounting on the real training path. |
| 4 | Real natural-language data learning | **Partial / blocking gap** | Generic UTF-8 document ingestion, duplicate-aware document split, tree-level OASST1 preparation, source digest and quality filters exist. But the current OASST1 manifest is explicitly internal-pilot-only and production-not-approved. The selected corpus is strongly English-heavy (prior artifact: 2,627 English-bearing vs 373 Chinese-bearing trees; byte volume roughly 10.25:1). It is not a balanced bilingual foundation corpus and is not approved as production pretraining data. A source/right-cleared, sufficiently large, language/genre-audited corpus is still missing. |
| 5 | Training and optimization | **Partial** | AdamW, backpropagation, gradient accumulation, gradient clipping, finite-loss checks, validation, atomic checkpoint writes and epoch-boundary resume exist. The current training config has no learning-rate warmup/scheduler; training/evaluation history averages batch means rather than weighting by the number of valid target tokens, which can bias metrics when batch/block lengths differ. Mixed precision and throughput profiling are not present in this pilot; these are scaling requirements, not blockers for a CPU correctness prototype. |
| 6 | Independent text generation | **Partial** | Checkpoint loading restores model config and tokenizer metadata; generation uses the model and KV cache, with EOS handling and context-window rollover. The exposed generation path is greedy argmax only; no temperature/top-k/top-p, repetition diagnostics or generation-policy comparison. Current pilot's 12 samples were the first sorted validation documents, not a language-stratified random sample. |
| 7 | Capability validation and error diagnosis | **Missing as a capability gate** | Validation loss and held-out continuation records exist, but no acceptance gate for readable language. Current evaluation does not provide stratified random samples, per-language/token-weighted metrics, repetition rate, unique-token ratio, n-gram loops, prompt adherence or blinded human review. A lower aggregate loss cannot establish language understanding or generation quality. |
| 8 | Model version and training-state management | **Implemented (epoch-boundary contract)** | Checkpoints include model/config, optimizer, training state/history, tokenizer metadata, runtime RNG, execution profile and stateful dataloader identity/state. Atomic writes and restore/preflight tests exist. Resume is deliberately epoch-boundary, not exact mid-epoch continuation. Production-grade lineage still needs approved corpus manifests and end-to-end reproducibility evidence. |

## Findings that affect the current pilot

1. **Tokenizer sample selection is order-biased.** `_build_tokenizer_corpus()` consumes the training documents sequentially until the byte budget is exhausted. The corpus is hash-ordered and language-imbalanced, so the 200 KB tokenizer sample is not guaranteed to represent the training distribution. This is a code-level issue independent of the 5-epoch budget comparison.
2. **Validation aggregation needs token weighting.** `evaluate_native_transformer()` averages batch-level mean losses equally. For batches with different numbers of non-padding targets, this is not the corpus-wide mean next-token loss. Training history has the same batch-mean aggregation pattern. Report valid target-token counts and compute token-weighted loss/perplexity.
3. **Generation coverage is inadequate.** Greedy-only, fixed first-12 documents cannot characterize bilingual output quality. Add deterministic language-stratified sampling and explicit generation diagnostics before claiming a pass/fail rate.
4. **The corpus is not a production foundation corpus.** Keep the current OASST1 data marked `INTERNAL_RESEARCH_PILOT_ONLY` / `NOT_APPROVED`. Do not remove that gate to make the training workflow appear production-ready.

## Recommended repair order

1. Preserve and execute the clean 5-epoch single-variable run first; do not simultaneously change tokenizer, data sampling, optimizer or evaluation code.
2. Next, correct tokenizer training-sample selection with deterministic language-aware sampling and emit sampled-byte/token coverage in the manifest.
3. Correct train/validation loss aggregation to use valid target-token counts; add per-language metrics where labels are available.
4. Expand generation evaluation to deterministic language-stratified held-out samples and report greedy plus sampling decoders, repetition/uniqueness metrics and human-review records.
5. Only after those controls work, run one-factor-at-a-time experiments for vocabulary, sequence length, data mixture and optimizer schedule.
6. In parallel, establish a separate rights-cleared foundation-corpus intake; the OASST1 pilot must not be promoted to production eligibility.
7. Once a small configuration passes the same language-quality gate, compare 12L and 16L under declared parameter/compute budgets. The current 2L pilot is a diagnostic, not the target architecture.

## Explicitly out of scope for the bootstrap gate

Causal-state reasoning, LCSI/cognitive memory, continual evolution, dynamic mechanism prediction, automatic depth growth and multi-model collaboration remain later ADGI research/integration stages. They must not be prerequisites for the first competent language-model baseline.


## 2026-12-25 remediation pass (code committed; cloud verification pending)

The following weaknesses identified above have now been addressed in code on this same Draft PR:

- Tokenizer sampling now deterministically shuffles training-partition documents with a fixed seed, buckets samples by Chinese/English/other text, allocates a byte budget across present language buckets, and records strategy/seed/requested bytes/actual bytes/sample counts in checkpoint metadata and the training report.
- ByteBPE decoding now offers an explicit strict UTF-8 mode; the existing replacement mode remains the default for generated output. Tests cover mixed Chinese/English, punctuation, digits, emoji and whitespace round-trips.
- The model reports the exact number of valid shifted next-token targets. Training loss history, gradient accumulation normalization, and validation loss are now weighted by valid target-token counts rather than giving differently sized batches equal weight.
- Held-out generation selection is deterministic and language-stratified instead of taking the first sorted documents. Evaluation now records both greedy and temperature/top-k/top-p sampled continuations, per-output uniqueness and repeated 3-gram diagnostics, per-language sample counts, and an explicit human-readability review requirement.
- New focused tests cover tokenizer sampling determinism/language coverage, strict UTF-8 round-trip, stratified holdout selection, repeated n-gram diagnostics, token-weighted validation counts, and reproducible sampling decode. The pilot workflow invokes these tests before downloading/training.

These changes are **implemented but not yet cloud-verified**: the GitHub connector has not produced an Actions run for the updated PR head. Do not treat these tests as passed until a run on the exact head completes.

Still-open non-code prerequisite: the current OASST1 corpus remains an internal pilot with production eligibility NOT_APPROVED. A sufficiently large, rights-cleared, language/genre-audited foundation corpus cannot be manufactured by code changes and must be sourced and reviewed separately. Human readability review is also deliberately not automated or declared passed.
