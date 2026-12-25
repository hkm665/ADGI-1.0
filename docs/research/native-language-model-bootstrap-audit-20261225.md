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
| 1 | Lossless language encode/decode | **Partial** | `ByteBPETokenizer` uses UTF-8 byte fallback and deterministic BPE merges; checkpoint metadata restores the merge table. The current repair branch deterministically shuffles and stratifies tokenizer text into coarse Chinese/English/other document buckets, records actual sampled bytes by bucket, and tracks UTF-8 offsets during quota redistribution. Mixed-language document classification remains coarse, and tokenizer sampling does not balance actual training-time token exposure. |
| 2 | Complete Transformer computation | **Implemented (architecture path); capability unproven** | Decoder-only stack includes token embeddings, RoPE, grouped-query causal attention, RMSNorm, residual paths, SwiGLU, final norm and tied LM head. Numerical/architecture tests exist. The actual language pilot is only 2 layers / d_model 128; this does not establish a 12–16-layer baseline or its resource feasibility. |
| 3 | Autoregressive next-token learning | **Implemented (objective path)** | Attention explicitly masks future key positions; labels are shifted against `logits[:, :-1]`; padding is excluded with `-100` and attention masks. The OASST1 run used this actual causal next-token objective from random initialization. Need a dedicated end-to-end contract that tests future-token invariance and exact target-token accounting on the real training path. |
| 4 | Real natural-language data learning | **Partial / blocking gap** | Generic UTF-8 document ingestion, duplicate-aware document split, tree-level OASST1 preparation, source digest and quality filters exist. But the current OASST1 manifest is explicitly internal-pilot-only and production-not-approved. The selected corpus is strongly English-heavy (prior artifact: 2,627 English-bearing vs 373 Chinese-bearing trees; byte volume roughly 10.25:1). It is not a balanced bilingual foundation corpus and is not approved as production pretraining data. A source/right-cleared, sufficiently large, language/genre-audited corpus is still missing. |
| 5 | Training and optimization | **Partial** | AdamW, deterministic linear warmup, gradient accumulation normalized by valid target-token count, finite-loss checks, finite-gradient rejection before optimizer updates, token-weighted train/validation loss, atomic checkpoint writes and epoch-boundary resume exist. The repair branch now guards both full and partial accumulation flushes and enforces `max_steps` after either path. Mixed precision and production-scale throughput profiling are not part of this CPU pilot; exact mid-epoch data-order resume is not claimed. |
| 6 | Independent text generation | **Partial** | Checkpoint loading restores model config and tokenizer metadata; generation uses the model and KV cache. The evaluator supports greedy and temperature/top-k/top-p sampling, deterministic language-stratified held-out selection, repeated 3-gram/uniqueness diagnostics, and minimum total/per-language sample gates. These metrics do not replace human readability review or semantic task evaluation. |
| 7 | Capability validation and error diagnosis | **Partial; language capability still unpassed** | Held-out generation now has deterministic language-stratified sampling, total and per-language minimum counts, repetition/uniqueness diagnostics, and an explicit human-readability review requirement. There is still no automated semantic-coherence or instruction-following acceptance gate, no blinded human review result, and no evidence that this pilot has passed natural-language competence. |
| 8 | Model version and training-state management | **Implemented (epoch-boundary contract)** | Checkpoints include model/config, optimizer, training state/history, tokenizer metadata, runtime RNG, execution profile and stateful dataloader identity/state. Atomic writes and restore/preflight tests exist. Resume is deliberately epoch-boundary, not exact mid-epoch continuation. Production-grade lineage still needs approved corpus manifests and end-to-end reproducibility evidence. |

## Findings that affect the current pilot

1. **Tokenizer sample coverage is only a tokenizer-training control.** The repair branch deterministically shuffles and stratifies tokenizer text by coarse document language buckets and tracks UTF-8 byte offsets so quota redistribution does not reuse consumed prefixes. This does not balance actual training batches or valid target-token exposure across languages.
2. **Token-weighted loss aggregation has been corrected.** The trainer and evaluator multiply each batch mean by its valid shifted target-token count, then divide by the total valid targets. The remaining validation gap is language-stratified loss and exposure reporting.
3. **Generation coverage is improved but not a capability pass.** The evaluator selects eligible held-out documents by language and enforces minimum counts before writing output. Human review and semantic-quality evaluation remain required.
4. **The corpus is not a production foundation corpus.** Keep the current OASST1 data marked `INTERNAL_RESEARCH_PILOT_ONLY` / `NOT_APPROVED`. Do not remove that gate to make the training workflow appear production-ready.

## Recommended repair order

1. Complete cloud verification of the repaired code and regression tests on the exact repair-branch SHA; do not treat source edits as passing tests.
2. Implement and test actual training-time bilingual sampling using block-level language labels and valid target-token exposure accounting; tokenizer bucket quotas are not a substitute.
3. Add language-stratified train/validation loss and target-token exposure to the run manifest.
4. Conduct human readability and semantic-coherence review on held-out Chinese and English generations before any claim of natural-language capability.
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


## Current repair-branch audit addendum (2026-12-25)

Audit target: `chatgpt/oasst1-pilot-repair-20261225`. This addendum supersedes older statements above where they describe tokenizer sampling, token-weighted loss, or generation evaluation as still missing.

Additional corrections committed in this repair branch:

- `split_text_documents()` now forms transitive split groups across normalized duplicate text and shared cognitive-context `source_ref` values. The reviewed-knowledge three-way splitter also groups atoms by shared `source_ref`, in addition to split family and exact content. Regression tests check both source-lineage boundaries.
- The final partial gradient-accumulation flush now uses the same non-finite gradient guard as full accumulation groups. `max_steps` is checked after that flush too, so a short epoch cannot silently exceed the requested optimizer-step cap.
- Both `NativeTransformerConfig` and the pretraining CLI now default to the 12-layer bootstrap depth; explicit diagnostic overrides (such as the 2-layer pilot) remain possible. This aligns the model and training entry points with the 12-layer baseline; it does not establish that the small default width is production-capable.
- OASST1 corpus preparation now rejects malformed non-object JSONL records, malformed reply nodes, repeated ancestor message IDs, and duplicate usable `message_tree_id` values. Its PII filter fails closed on supported numeric/string variants and unknown PII label payloads instead of treating unrecognized labels as negative.
- Resume checkpoint metadata inspection now happens on CPU and the temporary full checkpoint copy is released before the trainer reloads weights to the requested device, avoiding duplicate GPU residency during resume.
- `NativeTrainingConfig.validate()` now rejects non-integer epoch, accumulation, max-step and seed values (including booleans), as well as boolean/non-finite numeric schedule values, before training starts.
- `NativeTransformerConfig.validate()` now enforces integer dimensions and finite positive RoPE/norm parameters, plus strict dropout and boolean configuration contracts. Generation now rejects fractional/bool token limits, invalid EOS IDs, malformed input tensor shapes/dtypes, and boolean/non-finite sampling controls.

Outstanding evidence gaps:

- No GitHub Actions run or check suite exists for the current repair-branch head. All new and existing tests remain **unverified in cloud CI**.
- The workflow file on the PR head includes a focused validation job, but GitHub pull-request workflows are evaluated from the PR base branch. The current base branch workflow does not contain that focused job. Its generic CPU job may run, but the exact repair tests are not proven to have run; no run/check records are currently visible.
- No block-level bilingual training sampler or actual zh/en target-token exposure report exists yet. The OASST1 tree selection and tokenizer sampling controls cannot guarantee balanced training exposure.
- The OASST1 corpus remains `INTERNAL_RESEARCH_PILOT_ONLY` and production `NOT_APPROVED`.

The following are risks or follow-up tests, not confirmed defects: variable-width tail batches may create shape diversity in CPU kernels, but the current branch has no direct OOM evidence; OASST1 tree-level quotas do not guarantee balanced token exposure; and document-level language classification is coarse for mixed-language text.
