# Native language-model bootstrap hardening — 2026-12-25

## Scope and evidence

This follow-up audits the eight prerequisites for a from-scratch decoder-only language-model embryo. It does not claim general language competence and does not include later ADGI causal-state or cognitive-memory integration.

The inspected cloud pilot is GitHub Actions run `51788677597`, PR #356, head `0d65f6ccc1f73bb033bd72fdd14e910f7d98628f`. The run completed successfully and produced artifact `17852282624` (28,571,594 bytes; ZIP SHA-256 `07dafe604f82fe105abcd29b05630aa39ccdbaf2e2a0b0ea6598c3f616417a45`).

Actual model and training facts extracted from the artifact:

- Randomly initialized 12-layer decoder-only Transformer; no external pretrained weights.
- 2,346,880 parameters; (d_{model}=128), 4 query heads / 2 KV heads, vocabulary 1,024, sequence length 256.
- 4,047 OASST1 conversation trees; 3,642 train documents and 405 validation documents.
- 17,920 optimizer steps over 5 epochs; about 15.3 million training target-token exposures.
- Final train loss 2.2158; final validation loss 2.7733 over 351,606 valid target tokens.
- Held-out generation: 12 samples, six Chinese and six English. The report's automatic repeated-3-gram diagnostics are not a language-quality pass.

The twelve saved continuations were inspected directly. They contain frequent semantic drift, malformed words/characters, topic mismatch and repetitive or incoherent sequences. This is qualitative model-side inspection, not blinded human evaluation; the run itself correctly leaves human readability review as required and unpassed. Therefore the pilot proves the end-to-end random-init train/checkpoint/load/generate path executed, but it does **not** pass the natural-language generation gate.

The OASST1 manifest remains `INTERNAL_RESEARCH_PILOT_ONLY` with production eligibility `NOT_APPROVED`. It cannot be promoted to the production foundation corpus by code changes.

## Defects found and hardening submitted

### NBH-01 — tokenizer quota redistribution replayed already-consumed text

In `adgi/native_pretrain.py::_build_tokenizer_corpus`, the first pass consumed each language bucket up to its quota. If a bucket was sparse, the fill pass restarted at the beginning of every bucket. This could duplicate already-selected text and omit unconsumed text from another bucket, biasing BPE merge frequencies.

The hardening change tracks each bucket's unconsumed suffixes and redistributes only those suffixes. A regression fixture uses one short Chinese sample and a larger English bucket to force quota redistribution and asserts the Chinese sample is not replayed and the byte budget is filled.

### NBH-02 — non-finite gradients could reach optimizer.step()

The training loop checked that the scalar loss was finite, but both gradient-accumulation update paths called `clip_grad_norm_` without `error_if_nonfinite=True`. A finite scalar loss does not guarantee finite gradients. A NaN/Inf gradient norm could therefore pass through clipping and contaminate parameters and optimizer state.

Both the full accumulation and final partial-accumulation paths now fail closed at gradient clipping. A regression test injects a NaN gradient and verifies that the update aborts and every model parameter remains unchanged.

These changes were validated on the exact PR HEAD by cloud Actions run `51798259266`: the dedicated hardening job completed successfully. This verifies the targeted regression contracts, not language-generation competence.

## Eight-capability status after audit

| Capability | Status | Current judgment |
|---|---|---|
| Lossless text encode/decode | Partial | Byte fallback and strict UTF-8 round-trip tests exist; sampling bug is being fixed. |
| Transformer computation | Implemented as an architecture path | The 12-layer run executed, but its 128-wide / 2.35M-parameter scale is a small pilot, not a demonstrated competent base model. |
| Causal next-token learning | Implemented as an objective path | Future-token masking, shifted labels and target-token accounting exist; the actual pilot used the objective from random initialization. |
| Real data pipeline | Partial / blocking for production | Tree-isolated bilingual pilot exists; rights-cleared, sufficiently large and language/genre-audited foundation corpus is not approved. |
| Training and optimization | Partial | Weighted token loss, accumulation, warmup, clipping and epoch-boundary checkpointing exist. Non-finite gradient guard is being added. A decay schedule and scaling/throughput profile remain to be validated. |
| Independent generation | Partial / currently fails quality | Checkpoint reload and held-out greedy/sampled generation execute, but the 12 saved outputs are not coherent enough to pass the embryo gate. |
| Capability evaluation | Missing as an acceptance gate | Repetition/uniqueness diagnostics exist; no blinded human readability pass, robust prompt-adherence score, per-language acceptance threshold or larger stratified sample gate is complete. |
| Version and training-state management | Implemented at epoch boundaries | Model, optimizer, tokenizer, RNG and data-source state are checkpointed; arbitrary mid-epoch exact resume is not claimed. |

## Remaining blockers before the embryo can pass

1. Keep the initial baseline in the 12–16 layer range; do not substitute 2L/6L diagnostics for the baseline. The current 12L/128-width pilot is too small to settle the baseline width or parameter budget.
2. Run a controlled width/compute comparison at fixed tokenizer, data split, optimizer, sequence length and token budget. Do not change architecture, corpus mixture and training budget simultaneously.
3. Add per-language token-weighted validation loss and target-token counts. The current aggregate validation loss can hide a weak Chinese or English subgroup.
4. Expand held-out generation beyond 12 examples and include independently selected prompts, teacher-forced token accuracy, first-response-token accuracy, continuation quality and explicit repetition/topic-drift checks.
5. Require blinded human review using a frozen rubric. A successful workflow, falling loss, or low repeated-ngram ratio is not a readability pass.
6. Establish a rights-cleared corpus manifest before production-scale pretraining. Retain the current OASST1 internal-only label.
7. Add a declared learning-rate decay policy and resource/throughput profile before a long production-scale run; keep the current warmup-only pilot distinct from that later run.

8. The pretraining CLI default layer count has been corrected from 4 to 12 so a no-override invocation no longer silently launches a 4-layer diagnostic model. This changes only the CLI default; it does not validate the 128-wide configuration as the final capacity choice. Width/compute comparison remains a separate controlled experiment. The lower-level `NativeTransformerConfig` default remains distinct and should not be used as the CLI embryo profile.

9. The held-out generation evaluator defaults to 100 samples and selects fixed bilingual quotas (50 Chinese / 50 English). It does not fill a shortage in one language with extra samples from the other; the report records actual counts and per-language shortfalls. If either language has fewer than 50 eligible held-out documents, the sample set is insufficient for the human-review gate. Human review remains mandatory.

## Release gate

The bootstrap is not accepted until a from-scratch 12–16 layer model completes training on an approved corpus, loads independently with its exact tokenizer/config, and passes the frozen held-out bilingual generation gate. No causal-state, LCSI, continual-evolution or depth-growth feature is required to pass this first gate.
