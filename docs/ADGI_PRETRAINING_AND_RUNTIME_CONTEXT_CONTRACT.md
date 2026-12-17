# ADGI Pretraining and Runtime Context Engineering Contract

Status: engineering baseline for review and implementation
Scope: ADGI-1.0 model training, long-context runtime, and release acceptance
Canonical model context window: 256K tokens; first stable acceptance milestone: 128K tokens
Separate raw UTF-8 intake safety guard: configurable 4 MiB default; not a model context limit

## 1. Non-negotiable separation of requirements

The canonical context requirement is token-based: 128K tokens is the first stable end-to-end milestone and 256K tokens is the formal first-generation design target. Raw UTF-8 intake has a configurable 4 MiB safety guard to protect allocations. The old 614,400-byte threshold is retired as a product constraint. The authoritative limit is the exact serialized-prompt token budget, including system/history/current input/retrieval/tools and output reservation.

These quantities must never be conflated:

- **Payload bytes**: UTF-8 bytes received by the service. A configurable 4 MiB raw-input safety guard is applied independently; it does not define the model's context window.
- **Token count**: tokenizer output for the exact payload. It is measured after tokenization and varies with language, code, whitespace, and tokenizer design.
- **Model context capacity**: the total token budget for one request, including system instructions, history, current input, retrieved memory, tools and output reservation. The canonical roadmap is 128K stable / 256K formal design; a byte limit alone does not establish this capacity.
- **Training sequence length**: the number of tokens in an individual optimizer sample. It is selected from data distribution, hardware budget and curriculum; it is independent of both the model context window and the raw-byte safety guard.
- **Corpus volume**: total unique, quality-controlled training tokens across all sources. This is a separate scale variable.

A release claim must state the token context budget, tokenizer/version, model profile, execution semantics and measured hardware. Report raw-byte safety checks separately; do not present them as context-window milestones.

## 2. Pretraining system

### 2.1 Corpus construction and governance

Every source shard must carry source URI or acquisition identifier, license/usage basis, collection timestamp, language/domain labels, content hash, preprocessing version, and split assignment.

Pipeline order:

1. Acquire and inventory sources; reject sources without a documented usage basis.
2. Decode strictly and preserve raw bytes plus a normalized training view.
3. Remove malformed, spam, boilerplate, low-information, and policy-incompatible records using versioned rules.
4. Perform exact deduplication and near-duplicate detection across the complete corpus, not only within individual shards.
5. Assign train/validation/test splits by source/document before any packing. Related documents and derived/synthetic variants must not leak across splits.
6. Score and stratify quality, language, domain, difficulty, and task function.
7. Produce an immutable manifest with counts, hashes, filters, exclusions, and sampling weights.

Synthetic data is a separately labelled source class. It must not silently replace real evidence or dominate the corpus; generated examples need validation, deduplication, and provenance.

### 2.2 Tokenization and sequence construction

- Train/evaluate tokenizer coverage on multilingual text, Chinese, source code, JSON, tables, numbers, whitespace, and malformed inputs.
- Track bytes/token and tokens/byte by domain and language; detect pathological expansion.
- Use length buckets and token-budgeted batches to reduce padding.
- Use best-fit or similarly measured packing to improve utilization while avoiding unnecessary document truncation.
- Preserve document boundaries with explicit EOS/segment metadata. Apply the attention mask and loss mask deliberately; never let packed examples accidentally train on cross-document continuation unless that behavior is explicitly intended and tested.
- Long documents may be split only at recorded token boundaries; preserve document ID and offsets so continuity can be reconstructed.
- Record every dropped, truncated, repeated, or masked token in data-build metrics.

Packing efficiency is not allowed to override semantic integrity. Compare candidate packers on padding ratio, tokens/sec, truncation rate, and held-out task quality.

### 2.3 Training curriculum and optimization

- Establish a reproducible baseline before architecture/optimizer experiments.
- Start with practical short/moderate sequences and a representative mixture; increase sequence lengths only where measured long-context gains justify their additional memory and compute cost.
- Keep short-context data in the mixture during long-context extension to prevent regressions in general capabilities.
- Use dynamic token budgets, gradient accumulation, activation checkpointing, fused kernels, mixed precision, and distributed sharding only when the target hardware supports them and measured ablations show benefit.
- Track tokens/sec, optimizer steps, effective batch tokens, padding ratio, peak allocated/reserved memory, utilization, gradient norms, loss scale/overflow, checkpoint time, and restart correctness.
- Save immutable training configuration, corpus manifest hash, tokenizer hash, model config hash, optimizer/scheduler state, RNG state, and global token/step counters.

### 2.4 Training quality gates

A falling training loss alone is insufficient. Every meaningful run must report:

- train and held-out validation loss/perplexity by domain and sequence-length bucket;
- contamination/leakage checks between splits;
- capability evaluations for language understanding, code, structured data, reasoning, instruction following, and multilingual behavior;
- regression comparisons against the previous accepted checkpoint;
- repeated-seed or confidence information for small ablations;
- compute efficiency and resource telemetry.

A run that improves training loss while degrading held-out quality is not an accepted improvement.

## 3. Runtime long-context system (token-budgeted 128K/256K context)

### 3.1 Ingress contract

- Enforce the configured whole-request token budget (128K first stable milestone; 256K formal design target). Apply the configurable 4 MiB raw-byte safety guard separately; it is a resource-protection setting and can be tuned by deployment policy.
- Preserve the exact original byte stream and strict decoding behavior; no silent replacement, trimming, newline normalization, or truncation.
- Return explicit errors for invalid encoding or configured size overflow.
- Maintain reversible mapping between source byte offsets, Unicode character offsets, token offsets, chunks, and evidence spans.
- Measure the resulting token count before admission. Admission must account for system instructions, task framing, tool schemas, memory, and output reserve.

### 3.2 Actual model computation

The payload must not be considered supported merely because an API accepts it or a summarizer can compress it.

- Every admitted source token must have explicit processing/coverage accounting.
- The canonical 48-layer profile must be the actual model used for the accepted path; tests must prove all 48 physical blocks execute.
- Chunking is an execution strategy, not permission to discard source content. Each chunk must pass through the model's intended layer stack.
- Cross-chunk state/attention must preserve useful dependencies across boundaries. Any recurrent memory, retrieval index, or cache is supplementary computation state, not a replacement for the source.
- Record which source spans were processed, retrieved, attended to, or used as evidence for each answer.
- Preserve provenance and offsets through memory writes, retrieval, summarization, and answer generation.

### 3.3 Memory and multi-turn continuity

- Keep raw source evidence separately from derived summaries, embeddings, and materialized memory views.
- Store causal relations, importance, timestamps, confidence, provenance, and expiry/refresh policy as explicit fields.
- Retrieve only relevant context under a measured token budget, but retain the ability to reopen the original source span.
- Resolve conflicts by preserving competing claims and their provenance; do not silently overwrite.
- Recompute authorization at read time. A cached representation must never bypass ACL checks.
- Avoid duplicate ingestion and duplicate serialization through stable entity identity and idempotency keys; do not claim that global memory identity automatically shares model context or eliminates input tokens.
- Test continuity across multi-turn conversations, including corrections, superseded facts, time-sensitive facts, and references to distant source spans.

## 4. Runtime acceptance matrix

The following are separate gates and must all be reported independently.

| Gate | Required evidence |
|---|---|
| Byte compatibility | Configurable 4 MiB raw-byte safety guard, strict UTF-8 and exact round-trip; include payloads above the retired 614,400-byte threshold and report separately from model context capacity |
| Token accounting | Tokenizer/version and exact token count; byte-to-token offsets preserved |
| Coverage | Every admitted token/span accounted for exactly once in the declared processing plan; no hidden truncation |
| Layer execution | Hooks/counters prove all 48 physical Transformer blocks execute for all scheduled chunks |
| Boundary continuity | Tests place dependent facts before/after chunk boundaries and verify cross-chunk use |
| Long-range retrieval | Queries target beginning, middle, end, rare details, multi-hop relations, and distractor-heavy spans |
| Evidence grounding | Answer citations resolve to exact original source spans |
| Multi-turn memory | Corrections, conflicts, recency, causal links, and distant references work across turns |
| Resource behavior | Peak RAM/VRAM, KV/cache/memory growth, throughput, prefill latency, decode latency, and failure thresholds |
| Reliability | Cancellation, timeout, restart, checkpoint/cache invalidation, and concurrent-request behavior |

Needle-in-a-haystack alone is not sufficient. Use a suite of long-context downstream tasks and evaluate the final served model, including after instruction tuning.

## 5. Separate release gates

### Pretraining gate
Tokenizer, corpus provenance, deduplication, split integrity, training stability, held-out quality, capability evaluations, and reproducible checkpoint restoration.

### Runtime gate
Payload integrity, token admission, complete processing coverage, actual 48-layer execution, cross-chunk dependency use, evidence traceability, multi-turn continuity, and bounded resource behavior.

### Package/release gate
One canonical version source, reproducible wheel/sdist, clean isolated installation, exact-head full regression, native model tests, documented limitations, and release artifacts with hashes.

Passing one gate never implies another gate passed. In particular:
- a raw-byte safety test does not prove model context capacity or pretraining quality;
- a short-sample pretraining run does not prove 128K/256K runtime context capability;
- a synthetic compute benchmark does not prove semantic learning;
- a unit test for chunk coverage does not prove long-range reasoning quality.

## 6. Required experiment discipline

For every proposed optimization or architectural change:

1. State the hypothesis and the metric it is expected to improve.
2. Establish an unchanged baseline.
3. Change one factor or use a designed ablation.
4. Measure quality and compute/resource impact together.
5. Keep the change only if the total result improves without violating invariants.
6. Preserve failed experiments and their logs; do not delete failed assertions or weaken thresholds merely to obtain a green CI result.

## 7. Immediate implementation order

1. Audit the current pretraining data builder, tokenizer, packer, trainer, and evaluation path against Section 2.
2. Audit whole-request token budgeting, tokenizer/position mapping, bounded-window execution and cross-window memory against Section 3; keep raw-byte safety checks separate.
3. Build separate CI acceptance suites for pretraining and runtime; remove any test that treats a fixed byte count as a mandatory pretraining sample.
4. Implement missing behavior and tests in the existing ADGI architecture; do not replace the architecture wholesale.
5. Run measured short/moderate pretraining experiments and independent long-context runtime tests.
6. Do not mark alpha.89 releasable until the exact integrated candidate passes all release gates applicable to its declared scope.

## 8. Reference basis

- Hugging Face, Smol Training Playbook: establish proven baselines, use ablations, and evaluate data/architecture/training decisions empirically.
- Ding et al., “Fewer Truncations Improve Language Modeling” (ICML 2024): length-aware best-fit packing can reduce harmful document truncation compared with naive concatenation/chunking.
- Gao et al., “How to Train Long-Context Language Models (Effectively)” (ACL 2025): evaluate broad long-context downstream tasks; mix high-quality short-context data with long data; assess after instruction tuning.
- Fu et al., “Data Engineering for Scaling Language Models to 128K Context” (2024): long-context extension requires deliberate data quantity, domain balance, and length-aware data engineering.

These references inform the baseline; ADGI-specific decisions still require controlled experiments on the actual model and target hardware.
