# ADGI Technical Direction: Independent Decisions and Rejected Shortcuts

Status: engineering decision record for alpha.89 candidate
Decision owner: ADGI core engineering
Scope: native Transformer, pretraining pipeline, and long-context runtime

This is not a survey of fashionable techniques. It records decisions ADGI will defend unless controlled experiments provide evidence to change them.

## 1. Architecture position

### 1.1 Keep the canonical 48-layer profile stable

The user-selected 48 physical Transformer blocks remain the canonical ADGI base profile for this release line. The 80-layer profile remains an isolated research comparison. Do not increase depth merely because a larger number sounds more capable.

Do not claim 48 layers is mathematically optimal. It is the current product constraint. The actual quality/cost trade-off depends on width, vocabulary, data, training tokens, hardware, and optimizer schedule. Architecture changes require parameter-matched and compute-matched comparisons.

### 1.2 Preserve a conventional decoder-only Transformer as the control

The current pre-norm residual decoder with RoPE, GQA and SwiGLU is the control architecture. Keep dense attention as the baseline. MoE, LCSI, special memory readers, extra gates, or auxiliary objectives are opt-in experiments until they demonstrate a repeatable improvement over this control at comparable training compute.

Do not add a novel module merely to make the architecture look more intelligent. Each added module must have a precise capability hypothesis, defined input/output contract, ablation against the control, quality/throughput/memory/stability measurements, and a removal path if the experiment loses.

### 1.3 Do not equate positional capacity with usable context

A RoPE position limit of one million is only a positional-index bound. It does not mean one million tokens can be attended to, fit in memory, or be understood. A chunked recurrent-memory path is a hierarchical long-input processor, not mathematically equivalent to full dense attention over the entire input.

ADGI must describe its runtime honestly: local attention operates within a bounded active chunk; recurrent memory carries a compressed learned state across chunks; source evidence remains separately addressable and losslessly retrievable; retrieval brings selected source spans back into active computation; no claim of global token-to-token attention unless the implementation actually provides it.

This hybrid is a deliberate engineering choice: bounded compute plus explicit evidence access. Its failure modes (missed retrieval, lossy summaries, stale state, cross-chunk dependency errors) must be measured, not hidden.

## 2. Pretraining decisions

### 2.1 Data quality and provenance precede scaling

A larger corpus is not automatically a better corpus. Require source/license provenance, stable document IDs, raw content hashes, language/domain labels, quality signals, split-family IDs, and a reproducible manifest. Deduplicate exact and near-duplicate content across sources before split assignment. Split by source/family/document before chunking or packing; never split adjacent chunks from one source across train and validation.

Current-code audit: TextDocument stores document ID, text, source path and optional cognitive context, but no license basis, acquisition metadata, language/domain labels, quality score or split-family ID. split_text_documents groups exact normalized text plus case/whitespace variants, but does not detect near duplicates or source-family leakage. corpus_fingerprint is useful for reproducibility but is not a provenance/license manifest. These are corpus-governance gaps for any claim of broad pretraining.

### 2.2 Tokenizer: keep byte fallback, replace toy-scale assumptions

The current byte-level BPE design has a sound property: every UTF-8 byte is representable, so unknown byte sequences do not become UNK. Keep that reversibility property.

However, the custom ByteBPETokenizer.train repeatedly recounts all adjacent pairs and rewrites every sequence for each merge; encode also scans the merge list repeatedly. This straightforward Python implementation is suitable for small experiments, not a large-corpus production tokenizer trainer. The default 512-token vocabulary and 200,000-byte tokenizer sample are smoke-scale settings, not a justified multilingual/code production configuration.

Decision: preserve byte fallback and deterministic metadata; benchmark a maintained optimized tokenizer implementation (Rust-backed BPE/Unigram) against the current tokenizer; compare vocabulary sizes on representative Chinese, English, code, JSON, numbers, whitespace and mixed-content corpora; measure tokens/byte, encode/decode throughput, vocabulary utilization, embedding/output-head cost and held-out quality; choose only from measured trade-offs; persist exact tokenizer model, normalizer/pre-tokenizer configuration, special tokens, offset behavior and fingerprint.

Do not pick 32K/50K/100K just because another model uses it. Do not keep 512 just because the current script defaults to it.

### 2.3 Packing: efficiency must preserve document semantics

The current TokenBlockDataset chunks each document independently with one-token overlap. This protects document boundaries but does not pack short documents together; the collator pads each batch to its longest block. That wastes compute for corpora with many short samples.

ADGI should implement a length-aware packer, but not naïve concatenation. Best-fit-decreasing or a measured equivalent may reduce padding and avoid unnecessary truncation. Every packed sample must retain document IDs and segment boundaries. Use block-diagonal causal attention (or a verified equivalent) so one document cannot attend to another accidentally. Reset or explicitly model position IDs at document boundaries. Mask loss on padding and any boundary token not intended as a target. Maintain exactly-once token accounting and no cross-split mixing.

Benchmark no-packing, current chunking, and boundary-safe packing on the same corpus and token budget. Compare padding ratio, examples/tokens per second, truncation, memory, and held-out quality. Adopt packing only when semantics are preserved and throughput improves.

### 2.4 Curriculum and data mixtures must be empirical

Use a broad, balanced baseline mixture first. Adjust source weights only in response to capability-specific evaluation gaps. Keep a fixed held-out suite and compare candidate mixtures at the target model scale where possible. A curriculum is not an excuse to overfit validation or repeatedly oversample a tiny high-quality dataset.

Short/moderate sequences are the normal pretraining workload. Longer training sequences are introduced when a specific capability requires them and the measured gain justifies their quadratic attention cost. Runtime 600 KiB is not a pretraining sequence-length target.

## 3. Long-context runtime decisions

### 3.1 Do not build a 600 KiB dense attention matrix

A full dense causal attention pass over every token in a 600 KiB UTF-8 payload is not the correct default for the current 48-layer model and ordinary hardware. Byte count is not token count; actual token count depends on tokenizer and content. Dense attention memory and compute grow quadratically with sequence length.

Use a hierarchical request pipeline: immutable raw source store with byte offsets and digest; lossless tokenization and offset mapping; chunking with exact coverage accounting; 48-layer local Transformer computation per chunk; learned recurrent memory and causal relation index across chunks; query-time retrieval of relevant source spans and memory nodes; final evidence-grounded synthesis.

The system must distinguish stored, indexed, processed, retrieved, and used-as-answer-evidence. These are different states. A source span merely stored or indexed has not necessarily influenced the answer.

### 3.2 Memory is navigation and continuity, not a substitute for evidence

Use causal links, importance, timestamps, confidence, provenance and explicit conflict states. Store raw evidence separately from summaries/embeddings. Retrieval must return exact source spans and provenance. Summaries are lossy; never treat them as the sole source of truth.

### 3.3 TBPTT is an optimization trade-off, not a free win

A shorter gradient horizon reduces activation retention but weakens gradient flow across chunk boundaries. A memory writer may receive local auxiliary learning signals, but an auxiliary MSE target is not automatically a valid objective for useful memory. It can teach a module to match a hidden-state statistic without improving retrieval or downstream reasoning.

Keep any memory auxiliary objective experimental until it improves held-out cross-chunk tasks, retrieval recall/precision, and answer quality against a no-auxiliary baseline. Measure gradient horizon 1/2/4/8 and full-BPTT on controlled workloads. Do not infer semantic memory quality from non-zero gradients alone.

## 4. Explicitly rejected shortcuts

1. RoPE supports one million positions, therefore the model supports one million tokens. False: positional range is not attention capacity or comprehension.
2. The API accepted 600 KiB, therefore the model understood all of it. False: ingress is not computation or use.
3. Every chunk passed through 48 layers, therefore all chunks influenced one another. False: layer execution is not cross-chunk dependency learning.
4. A summary or embedding represents the whole source without loss. False: evidence must remain reopenable.
5. More layers/experts/modules always mean more intelligence. False: added capacity can be unused, unstable, or wasteful.
6. A lower training loss proves better capability. False: held-out task quality and regression gates decide.
7. A green unit test proves production-scale behavior. False: scale, hardware, data distribution and end-to-end evaluation are separate gates.
8. A synthetic benchmark proves semantic learning. False: synthetic controls validate mechanics, not real-world knowledge acquisition.
9. Naïve concatenation is the same as safe packing. False unless segment attention and loss semantics are explicitly enforced.
10. A large data volume compensates for poor quality, duplication or leakage. False.

## 5. Priority order for implementation

P0 — Fix the measurement foundation: tokenizer benchmark and exact metadata/fingerprint; corpus provenance and split-family manifest; strict raw-text/JSONL preservation and byte-offset accounting; baseline evaluation suite with held-out Chinese, English, code and structured-data tasks.

P1 — Improve pretraining efficiency without changing the model: boundary-safe length-aware packing; token-budgeted batches and padding metrics; optimizer/scheduler and throughput telemetry; deterministic resume including data order/RNG/sampler state.

P2 — Validate model capacity: canonical 48-layer control; parameter/compute-matched width, vocabulary and optional MoE experiments; ablations for LCSI and memory auxiliary objectives; no depth increase until quality/compute evidence supports it.

P3 — Validate runtime intelligence: long-range dependency suite, multi-hop fact chaining, distant corrections and distractor resistance; exact evidence-span citations; multi-turn memory conflict/recency tests; real hardware resource and latency envelopes.

## 6. Decision rule

When a proposed technique conflicts with these principles, it is not adopted because it is popular or novel. The proposer must demonstrate a measurable advantage on ADGI's fixed evaluation suite without breaking invariants. Until then, the current simpler control remains the default.

External research is evidence input, not authority. ADGI-specific architecture decisions belong to the ADGI team and must be supported by reproducible experiments.