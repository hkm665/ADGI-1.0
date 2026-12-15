# ADGI 80-Layer / 600KB+ Context Architecture

**Status:** architecture decision proposal and implementation contract. This document does not claim that the current Native Transformer already supports 80 layers or 600KB input. The current executable model is a small research baseline; its default configuration is 6 layers, 256 hidden width and 1,024 tokens. The dedicated LCSI CLI currently defaults to 4 layers. The proposed target is exactly 80 Transformer layers and at least 600 KiB of raw context per request.

## 1. Product requirements

### Hard requirements

1. **Depth:** the ADGI reasoning backbone has exactly 80 Transformer blocks in the target profile. Checkpoint metadata and runtime health reports must expose the actual layer count; no silent truncation or layer dropping.
2. **Input acceptance:** one request can carry at least 600 KiB (614,400 bytes) of UTF-8 text/context, in addition to bounded protocol metadata. The ingestion layer must never silently truncate.
3. **Evidence preservation:** all accepted source bytes remain addressable during the request. Summaries are navigation aids, not replacements for source evidence. The model must retrieve exact original spans and byte offsets.
4. **Compute control:** do not run dense all-to-all self-attention over the entire 600 KiB payload at every layer. Separate ingestion, compression/indexing, selective evidence loading and deep reasoning.
5. **Truthful capability:** “accepted 600 KiB” means the full payload was parsed, indexed and made retrievable. It does not mean every byte was simultaneously placed in every layer's attention matrix.

### Explicit unit contract

Use bytes at the ingress boundary, not an ambiguous context-token setting:

- Minimum accepted body: 614,400 UTF-8 bytes (600 KiB).
- Engineering target: 1 MiB request body, so metadata and moderate growth do not break the 600 KiB requirement.
- Measure UTF-8 bytes, tokenizer token count, chunk count, retained source bytes and retrieved evidence bytes separately.
- Text, code, JSON and mixed-language corpora require separate token-density reports. Never assume a fixed bytes-per-token conversion.

## 2. Why simply increasing max_seq_len is rejected

For dense causal attention, the attention interaction term scales approximately as O(L·N²·D), where L is layer count, N is token count and D is hidden width. The current bootstrap ByteTokenizer can emit approximately one token per UTF-8 byte (plus special tokens). A 600 KiB payload can therefore approach 614,400 tokens before prompt tokens are added.

Compared with an 8,192-token dense sequence, 614,400 tokens creates about 5,625 times as many pairwise attention positions. Raising depth from 6 to 80 adds another 13.3 times in the attention stack. The combined attention interaction scale is roughly 75,000 times the 6-layer/8,192-token reference, before batch size, activations, FFN, optimizer states or KV cache. This is an order-of-growth comparison, not a hardware latency prediction.

FlashAttention reduces memory traffic and avoids materializing the full attention matrix, but it does not make dense attention arithmetic linear in sequence length. It is an important kernel optimization, not the whole 600 KiB architecture.

## 3. Recommended architecture: hierarchical context fabric + 80-layer reasoning core

### Stage A — Lossless request intake

- Accept the complete UTF-8 payload and compute a cryptographic content digest.
- Preserve original bytes, document boundaries, source metadata, byte offsets and encoding diagnostics.
- Reject malformed input explicitly; never repair text silently without retaining the original.
- Split at semantic boundaries (document, section, paragraph, code block, JSON object), then enforce a token/byte ceiling per chunk.
- Store each chunk with stable request-local IDs, parent IDs and [start_byte, end_byte) offsets.
- The request-local index is disposable after the run unless the caller explicitly persists it under existing memory/ACL policy.

### Stage B — Multi-resolution chunk representation

For each chunk, create multiple non-destructive representations:

1. Original text/code bytes (authoritative evidence).
2. Token-level or sentence-level embeddings for lexical/semantic retrieval.
3. Structured extraction candidates: entities, dates, quantities, claims, rules, conditions, relations, code symbols and references. These remain untrusted candidates with source offsets.
4. A short chunk synopsis and keyword/signature index for navigation only.

Use overlapping chunk boundaries where cross-boundary syntax or references matter. Code and JSON require structure-aware segmentation; do not split in the middle of a string, token, function or object when a parser can identify safe boundaries.

### Stage C — Hierarchical context index

Organize representations as a tree/graph:

- L0: original spans and chunk-local indexes.
- L1: chunk summaries, entity/claim indexes and cross-reference edges.
- L2: document/section summaries and relationship graph.
- L3: request-level synopsis, task constraints and a compact routing index.

Every summary or extracted claim must point back to one or more original source spans. Contradictions are stored as competing claims with provenance, not merged into fabricated consensus. Time-sensitive claims retain source time and validity metadata.

This is a request-scoped context fabric, not global shared model context. It must not bypass OGM ACL checks or claim that a unique memory entity removes model input tokens.

### Stage D — Query-conditioned evidence selection

- Retrieve candidate chunks with lexical + semantic + structured indexes.
- Expand to neighboring spans when references, tables, code dependencies or temporal order require it.
- Rerank candidates against the task and constraints.
- Pack a bounded evidence set into model context, preserving exact quotations, offsets and source IDs.
- If the evidence budget is exceeded, use iterative retrieval: answer planning → retrieve next evidence batch → update working state. Do not silently drop low-ranked material when it may change the answer.

The original full payload remains available for additional retrieval during the same request. The first-pass synopsis is never treated as proof.

### Stage E — 80-layer reasoning backbone

The target ADGI backbone is exactly 80 Transformer blocks, but its input sequence is the bounded evidence set plus compact hierarchical state, not all 600 KiB raw bytes.

Recommended starting configuration for controlled scale experiments (not yet a production commitment):

- 80 decoder blocks, pre-norm RMSNorm, RoPE and residual pathways.
- GQA for KV-cache reduction.
- SwiGLU dense FFN baseline first; introduce top-k MoE only as a separately measured ablation.
- FlashAttention-compatible exact attention kernels for short/medium full-attention regions.
- Local/sliding-window attention for long token streams, with staggered boundaries so information can cross block boundaries.
- A small set of learned global/latent tokens, with cross-attention to chunk summaries and selected evidence.
- Periodic cross-chunk communication layers, rather than full global token-to-token attention at all 80 layers.
- LCSI typed cognitive state remains a separate explicit input channel; do not conflate retrieved documents, stable rules, user state and task-local evidence.

The first model scale experiment should keep hidden width fixed at the current 256 baseline while increasing depth, then compare widths only after memory and throughput are measured. Depth alone does not guarantee reasoning quality; training data, optimization, residual stability and evaluation remain mandatory.

## 4. Attention and compute options

| Option | What it solves | What it does not solve | ADGI decision |
|---|---|---|---|
| FlashAttention / SDPA | Reduces attention memory traffic and avoids storing the full score matrix | Dense attention still has quadratic arithmetic | Required kernel path where supported |
| Local / sliding-window attention | Limits each token's attention neighborhood; near-linear in N for fixed window | Distant information needs communication paths | Primary long-stream pattern; stagger windows |
| Global/latent cross-attention | Lets compact state summarize or query large inputs | A poor bottleneck can lose details | Use as navigation/compression, always retain source retrieval |
| Hierarchical retrieval | Makes full payload addressable without putting every token in every layer | Retrieval recall and ranking can fail | Required, with exact-span fallback |
| Perceiver-style latent bottleneck | Maps long input to a bounded latent sequence | Compression can lose task-specific detail | Benchmark as a learned compressor, not sole evidence store |
| Ring/blockwise attention | Distributes sequence blocks across devices and overlaps communication | Does not remove total dense attention work | Later multi-GPU scaling option, not first fix |
| MoE | Increases parameter capacity without activating every expert per token | Router overhead, expert imbalance and communication; attention cost remains | Optional FFN ablation after dense baseline |

The literature supports these distinctions: FlashAttention is IO-aware exact attention; Longformer and BigBird use local/global or sparse patterns; Perceiver AR maps long inputs to a smaller latent set; Ring Attention distributes blockwise computation across devices. These are complementary tools, not interchangeable solutions.

## 5. Initial numerical sizing

With current baseline dimensions (D=256, FFN=704), one dense SwiGLU block has roughly:

- Attention projections: 4 × D² = 262,144 weights.
- SwiGLU projections: 3 × D × FFN = 540,672 weights.
- Approximate total: 802,816 weights/block, excluding biases/norms and optional LCSI modules.

At 80 blocks this is about 64.2 million block weights. Parameter count itself is not the dominant 600 KiB problem; activation storage, sequence attention, optimizer states, training throughput and KV cache must be measured. This estimate is a sizing aid, not a model-quality prediction.

The full payload should be processed with chunked/streamed representations, while the 80-layer backbone reasons over selected evidence and bounded latent state.

## 6. Implementation plan and gates

### Phase 0 — Baseline and profiler

- Preserve current small model profile for unit tests and CPU smoke tests.
- Add a named adgi_80l profile; do not silently change toy-test defaults.
- Report parameter count, estimated FLOPs, activation bytes, KV-cache bytes and max sequence limits.
- Establish GPU/CPU memory and throughput measurements at 2K, 8K and 16K tokens.

### Phase 1 — 600 KiB ingestion contract

- Add request-level byte-limit configuration (minimum 614,400 bytes; target 1 MiB).
- Add lossless chunk manifest, digest, offsets and deterministic segmentation.
- Test UTF-8 Chinese, English, source code, large JSON, mixed content, long single lines, malformed UTF-8 and boundary-spanning references.
- Assert that accepted bytes equal reconstructed bytes exactly.

### Phase 2 — Hierarchical context fabric

- Implement chunk index and request-local evidence store.
- Add chunk summaries and typed candidate extraction with provenance offsets.
- Add lexical/semantic retrieval and reranking.
- Add exact-span fetch and neighboring-span expansion.
- Test retrieval recall and evidence traceability before connecting the 80-layer model.

### Phase 3 — Attention alternatives and 80-layer profile

Compare on the same tokenizer, corpus, optimizer schedule, parameter budget and held-out tasks:

A. 80-layer dense baseline on bounded sequences.
B. 80-layer local/sliding-window attention.
C. Local attention + periodic global latent cross-attention.
D. Hierarchical retrieval + selected evidence + 80-layer dense/local hybrid.
E. Optional MoE FFN variants, reported separately.

No model is selected from throughput alone. Report language loss, long-range retrieval accuracy, multi-hop QA, contradiction handling, exact evidence citation, context-order sensitivity, memory peak, tokens/sec, latency and failure rate.

### Phase 4 — Long-context acceptance

Required tests:

- 600 KiB and 1 MiB ingestion with zero silent truncation.
- Exact byte reconstruction and digest match.
- Needle retrieval at early/middle/late positions and near chunk boundaries.
- Multi-needle retrieval across different documents.
- Cross-chunk entity, date, condition and code-reference resolution.
- Contradictory claims with source-aware answer.
- Long irrelevant distractors; relevant evidence must still be retrieved.
- Adversarial prompt injection in source documents; source text is data, not policy.
- Memory/latency scaling across 2K/8K/32K/128K token-equivalent payloads and 600 KiB bytes.

Suggested initial quality gates (to be ratified after baseline measurement): 100% byte preservation; 100% offset/digest consistency; at least 98% recall@20 on a curated evidence retrieval set; no unsupported answer when required evidence is absent; and p95 memory/latency budgets published per hardware profile. Retrieval recall must be measured against human-labelled relevant spans, not generated summaries.

## 7. Risks and guardrails

- **Compression loss:** never discard original evidence; summaries are lossy indexes only.
- **Retrieval miss:** query expansion, neighboring-span expansion and a second retrieval pass; disclose uncertainty if evidence remains unavailable.
- **Position/ordering loss:** preserve original offsets and ordering metadata; benchmark order-sensitive tasks.
- **Cross-chunk reasoning failure:** maintain explicit entity/reference edges and periodic global communication; test multi-hop tasks.
- **MoE distraction:** do not add experts to solve a sequence-attention problem.
- **80-layer instability:** use controlled initialization, residual scaling if validated, gradient clipping, warmup, activation checkpointing and layerwise diagnostics; compare 40/60/80 layers under matched conditions.
- **Data contamination:** seal held-out long-context tasks and deduplicate by normalized content and source lineage.
- **False context claims:** report accepted bytes, indexed bytes, retrieved bytes and backbone tokens separately.

## 8. Architecture decision

Adopt **80 layers as the target backbone depth** and **600 KiB minimum / 1 MiB engineering target as the request-ingestion contract**.

Do not set max_seq_len=614400 on the existing dense attention model. Do not claim the 600 KiB capability until lossless ingestion, hierarchical retrieval, exact-span evidence path and long-context acceptance tests are implemented.

The next implementation slice should be the lossless 600 KiB request/chunk manifest and profiler. In parallel, establish the 80-layer bounded-sequence profile and compare 40/60/80-layer stability and throughput. Only then connect the hierarchical evidence fabric to the LCSI-aware reasoning backbone.
