# ADGI Independent Technical Route Proposal — ChatGPT

- Proposal ID: ADGI-ROUTE-CHATGPT-001
- Date: 2026-12-16
- Status: Independent proposal for comparison; **not an approved architecture**
- Baseline lineage: `chatgpt/lcsi-canonical-clean-integration-20261215` at `8c89a0b1e91287ae553df637d4c398d2ce256e37`
- Scope: 80-layer backbone, 600KiB+ full-context participation, pretraining-time compression, LCSI/PICE, KV/weight efficiency, runtime compute allocation.

## 1. Executive position

Do not force one compression mechanism to solve every bottleneck. Keep a correctness-first full-resolution route as the permanent control, then evaluate three independent optimization axes:

1. **Sequence execution axis:** how all source tokens participate in the 80-layer computation (chunked local attention, cross-chunk communication, sequence parallelism).
2. **Representation axis:** whether/where token states are compressed (input sequence slots, contextual LCSI/PICE latents, recurrent memory).
3. **State/parameter axis:** KV cache, activations, weights, quantization and structured sparsity.

My candidate is a **hybrid, staged architecture**: full-source token coverage through a shared 80-layer backbone remains the reference contract; bounded local attention is combined with periodic request-local cross-chunk latent exchange as an opt-in route; learned input sequence compression is trained as a separate student route with reconstruction, continuation and teacher distillation. It must not replace the full-resolution route until matched experiments prove a Pareto improvement.

This is a proposal, not a claim that the current implementation meets 600KiB/80-layer production throughput or quality targets.

## 2. Candidate routes to compare

### Route A — Full-resolution chunked shared Transformer (control)

- Reconstruct and tokenize the complete source once.
- Split token IDs into contiguous windows; every valid token is processed by the same shared Transformer layer stack.
- Use bounded local attention inside each chunk; fuse chunk summaries only after local encoding into request-local LCSI latents.
- Keep source byte spans and exact retrieval separate from latent reasoning.
- Strength: easiest route to audit for complete source-token coverage and baseline quality.
- Weakness: no intermediate cross-chunk interaction inside the stack; feed-forward work remains proportional to all source tokens at every layer. Chunking reduces local attention interaction, not the full FFN/token-layer work.

### Route B — Periodic Inter-Chunk Exchange (PICE)

- Process every chunk through the same shared layer range.
- At configurable layer boundaries, compress each chunk's current hidden states into local chunk latents; reduce these into request-local global latents.
- Broadcast request-local global latents back to every chunk for subsequent layer ranges.
- Keep exchange interval, local latent count and global latent count as explicit budget knobs.
- Strength: enables information flow between distant chunks before the final layer.
- Weakness: adds reader/reducer projections, attention and repeated compression; checkpoint boundary inputs can become a major training-memory floor. It must be benchmarked against Route A at identical token/layer coverage.

### Route C — Pre-Transformer sequence compression (HCCP)

- Group contiguous token embeddings into learned super-embeddings before the deep trunk.
- Train using continuation targets aligned strictly after each source block; reconstruct source text and distill from a full-resolution teacher.
- Expose multiple rates (1x/2x/4x initially); preserve source token/byte provenance.
- Strength: can reduce deep-trunk sequence length and therefore both token-wise and attention work at inference.
- Weakness: compression is lossy; block aggregation can leak future information if a slot is used to predict targets from its own source block. Training cost may still include substantial full-resolution teacher/compressor work. Quality and exact-detail retention are unproven for ADGI scale.

### Route D — Hierarchical hybrid (my preferred experiment, not yet selected)

- Route A remains the permanent control and fallback.
- Use Route B only at measured, configurable exchange intervals where cross-chunk dependency tests demonstrate benefit.
- Train Route C as a separate student, initially 2x, with full-resolution teacher distillation, reconstruction, continuation and exact-sensitive span probes.
- At runtime, select among A/B/C only through an explicit, observable policy based on context length, confidence, hardware memory budget and latency budget. No silent source truncation or hidden route changes.
- Keep KV compression and parameter/activation compression as independent axes; test them only after the sequence/context route is measured.
- Strength: avoids conflating distinct compression planes and permits factorial ablations.
- Weakness: highest integration and validation complexity; policy selection can hide regressions unless each route is independently observable.

## 3. Shared system contracts

All candidate routes must satisfy:

1. **Lossless intake:** complete source bytes are retained and verified; no silent truncation.
2. **Tokenizer integrity:** tokenize the reconstructed complete source once before model chunking, so chunk boundaries do not reset BPE merges.
3. **Coverage accounting:** report valid source tokens, token-layer evaluations, chunk count, padding work and dropped-token count (must be zero for Routes A/B).
4. **Causality:** every prediction target is conditioned only on legal preceding information. Bidirectional block slots may condition only targets after their complete source block unless a separately proven partial-block construction is used.
5. **Provenance:** every latent has source document, chunk, token and byte-span lineage where defined; exact evidence can be recovered from lossless source.
6. **Request isolation:** no cross-request latent or cache leakage; batch rows remain isolated.
7. **Training/inference parity:** chunk boundaries, exchange schedule, memory rollover and compression-rate semantics match.
8. **Fallback:** any invalid manifest, budget overflow, unsupported kernel or confidence failure fails closed or falls back to the full-resolution route.

## 4. Training proposal

For compressed student source X, compressed representation Z=C(X), and continuation Y:

\[
L = L_{cont} + \lambda_{rec}L_{recon}
  + \lambda_{kd}T^2 KL(P_{teacher}\|P_{student})
  + \lambda_{hid}L_{hidden}
  + \lambda_{cov}L_{coverage}
  + \beta L_{rate}
  + \lambda_{exact}L_{exact}
\]

- Begin with a reproducible full-resolution teacher/control.
- Warm up the compressor at 1x identity, then 2x; do not jump directly to high ratios.
- Align continuation targets to source-block boundaries for the fixed-block baseline.
- Include partial-block autoregressive states only after a reference construction proves target coverage exactly once and no future-token leakage.
- Include code, JSON, multilingual text, numbers, identifiers, negation, cross-paragraph dependencies and rare facts.
- Split by source document and near-duplicate cluster before deriving chunks, queries or teacher targets.
- Keep KV and weight compression in separate experiments/checkpoints.

## 5. Compute and memory accounting

Report training and inference separately. At minimum:

- Backbone MACs by attention projections, attention score/value, FFN/expert paths and output projection.
- Exchange MACs by per-layer reader and per-boundary local/global reducers.
- Compressor/decoder/reconstruction/teacher costs.
- Padding and chunk microbatch utilization.
- Activation/checkpoint boundary memory, optimizer/master-weight memory, KV bytes/token and temporary workspace.
- Peak allocated and reserved memory, HBM traffic, selected attention/kernel implementation, utilization, tokens/s, examples/s, p50/p95 latency and energy where measurable.

A lower theoretical MAC count is not evidence of faster execution. Unstructured sparsity is not a speedup unless the target hardware uses an accelerated kernel. Do not compare estimates with measured values as though they were the same evidence class.

## 6. Benchmark matrix

Use identical tokenizer, source splits, model width/depth, parameter budget where feasible, training token budget, precision, hardware, batch, optimizer and seed schedule.

| ID | Route | Sequence compression | Cross-chunk exchange | Purpose |
|---|---|---:|---:|---|
| A0 | Full-resolution chunked | 1x | final fusion only | quality/coverage control |
| A1 | PICE | 1x | intervals 8/4/2 | measure exchange benefit and cost |
| A2 | HCCP student | 2x | final fusion | measure compression trade-off |
| A3 | HCCP student | 4x | final fusion | test higher-rate trade-off |
| A4 | Hybrid | 2x | interval selected from A1 | test interaction, not assume additive gain |
| A5 | Independent KV compression | 1x | same as A0 | isolate KV memory savings |
| A6 | Independent weight/activation compression | 1x | same as A0 | isolate parameter/activation savings |

Required quality metrics:
- validation NLL, perplexity and bits-per-byte;
- continuation and held-out task scores;
- long-context needle retrieval and cross-segment multi-hop dependencies;
- exact numbers, identifiers, code, JSON, negation and source-span reconstruction;
- calibration, abstention and failure rate when evidence is insufficient.

Required system metrics:
- training/inference throughput and p50/p95 latency;
- peak allocated/reserved memory, KV bytes/token and HBM traffic;
- total measured compute, utilization, energy and cost;
- startup/compile/kernel-launch overhead and padding waste.

Use multiple seeds and document-level uncertainty. A route wins only if it lies on the measured quality–latency–memory–cost Pareto frontier and passes all critical correctness gates. Set non-inferiority margins before running experiments; do not choose thresholds after seeing results.

## 7. Decision protocol

1. Collect independent proposals from ChatGPT, Doubao and any other contributors.
2. Build a difference matrix: shared assumptions, incompatible contracts, duplicated modules, unique advantages and missing evidence.
3. Conduct architecture review before implementation selection.
4. Implement isolated minimal prototypes behind explicit interfaces.
5. Run correctness tests, then matched benchmarks.
6. Select per-axis winners; the final architecture may combine different winners for sequence execution, representation compression and state compression.
7. Record the decision in an ADR with rejected alternatives, evidence, hardware scope, risks and re-evaluation triggers.

## 8. Current evidence boundary

- Route A and Route B have code/documentation in the current ADGI PR workstream, but their 600KiB/80-layer target-hardware performance and language-quality claims still require measured evidence.
- Route C has an HCCP-0 standalone fixed-block compressor prototype and research RFC; it is not yet a complete pretraining adapter and must not be described as a trained student.
- Route D is this proposal only; it is not implemented or validated as an integrated runtime policy.
- No route is declared the winner in this document.

## 9. Open questions for independent reviewers

1. Does PICE improve long-range reasoning enough to justify its per-layer reader and checkpoint-boundary costs?
2. Should exchange operate every fixed number of layers, adapt to measured information gain, or be removed?
3. Is pre-Transformer compression better than contextual latent compression for ADGI's exact-fact and code workloads?
4. Which partial-block construction gives correct autoregressive coverage without future leakage?
5. What is the best division between local attention, global latent exchange and exact source evidence?
6. Which target accelerator and memory budget define the first real optimization target?
7. Can a hybrid policy be calibrated without hiding regressions or creating unstable route switching?

**Decision requested:** compare this proposal with independent submissions; do not merge it as an architecture decision until the review and benchmark process is complete.
