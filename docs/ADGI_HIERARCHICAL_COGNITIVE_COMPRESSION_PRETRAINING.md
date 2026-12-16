# ADGI Hierarchical Cognitive Compression Pretraining (HCCP) RFC

**Status:** Research RFC / prototype gate. No production compression path is enabled by this document.
**Target:** ADGI native Transformer, 80-layer profile, lossless 600 KiB+ request intake, LCSI and PICE.
**Primary question:** Can sequence, representation, recurrent-memory and KV compression be learned during pretraining rather than bolted onto a frozen model afterward?

## 1. Executive decision

ADGI should investigate compression as a learned capability of the model, not as one universal lossy preprocessing step. The training system should teach the model to create compact representations, use them to predict future text, reconstruct source details when asked, and recognize when the compact representation is insufficient and exact source evidence must be revisited.

The first implementation must be opt-in and multi-rate. Keep the existing full-resolution path as the quality and coverage control. Never replace the lossless request manifest or exact byte-span retrieval with a lossy latent memory.

## 2. Research learned from prior work

| Family | Representative work | Transferable idea | Important limitation |
|---|---|---|---|
| Embedding sequence compression | Neumann (2026), *Shorter Sequences, Faster Models* | Normalize, group contiguous token embeddings, project each group to one super-embedding before the Transformer trunk; train every autoregressive block-fullness state | Its training construction processes X parallel compressed sequences: attention work falls, but aggregate FFN/token-wise work remains approximately full-resolution. Reported quality is scoped to <=8k training context and sub-billion trained scales; 2x is the safest starting point |
| Pretrained context compressor | Dai et al. (2025), *Pretraining Context Compressor for LLMs with Embedding-Based Memory* | Pretrain a compressor with both text reconstruction and continuation/completion losses; warm up at 4x before larger data and higher ratios | A separate compressor/decoder interface; higher compression ratios (64x–256x) show substantially higher loss in reported results |
| Recurrent compressed memory | Compressive Transformer; AutoCompressor; recurrent memory transformers | Retain a short high-resolution working memory and fold older segments into compressed memory slots | Memory update errors can accumulate; recurrent training and segment order must match inference |
| Hierarchical sequence resolution | Hourglass; Funnel; Dynamic Token Pooling; Byte Latent Transformer | Use coarse representations for long-range/global processing and fine representations for local detail | Upsampling/reconstruction or local decoding may reintroduce cost; adaptive boundaries can be unstable |
| KV-state compression | Dynamic Memory Compression (DMC) | Learn different KV compression rates per layer/head and continue-pretrain the model to consume compressed caches | Primarily targets inference KV memory, not source-token or FFN reduction |
| Discrete token pruning | LLMLingua-2 and learned token selection | Estimate token utility and preserve high-value spans | Deleting source text can lose exact facts; do not make this the only context path |
| Model parameter compression | QAT, structured pruning, low-rank factorization, distillation | Train quantization/sparsity/low-rank structure into weights | Distinct from context compression; evaluate separately to avoid conflating memory savings |

## 3. ADGI-specific architecture: four independent compression planes

### Plane A — Input/sequence compression (before the deep trunk)

A trainable module maps contiguous groups of token embeddings into fewer super-embeddings. Start with fixed contiguous groups and ratios 1x/2x/4x; only test 8x after lower ratios pass. Use position-specific projections, RMSNorm and variance-preserving initialization. Preserve a clear mapping from each compressed slot to the original token and byte span.

The 2026 sequence-compression training construction is an important reference because it trains full and partial blocks so autoregressive generation does not encounter unseen partial-block states. Reproduce its mathematical coverage first; do not copy its custom FlashAttention kernel modification into ADGI until a standard-PyTorch reference implementation passes.

**Causality warning:** a fixed-block compressor that combines all tokens in a block is bidirectional inside that block. Its slot may condition only targets strictly after the source block. It must not predict a token from a slot that already contains that token or later tokens from the same block. HCCP-1 therefore needs boundary-aligned continuation targets or phase-specific partial-block states, with an explicit proof that every next-token target is counted once and no future token enters its conditioning representation. The HCCP-0 module exposes source block ranges and this contract, but does not itself implement the autoregressive training construction.

### Plane B — Contextual latent compression (LCSI/PICE)

Compress contextual hidden states into per-chunk local latent slots, then into request-local global latent memory. PICE can refresh the global memory at layer boundaries. Each local latent retains chunk index, token span, valid-token count and source-manifest identity.

This plane is not equivalent to Plane A: it compresses contextualized hidden states, not raw token embeddings. Test them independently and in a controlled combination.

### Plane C — Temporal/recurrent memory compression

Maintain:
- short-term exact hidden-state window;
- medium-term compressed chunk memory;
- long-term consolidated memory.

When the short-term window rolls over, a learned compressor updates medium/long memory. Training must use the same rollover schedule and order as inference. Add a retrieval/reconstruction task that can query old details after many updates, and compare with a no-compression full-history control.

### Plane D — KV cache compression

Train per-layer/per-head memory policies to merge, quantize or evict KV states. Use continued pretraining with the compressed-cache execution path active. Keep KV compression orthogonal to sequence compression and GQA/MLA; report the combined cache ratio as the product only when the actual tensor dimensions confirm it.

### Plane E — Parameter/activation compressibility learned during pretraining

This is orthogonal to context compression and must be measured separately:
- **SLTrain (NeurIPS 2024):** parameterize weights as a learned low-rank component plus a fixed-support sparse residual. The paper reports performance close to full-rank pretraining and up to 73% memory reduction when combined with quantization and per-layer updates on its LLaMA-7B setup.
- **SLOPE (ICLR 2025):** 2:4 double-pruned sparse pretraining, then introduce lazy low-rank adapters in the final 1% of training to recover quality. The 2:4 structure is attractive only when the target accelerator/kernel actually accelerates it.
- **LOST (2025/2026):** initialize low-rank factors from dominant singular directions and use channel-wise sparse residual capacity. This is a candidate for ADGI FFN and projection matrices, but rank and sparse support must be layer-specific.
- **S-SALAAD (2026 preprint):** learn hardware-compatible structured sparse + low-rank components and budget-aware compressibility during training. Treat as a research lead until its implementation, hardware support and evaluation are independently reproduced.
- **QAT / low-bit training:** introduce fake-quantization or supported FP8/low-bit paths gradually after a stable BF16/FP32 warm-up; preserve master weights and compare calibration, outlier channels and optimizer stability.

Do not apply one rank/sparsity/bit-width uniformly to every matrix. Profile attention projections, FFN up/gate/down, embeddings and routers separately. Prefer structured patterns that map to real kernels; unstructured zeros that do not accelerate the target hardware are not a compute optimization. A low-rank path can also serve as an error compensator for sparse/quantized residuals.

This fifth plane is a separate optional workstream, not a substitute for any of the four context planes.

## 4. Training objectives

For source sequence X, compressed memory Z=C(X), and continuation Y:

- **Continuation loss:** next-token cross entropy on Y conditioned on Z and the visible continuation prefix.
- **Reconstruction loss:** autoregressively reconstruct X from Z, including exact-sensitive fields such as identifiers, numbers, dates, code and negation.
- **Teacher distribution loss:** temperature-scaled KL between full-resolution teacher logits and compressed student logits on aligned target positions.
- **Hidden-state alignment:** normalized cosine/MSE alignment at selected layers, only where token-to-slot alignment is well-defined.
- **Coverage loss:** every source token must contribute to at least one compressor receptive field; every prediction target must be counted exactly once in the training construction.
- **Rate penalty:** penalize memory slots/bytes or measured compute, not just a nominal compression ratio.
- **Boundary consistency:** representations and predictions should remain stable when the same document is segmented at different legal boundaries.
- **Selective recall loss:** train a controller to request exact source spans when latent confidence or evidence sufficiency is low.

Initial combined objective (weights are experimental, not frozen):
L = L_cont + λ_rec L_recon + λ_kd T² KL(P_teacher || P_student) + λ_hid L_hidden + λ_cov L_coverage + β L_rate + λ_b L_boundary + λ_r L_exact_recall.

Do not optimize reconstruction alone: a perfect autoencoder may preserve surface form but fail to prioritize information needed for future reasoning. Do not optimize continuation alone: it may discard rare but query-critical facts.

## 5. Curriculum

1. **A0 full-resolution baseline:** train/evaluate ordinary token-level next-token prediction. Freeze dataset order, tokenizer, seed, token budget and evaluation splits.
2. **Compressor warm-up:** 4x or lower; reconstruction + completion. Follow PCC's warm-up insight; measure convergence and exact fact retention.
3. **Low-ratio joint training:** 2x with continuation, reconstruction and teacher KL. Include all partial block fullness states to avoid train/inference mismatch.
4. **Multi-rate training:** mix 1x/2x/4x examples (and only later 8x); expose the model to an explicit rate/budget signal. Randomize ratios per document, not per token, to avoid incoherent boundaries.
5. **Long-context curriculum:** increase document length and number of recurrent segments gradually. Evaluate 600 KiB request-equivalent streams without truncating source coverage.
6. **PICE / recurrent memory training:** enable periodic exchange and memory rollover after the compressor is stable; compare intervals and memory budgets.
7. **KV compression continued pretraining:** add only after sequence/context compression is independently validated.
8. **Optional weight compression:** QAT/structured sparsity/low-rank experiments with separate checkpoints and metrics.

## 6. Critical semantic and engineering boundary

The current ADGI full-context baseline processes every valid token through the shared configured Transformer layers. Input sequence compression changes this property: every source token is read by the compressor, but only compressed slots pass through the deep trunk. Therefore:

- keep full-resolution 80-layer mode as a permanent control and an exact-evidence path;
- describe compressed mode as *all-source-token compressor participation*, not *every original token traverses all 80 layers*;
- train a full-resolution teacher/control and compressed student, with explicit distillation and reconstruction;
- never silently drop source bytes; preserve the lossless manifest and exact-span lookup;
- do not enable compression by default until quality and hardware gates pass.

For the recent sequence-compression method, its published training FLOP analysis is especially important: X parallel sequences of length T/X keep total token-wise/FFN work approximately T while reducing the quadratic attention term approximately X-fold. At inference, the compressed trunk sees T/X positions, so both attention and token-wise work shrink. ADGI must report training and inference gains separately.

## 7. Data construction

Build deterministic examples from public/licensed and synthetic corpora:
- source document + continuation suffix;
- source document + reconstruction target;
- source document + queries targeting exact facts, cross-paragraph dependencies and rare details;
- paired full-resolution teacher logits/hidden states and compressed student targets;
- segment streams with rollover points and long-range retrieval probes;
- code, JSON, tables, multilingual text, identifiers, numeric fields and negation.

Split by document and near-duplicate cluster before generating chunks, queries or teacher targets. Store source hashes, tokenizer version, compression ratio, boundaries, random seed, teacher checkpoint ID and exact target coverage in the training manifest. Never let generated variants of one source leak across train/validation/test.

## 8. Evaluation and promotion gates

Compare A0 (full-resolution), A1 (2x), A2 (4x), A3 (8x exploratory), plus PICE/recurrent/KV combinations as separate factorial axes.

Required metrics:
- validation NLL, perplexity and bits-per-byte;
- exact reconstruction (whole sequence and exact-sensitive spans);
- next-token quality and held-out task scores;
- long-context needle retrieval, multi-hop QA and cross-segment dependency;
- numeric/code/JSON exactness and negation preservation;
- retrieval calibration and abstention when latent memory is insufficient;
- compressor and total model FLOPs/MACs, tokens/s, examples/s, p50/p95 latency;
- peak allocated/reserved memory, KV bytes/token, HBM traffic and kernel selection;
- training stability, gradient norms, loss by compression ratio and by token class.

Promotion is Pareto-based, not ratio-based. A candidate must improve measured throughput or memory at an acceptable quality cost, pass multi-seed confidence checks, and show no critical regression on exact-sensitive and long-context probes. One run is not enough to claim a stable quality gain.

## 9. First implementation sequence

- HCCP-0: standalone fixed-block embedding compressor with mask-safe partial blocks, source-to-slot span mapping and ratio=1 identity control.
- HCCP-1: reconstruction + continuation pretraining adapter using the existing native Transformer/LCSI interface.
- HCCP-2: full-resolution teacher distillation and exact target-coverage tests.
- HCCP-3: 1x/2x/4x multi-rate curriculum and reproducible benchmark.
- HCCP-4: recurrent/PICE memory and DMC-style KV compression experiments.

No custom kernels, default-path changes, or 8x promotion in the first implementation. Start with a correctness-first PyTorch reference and small-scale ablations.
