# ADGI Long-Context RoPE Scaling Evaluation Plan

**Status:** RESEARCH PROPOSAL — no scaling method is selected as the ADGI default.

## 1. Current implementation boundary

The current `RotaryEmbedding` computes inverse frequencies lazily and evaluates cos/sin only for the requested position IDs. This avoids allocating a million-position cosine/sine cache.

However, the current implementation uses standard RoPE frequencies:
`inv_freq[i] = 1 / rope_theta^(2i / head_dim)`.
`max_position_embeddings=1_000_000` is a position-capacity guard; it does **not** implement NTK-aware scaling, YaRN, position interpolation, or prove that the model generalizes to one million positions.

The 80L profile currently has `max_seq_len=4096` and a larger position-capacity bound. The actual original training length `L0` must be read from checkpoint/training metadata; it must not be inferred from the capacity field alone.

## 2. Candidate routes to compare

Keep standard RoPE as the control. Implement candidates behind checkpointed config options; do not silently change existing checkpoints.

| Route | Frequency treatment | Strength | Main risk |
|---|---|---|---|
| A. Standard RoPE extrapolation | Keep current inverse frequencies unchanged | Zero implementation change; clean control | Long-position phase extrapolation may degrade sharply |
| B. Linear Position Interpolation (PI) | Divide inverse frequencies by extension factor | Simple, deterministic, easy to cache | Compresses all frequencies, including high-frequency local distinctions |
| C. Static NTK-aware | Change base to `theta' = theta * factor^(head_dim/(head_dim-2))` | Preserves high-frequency dimensions better than uniform PI | Intermediate/low-frequency distortion; factor is model-dependent |
| D. YaRN | NTK-by-parts interpolation/extrapolation ramp plus attention scaling | Frequency-selective extension; strong published context-extension results | More hyperparameters; requires calibration and usually fine-tuning |
| E. Dynamic NTK | Recompute base as a function of current sequence length | Can preserve short contexts before extension is needed | Incompatible with the current post-RoPE KV cache if scale changes after prefill |

### YaRN implementation reference

For head dimension `d`, base `theta`, extension factor `s`, and original trained context `L0`:

1. `inv_freq_extrapolation = 1 / theta^(arange(0,d,2)/d)`
2. `inv_freq_interpolation = inv_freq_extrapolation / s`
3. Compute a dimension ramp from the number of rotations at `L0`, using `beta_fast` and `beta_slow`.
4. Blend interpolation and extrapolation frequencies per dimension.
5. Apply the YaRN attention factor (default commonly derived as `1 + 0.1 * ln(s)`).

The implementation should be checked against the reference equations and a trusted implementation, not re-created from memory. Reference implementation: https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py

Paper: Peng et al., *YaRN: Efficient Context Window Extension of Large Language Models*, ICLR 2024: https://arxiv.org/abs/2309.00071

The paper reports efficient extension with substantially less fine-tuning than earlier approaches. Those results are motivation for an ADGI experiment, not evidence that the same factor or quality transfers to ADGI.

## 3. KV-cache invariant

The current attention cache stores keys **after** RoPE rotation. If the RoPE scale changes between prefill and decode, cached keys and newly generated keys use different coordinate systems. Dynamic NTK must therefore not be enabled by simply recomputing frequencies from the current decode length.

Safe options:
- **Static per-checkpoint scale:** one fixed factor for all prefill/decode calls. This is the lowest-risk first implementation.
- **Pinned per-request scale:** determine the factor before prefill, store it in cache metadata, and reject any decode call that supplies a different factor.
- **Unrotated-key cache:** cache keys before RoPE and rotate them consistently at attention time. This changes memory/compute and cache APIs, so it is a separate architecture candidate.

The first ADGI comparison should use static factors. Dynamic scaling remains experimental until cache metadata and parity tests exist.

## 4. Controlled experiment matrix

### Factors

- RoPE route: standard / linear PI / static NTK / YaRN.
- Target extension: 2x / 4x / 16x / actual 600KiB tokenized length.
- Chunk size: 1,024 / 2,048 / 4,096.
- PICE exchange interval: 0 / 4 / 8 (kept separate from RoPE comparison).
- Training: zero-shot inference first, then matched-budget fine-tuning. Same tokenizer, checkpoint initialization, data order, optimizer, token budget, and number of updates across routes.
- Seeds: at least three paired seeds for screening; five for any claimed winner.

Use the actual tokenizer to report UTF-8 bytes, token count, and extension factor. A 600KiB byte-tokenized request is 614,400 tokens; BPE may be substantially shorter, so do not assume one factor for all payloads.

### Evaluation lengths

Measure at `L0`, 2x, 4x, 8x, 16x, 32x, 64x, and the actual 600KiB token count. Report quality by position bucket, not only one aggregate score.

### Quality tasks

1. Position-wise held-out perplexity and next-token loss.
2. Multi-needle retrieval with several facts at distinct positions, distractors, and exact-match scoring.
3. Cross-chunk multi-hop composition where required facts are separated by controlled distances.
4. Long code/JSON reference resolution (symbol, key, path, and value), with exact source-span verification.
5. Short-context retention and local syntax tasks to detect damage from frequency compression.
6. Causal continuation with prefix-only visibility; no future-chunk evidence may leak into the target.

### Resource measurements

For every quality result, record:
- valid tokens and token-layer evaluations;
- estimated MAC subtotals by attention, FFN, local fusion, global fusion, and PICE;
- peak allocated/reserved memory;
- HBM bytes and achieved bandwidth (hardware profiler);
- kernel count, launch gaps, synchronization time;
- prefill latency, decode latency, and tokens/sec;
- power/energy if supported.

MAC estimates are not latency measurements. The current local environment has no CUDA device, so no GPU efficiency claim can be made from CPU smoke tests.

## 5. Acceptance gates (proposed, to be preregistered before the run)

A route is eligible only if it:
- preserves short-context quality within a pre-agreed tolerance against standard RoPE;
- improves long-position retrieval and perplexity over standard extrapolation on held-out data;
- passes KV-cache prefill/decode parity under its declared scaling contract;
- does not leak future-chunk information in causal tests;
- has measured resource cost and a quality/compute Pareto comparison;
- reproduces across paired seeds.

No route is promoted based solely on position capacity, a finite RoPE tensor, synthetic passkey success, or a single aggregate accuracy.

## 6. Initial recommendation

Do not change the default RoPE in the 80L candidate yet. Keep standard RoPE as the control and implement **static YaRN and static NTK as opt-in experimental candidates**, after confirming the checkpoint's true trained context length. Run zero-shot comparisons first, then matched-budget fine-tuning. Keep Dynamic NTK out of production until cache scale is pinned or the cache stores unrotated keys.

This plan deliberately separates:
- *can represent a position*;
- *can compute on tokens at that position*;
- *can retrieve/compose information at that position*;
- *can do so within a measured resource budget*.
