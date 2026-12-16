# ADGI Long-Context Position and Causality Contract

Date: 2026-12-16  
Status: PROPOSED — engineering contract for PR #71/#72 review; not an implementation claim.

## 1. Why this contract exists

The 80-layer full-resolution context path partitions a tokenized request into contiguous chunks and runs each chunk through the shared Transformer layers. The current native attention implementation builds RoPE coordinates from `position_offset`, while the full-context layer-range call does not provide a chunk-global offset.

There is an important API constraint: native attention currently treats `position_offset` as the KV-cache past length and validates it against `past_key_value`. It therefore cannot safely be repurposed as an arbitrary absolute position for cache-free chunk execution. The architecture needs two distinct concepts:

- **absolute_position_ids**: semantic token coordinates used by RoPE; valid for both cache-free chunked context encoding and cached generation;
- **cache_position_offset**: physical KV-cache append position, validated against cached sequence length and used for cache/causal-mask bookkeeping.

Do not overload one integer with both meanings.

PICE also needs an explicit information-flow mode. A global reducer that aggregates all chunk summaries and broadcasts one shared latent bank to every chunk is bidirectional. That is valid for some evidence-context encoders, but leaks future information if reused for autoregressive sequence training.

## 2. Position contract

### 2.1 Required API shape

Prefer explicit position IDs over implicit offsets:

```python
forward_layer_range(
    hidden_states,
    ...,
    position_ids: Tensor,  # [sequence], absolute positions for these tokens
    cache_position_offset: int | None = None,
)
```

At the attention layer, RoPE must consume `position_ids` directly. KV-cache validation remains tied only to `cache_position_offset` and the actual cached key length.

For a contiguous chunk starting at global token index `s` and containing `n` valid token positions:

```python
position_ids = torch.arange(s, s + n, device=device)
```

Padding positions must not shift the next chunk's global start. The next chunk begins at the cumulative count of source tokens represented by the preceding chunks, not at padded tensor width.

### 2.2 Invariants

1. **Global coordinate invariance**: a source token at absolute index `i` receives the same RoPE coordinates regardless of chunk size, chunk microbatch size, or grouping order.
2. **No padding drift**: adding right padding to one chunk does not change any later token's absolute position.
3. **Cache separation**: cache append offset is never inferred from absolute RoPE positions for cache-free context chunks.
4. **Generation compatibility**: cached decoding continues to use monotonically increasing absolute positions and cache append positions, with an explicit mapping between them.
5. **Range compatibility**: splitting one layer range into adjacent ranges does not reset or renumber token positions.

## 3. PICE information-flow modes

Every PICE execution must declare exactly one mode.

### 3.1 BIDIRECTIONAL_EVIDENCE

- All source chunks may contribute to all request-level evidence latents.
- Earlier chunk states may depend on later chunks.
- This mode is permitted only where the entire evidence source is available before answer generation.
- Outputs and metadata must mark the context representation as bidirectional; it must not be silently fed into a same-sequence causal next-token objective.

### 3.2 CAUSAL_SEQUENCE

- A chunk at index `j` may read only information derived from chunks `0..j` (or a stricter target-position-specific prefix).
- Reducer attention must apply a chunk-order eligibility mask.
- The latent bank supplied to chunk `j` must be prefix-specific; a single all-chunks pooled latent broadcast to every chunk is not an acceptable causal implementation.
- Cross-attention into token states must preserve the same eligibility rule. A causal reducer followed by unmasked global cross-attention is still a leak.
- If a compressed slot represents source interval `[a,b)`, its first legal target position must be explicitly defined. No target may consume a slot whose source interval includes future target tokens.

A practical implementation can use prefix recurrent state, block-causal latent attention, or per-chunk prefix summaries. Select by measured memory/latency/quality, but preserve the same information-flow contract.

## 4. Required tests

### Position tests

- **Chunk-size invariance**: identical token sequence under at least two chunk sizes yields identical per-token position IDs and RoPE cos/sin tensors.
- **Microbatch invariance**: chunk batch sizes 1, 2, and 4 preserve coordinates.
- **Padding invariance**: varying padding on the final position of intermediate chunks does not shift later absolute positions.
- **Layer-range invariance**: one full layer range and two adjacent layer ranges use the same positions.
- **Cache regression**: existing prefill/decode cache tests continue to pass; cache offsets and absolute positions are independently asserted.

### Causality tests

- **Future perturbation**: in CAUSAL_SEQUENCE mode, alter only chunk (j+1) and later; hidden states/logits for chunk (j) and all earlier chunks must remain unchanged within deterministic numerical tolerance.
- **Prefix equivalence**: causal execution of a full sequence prefix must match execution of that prefix alone.
- **Reducer mask audit**: assert no attention edge from a later chunk/slot to an earlier chunk/target.
- **Cross-attention mask audit**: assert that later-chunk slots cannot enter earlier token states.
- **Mode separation**: BIDIRECTIONAL_EVIDENCE is explicitly reported and is allowed to change earlier chunk states after future-chunk perturbation; CAUSAL_SEQUENCE is not.
- **HCCP alignment**: every compressed slot records source interval and first legal target position; test boundary cases for punctuation, negation, code, JSON, numbers/units, and document separators.

## 5. Acceptance gates

Do not mark the 80L/600KiB path accepted on token×layer coverage alone. Require separate results for:

| Gate | Required evidence |
|---|---|
| Source fidelity | byte-exact reconstruction, one whole-request tokenization, source-span traceability |
| Position fidelity | all position invariants above |
| Causal correctness | future-perturbation and prefix-equivalence tests in causal mode |
| Evidence semantics | explicit bidirectional mode metadata and tests |
| Training correctness | finite loss/gradients, no target leakage, checkpoint/resume coverage |
| Compute efficiency | fixed tokenizer/data/hardware; throughput, p50/p95, peak VRAM/RAM, stage timing |
| Model quality | held-out human-adjudicated tasks; paired quality and worst-decile reporting |

State labels remain distinct: PROPOSED, IMPLEMENTED, UNIT-TESTED, INTEGRATION-TESTED, MEASURED, QUALITY-VALIDATED, ACCEPTED.

## 6. Review recommendation

- Keep the existing chunked full-resolution implementation as a candidate evidence-context path.
- Do not use the current all-chunks periodic exchange as a causal sequence-training path until prefix-specific latent flow is implemented and leakage tests pass.
- Add explicit `position_ids` rather than attempting to pass chunk offsets through the current cache-offset parameter.
- Keep HCCP compression and PICE communication as separate experimental axes; neither substitutes for the position and causality contracts above.


## 7. Implementation audit against PR #71 (2026-12-16)

The contract above is not yet implemented in the reviewed PR #71 head.

- `NativeSelfAttention.forward` currently constructs RoPE coordinates from `position_offset` and validates that value against the KV-cache past length. `NativeTransformer.forward_layer_range` and the full-context caller do not pass explicit chunk-global `position_ids`.
- `FullContextComputer._forward_periodic_exchange` initializes one request-global latent bank, sends that same bank to each chunk microbatch in a layer range, compresses every chunk after the range, reduces all chunk latents together, and broadcasts the resulting global bank to all chunks in the next range. This is a **BIDIRECTIONAL_EVIDENCE** information flow, not a causal prefix exchange.
- The current periodic path has no explicit `information_flow_mode` field that makes this semantic distinction machine-checkable. Its output metadata reports exchange interval/count but not the causal eligibility contract.

Consequences:

1. Do not use the current periodic-exchange path as a causal next-token sequence-training path. The global latent reducer can carry later-chunk information back into earlier chunks in a subsequent layer range.
2. The current implementation can be evaluated as an evidence-context encoder when the full source is available before answer generation, but reports must label it bidirectional.
3. Adding a causal mode requires prefix-specific latent state (or an equivalent block-causal structure) and masks at both reducer and cross-attention. Merely adding a causal mask to the reducer is insufficient if the next layer's token cross-attention still sees a globally pooled latent bank.
4. Add explicit position IDs through the full call chain before claiming chunk-size/microbatch/padding-invariant RoPE coordinates. Do not route chunk-global positions through the cache append offset.

**Current status:** PROPOSED contract; implementation gap confirmed by source inspection. No causal PICE implementation or position-invariance test pass is claimed.
