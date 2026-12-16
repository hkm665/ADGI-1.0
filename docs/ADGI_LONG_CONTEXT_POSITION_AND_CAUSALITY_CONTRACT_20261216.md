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


## 8. Follow-up source audit at PR #71 HEAD 62a482c7 (2026-12-16)

A newer PR #71 head has partially introduced `position_ids`, so the earlier §7 statement that no explicit IDs are passed is stale. The newer code fixes the *API separation direction* but exposes a second P0 boundary defect:

- `FullContextComputer._forward_periodic_exchange` now constructs chunk-global positions with `torch.arange(chunk_start, chunk_start + chunk_size)`, but then applies `.clamp(max=model.config.max_seq_len - 1)`.
- The 80L profile still sets `max_seq_len=4096`. Consequently, every source token at absolute position 4095 or later receives the same RoPE position 4095. This is not global-position fidelity; it aliases the entire long tail to one coordinate.
- Removing the clamp alone is not sufficient: `GroupedQueryAttention.forward` currently rejects any `position_ids.max() >= rope.max_seq_len`. The current `max_seq_len` therefore conflates the bounded active chunk window with the maximum supported semantic position.
- The attention API still retains `position_offset == past_len` as its cache invariant. Keep that invariant for cache append semantics; do not weaken it to accommodate long-context positions.

### Required correction

Separate at least these configuration concepts:

1. `active_chunk_size` / bounded local attention window: limits the tensor length processed in one pass.
2. `max_position_embeddings` or an explicit RoPE position policy: defines the supported absolute source-position range.
3. `cache_position_offset`: physical cache append coordinate, validated against actual cached length.
4. `position_ids`: absolute semantic positions used by RoPE.

For the initial 600KiB ingress target, derive the required maximum position from the *actual frozen tokenizer output*, including special tokens; do not assume 600KiB equals 600K model tokens. The current byte tokenizer is a special case where each UTF-8 byte maps to a token, so it can approach the raw byte count.

Do not silently clamp or wrap positions. Choose and record an explicit long-context RoPE policy (for example, native extrapolation as a baseline plus a separately evaluated scaling policy such as YaRN/NTK-aware scaling). Compare policies on held-out long-context tasks and numerical stability; preserve the same policy across prefill, chunked context encoding, and generation.

### Additional required tests

- **No position aliasing:** for every supported source position, assert the generated RoPE position is the intended absolute position; specifically test positions 4095, 4096, 4097, and the final supported 600KiB-tokenized position.
- **Long-position numerical test:** verify finite cos/sin, attention outputs, loss, and gradients at the configured maximum position for each supported dtype.
- **Chunk equivalence beyond 4K:** compare chunked execution position tensors with a single logical sequence's absolute positions across multiple chunk boundaries.
- **Configuration rejection:** if the tokenized request exceeds the configured position policy, fail clearly before model execution; never silently collapse positions.
- **Cache compatibility:** prefill/decode tests must independently assert semantic position IDs and physical cache offsets.

### Current source status

At this head, explicit `position_ids` are passed by the periodic full-context caller, but they are clamped to 4095 and the attention layer rejects larger IDs. This is a confirmed implementation defect, not merely a missing test. PICE remains globally pooled and broadcast across chunks, hence bidirectional; no causal prefix latent path is present. Both issues remain **OPEN / NOT ACCEPTED**.


## 8. PR #71 implementation increment — explicit semantic positions (CI pending)

PR #71 now has an implementation candidate for the position half of this contract:

- `GroupedQueryAttention.forward` accepts optional `position_ids` independently of `position_offset`.
- `position_offset` continues to mean KV-cache append offset and remains checked against cached past length.
- `position_ids` accepts shared `[sequence]` or per-example `[batch, sequence]` absolute coordinates; RoPE supports both shapes.
- `TransformerBlock` and `ADGINativeTransformer.forward_layer_range` propagate explicit positions.
- `FullContextComputer._forward_periodic_exchange` constructs chunk-global position IDs for every flattened chunk/batch row and passes them through each layer range. Padding positions are clamped only in masked padding slots; valid token positions retain their request-global coordinates.
- Regression tests cover batched per-example offsets, equivalence between batched and separate execution, layer-range parity, and invalid position shape.

The code is a candidate implementation, not yet accepted. Exact-head CPU CI is pending; a workflow attempt for the current PR head has already shown a failure at the Transformer architecture numerical-test step, but its log has not yet been retrieved. Therefore do not treat these tests or this implementation as passed.

The causal PICE half remains unimplemented: periodic exchange still uses a request-global latent bank and is still BIDIRECTIONAL_EVIDENCE. No causal-prefix non-interference claim is made.

## 9. Learned typed-record encoder and compatibility boundary

The LCSI typed-record path now has a root-level private encoder:

- valid-token ordinal sinusoidal positions are added before a two-layer GELU MLP, so the learned residual can model token/position interactions and record order (a plain mean over token embeddings is permutation-invariant);
- the MLP residual is applied to the original token/type embedding, with a zero-initialized final projection, preserving the previous masked-mean representation exactly at initialization;
- ordinal positions count valid tokens, so left/internal padding does not shift valid token positions;
- parameters are included in the private LCSI encoder manifest and are trainable in the canonical LCSI trainability mode;
- checkpoint loading allows exactly the complete new typed-record encoder key set to be absent from older LCSI checkpoints, filling those keys from the identity-initialized target model. Arbitrary partial missing LCSI keys remain rejected.

Regression coverage has been added for manifest ownership, encoder training, EWC scope and old-checkpoint migration. These changes are also pending exact-head CI. This encoder is a small trainable record composer, not a replacement for the Transformer backbone or evidence store.


## 10. Exact-head re-audit at PR #71 HEAD 2570659b (2026-12-16)

The new explicit-position plumbing is useful, but the latest source still does **not** satisfy the long-position contract:

- `FullContextComputer._forward_periodic_exchange` still constructs each chunk's positions and applies `.clamp(max=self.model.config.max_seq_len - 1)`.
- `NativeTransformerConfig.adgi_80l_profile()` still sets `max_seq_len=4096`.
- `GroupedQueryAttention.forward` rejects any valid position ID at or above `self.rope.max_seq_len`, which is initialized from that same 4096 value.
- Therefore valid source positions 4095 and above still collapse to 4095; the newer comment in this RFC saying “padding positions are clamped only in masked padding slots; valid token positions retain request-global coordinates” does not match the current implementation.
- The current full-context tests contain a 600KiB *ingress/coverage* test using a CountingModel with `max_seq_len=2048`, but no RoPE/attention execution at positions 4095, 4096, 4097, or the final token position. Ingress coverage is not long-position fidelity.

### Required implementation split

Keep `max_seq_len` as a compatibility alias only if needed, but introduce a distinct `max_position_embeddings` (or equivalent RoPE position-policy limit) separate from the active chunk length. The 80L profile must explicitly declare both. The RoPE implementation already computes frequencies directly from supplied positions; however, the current range guard and config contract still impose the 4096 ceiling. A long-position policy must be explicit, checkpointed, and consistent across prefill, chunk encoding, and generation.

At minimum:
1. Never clamp valid token positions. Padding positions may use a safe in-range placeholder only where masked and proven not to affect outputs.
2. Fail before model execution when the actual tokenizer output exceeds the configured position policy.
3. Add real attention-forward tests at 4095/4096/4097 and at the configured maximum; test finite outputs/loss/gradients.
4. Add chunk-size and microbatch invariance tests over >4K tokens, including a partial final chunk.
5. Keep KV cache append offset independent and retain cache regression tests.

Status at this head: explicit position API **IMPLEMENTED CANDIDATE**; absolute long-position support **NOT IMPLEMENTED / P0 OPEN**; 600KiB ingress test **NOT EVIDENCE** of 600KiB RoPE fidelity. CI for this exact head is pending; no quality or hardware acceptance is claimed.


## 11. Recommended long-position implementation and training experiment (PROPOSED)

### 11.1 Keep compute window and semantic position capacity independent

For the byte tokenizer, a 600KiB payload is 614,400 UTF-8 byte tokens before optional BOS/EOS. With the default BOS and no EOS, the request can require 614,401 positions. The configured limit must be derived from the actual tokenizer output and special-token policy, not from the byte count alone.

Recommended config split:

- `active_chunk_size`: local tensor length / bounded attention window (initial candidate 4096).
- `max_position_embeddings`: maximum accepted semantic absolute position (initial ingress target at least 614,401 for the stated tokenizer policy).
- `rope_scaling`: explicit immutable policy and parameters stored in checkpoint metadata.
- `position_ids`: per-token semantic source positions.
- `cache_position_offset`: physical KV append offset; remains equal to actual past cache length.

Do not rename the current `max_seq_len` in a way that silently changes old checkpoint semantics. Provide a compatibility migration that explicitly maps old configs to their former behavior.

### 11.2 Compare fixed, checkpoint-stable RoPE policies

Do not pick a scaling method from paper reputation alone. Compare at least:
- R0: unscaled/original RoPE as a short-context control;
- R1: linear position interpolation at a fixed configured scale;
- R2: YaRN-style frequency-aware interpolation;
- R3: NTK-aware frequency scaling, with its exact formula and parameters frozen.

For each policy, record original training context, target context, theta, scaling factor, frequency parameters, implementation version, and dtype. Use a fixed policy per checkpoint/run. Avoid changing position mapping mid-generation as the context grows; if a dynamic policy is tested, its cache invalidation/recomputation behavior must be explicit.

### 11.3 Train by length curriculum, not one abrupt 600K jump

Proposed controlled curriculum: 4K → 8K → 16K → 32K → 64K → 128K → 256K → 614,401 positions. This is a staged experiment, not a claim that every stage is mandatory or optimal. Mix shorter examples at every stage to avoid catastrophic short-context regression; progressively increase the proportion of long examples and long-distance dependencies. Keep tokenizer, data split, optimizer budget, and seed paired across RoPE arms.

### 11.4 Evaluation matrix

At each supported length, evaluate:
- next-token loss/perplexity on held-out natural text and code;
- exact retrieval of facts placed near the beginning, middle, and end;
- cross-chunk dependency questions and source-span citation;
- order, negation, numeric/unit, date, identifier, code/JSON and contradiction probes;
- position-shift invariance where semantics should remain unchanged;
- numerical finiteness of RoPE cos/sin, attention, loss and gradients;
- prefill/decode parity and KV cache correctness.

Report score by position band and distance, not just one aggregate. Include worst-decile and tail-position accuracy so the beginning of a request cannot hide collapse near the end.

### 11.5 Decision gate

No RoPE arm is accepted merely because it runs at the target position. Acceptance requires:
1. zero valid-position clamping/aliasing;
2. finite forward/backward at the configured maximum;
3. stable cache/prefill/decode semantics;
4. measured held-out quality across the full position range;
5. no unacceptable short-context regression;
6. end-to-end resource cost including chunking and PICE communication.

Status: **PROPOSED experiment plan**. No long-context RoPE policy has yet won or been quality-validated.


### Typed-record encoder scientific controls

The implementation candidate now includes an explicit order-sensitivity and padding-invariance regression: after opening the final residual projection, reversing the same record tokens must change its encoded vector, while inserting masked left padding must leave the encoded valid record unchanged. These are structural checks only; semantic benefit still requires a held-out task ablation against masked-mean and position-only baselines.

The order-aware encoder candidate has not yet passed exact-head CI. It is not accepted as a quality improvement until it demonstrates held-out gains without regressing legacy checkpoints or shared-embedding isolation.


### RoPE translation-invariance caveat (important)

Standard RoPE self-attention is invariant to adding the same constant offset to every position in an isolated sequence: pairwise relative offsets are unchanged. Therefore a test that expects a chunk's logits to change solely because all its positions were shifted is scientifically invalid. The regression now uses non-uniform position gaps to prove that explicit position IDs are actually consumed, and separately checks batched-vs-single execution equivalence.

This also limits the architectural claim: passing request-global IDs through a chunk-local attention stack is an API/coordinate-integrity guarantee, not by itself proof that the model learns absolute relationships across chunks. Cross-chunk position semantics still depend on PICE's chunk/latent position encoding and information exchange, and must be measured independently. The causal PICE non-interference tests remain outstanding.


## 12. PR #71 implementation delta (source HEAD 068bbbd8; tests through 4a2bcd42, 2026-12-16)

A subsequent PR #71 source revision has removed the valid-token position clamp and introduced a distinct `max_position_embeddings` config field. The 80-layer profile now sets `max_seq_len=4096` for the active local window and `max_position_embeddings=1,000,000` for absolute RoPE coordinates. Attention checks semantic positions against the latter while retaining the existing `position_offset == past_len` KV-cache invariant.

This is a material implementation improvement over the earlier 4095-aliasing defect. It does **not** close the complete long-context acceptance gate yet:

- No explicit `rope_scaling` policy is configured; current frequencies are the original RoPE frequencies evaluated at larger absolute positions. This is a long-position extrapolation baseline, not evidence that quality is preserved at 614K.
- The 600KiB ingress test still does not establish language quality or end-to-end attention fidelity across the whole request.
- New tests have been added to exercise real attention forward/backward at positions 4095, 4096, 4097, and 8191, plus request-global position IDs across a partial final chunk and multiple exchange stages. These tests are **COMMITTED / PENDING CI**, not yet reported as passing.
- Full-context latent output is now explicitly labeled `information_flow_mode="BIDIRECTIONAL_EVIDENCE"` in both execution paths. This makes the current semantic limitation machine-readable; it does not implement `CAUSAL_SEQUENCE`.

Current state:
- 4095 clamp removal: **IMPLEMENTED CANDIDATE**.
- Separate active-window / absolute-position configuration: **IMPLEMENTED CANDIDATE**.
- Long-position numerical tests: **COMMITTED / PENDING CI**.
- RoPE policy comparison and 614K quality: **PROPOSED / NOT MEASURED**.
- PICE causal prefix flow: **NOT IMPLEMENTED**.
- Full acceptance: **OPEN**.


## 13. PR #71 follow-up implementation and compatibility checks (2026-12-16)

Source branch now includes these additional candidate changes beyond §12:

- `max_position_embeddings` must be at least `max_seq_len`; invalid configs fail validation.
- A real one-token attention forward at absolute position 614,400 is tested against a 614,401-position capacity, with explicit rejection at 614,401.
- A real two-layer attention forward/backward test covers positions 4,095, 4,096, 4,097 and 8,191, including finite states/loss/gradients.
- Full-context tests inspect request-global positions across chunk boundaries, multiple exchange stages and a partial final chunk.
- Legacy checkpoint configs without `max_position_embeddings` infer their former capacity from `max_seq_len`; loading into a model with a larger non-parametric RoPE capacity is allowed, while the active window and all other architecture fields must still match.
- The root typed-record encoder is order-aware: valid-token ordinal positions condition an RMSNorm + two-layer GELU MLP residual before masked mean. The final projection is zero-initialized so initial behavior remains exactly the previous masked-mean representation. An order-sensitivity and left-padding-invariance test is included.
- Full-context outputs now declare `information_flow_mode=BIDIRECTIONAL_EVIDENCE` on both execution paths.

Current PR #71 HEAD at this update: `6b9679951961e8f261ae3289168fc1d06c7d844e`. Exact-head workflows are pending; no passing CI is claimed. The 614,400-position test establishes numerical execution only. Original RoPE at 614K is not quality-validated; R0/R1/R2/R3 scaling comparison and heldout long-distance evaluation remain open. The causal PICE path remains unimplemented.


## 14. Executable PICE causal-prefix design (PROPOSED; not implemented)

The current request-global reducer/broadcast path remains `BIDIRECTIONAL_EVIDENCE`. Do not add a boolean flag that merely labels the same tensor flow as causal. A causal path needs a different state topology and execution contract.

### 14.1 State topology: prefix state, not one request-global bank

Let chunks be (C_0, C_1, \ldots, C_{N-1}), ordered by source-token position. At layer stage (s), define incoming prefix state (Z_{s,i}) for chunk (i):

- (Z_{s,0}) is the learned empty-prefix state.
- Chunk (i) may read only (Z_{s,i}), its own source tokens under the normal within-chunk causal mask, and permitted non-sequence conditioning.
- After processing chunk (i), a compressor/reducer creates summary (U_{s,i}) from that chunk's eligible hidden states.
- A causal state transition updates (Z_{s,i+1}=F_s(Z_{s,i},U_{s,i})).
- (U_{s,i}) is unavailable to chunk (i) itself; it becomes eligible only for strictly later chunks.

This gives a prefix scan over chunks. The implementation may use a sequential scan first; any parallel scan optimization must be proven equivalent to the sequential reference.

### 14.2 Token-level eligibility and target alignment

For next-token training, a summary derived from source interval ([a_i,b_i)) may condition only target positions (t ge b_i), subject to the model's exact shift convention. It must never condition a target whose prediction input is inside the summarized interval. Record for every summary:
- source token interval and byte interval;
- source-valid-token count;
- first legal target position;
- layer stage and summary version.

Partial final chunks, padding and empty chunks must preserve the same eligibility rule. Padding never contributes to summary content or prefix advancement.

### 14.3 API separation

Keep the existing bidirectional function as an explicitly named evidence-context path. Add a separate causal entry point, e.g. `forward_causal_sequence(..., information_flow_mode="CAUSAL_SEQUENCE")`, with:
- per-chunk incoming prefix states (not a broadcast request-global latent);
- explicit chunk order and source intervals;
- causal within-chunk attention;
- summary source/target eligibility metadata;
- no future-chunk tensors passed to the reducer for an earlier prefix state.

Reject unknown modes. Do not silently route `CAUSAL_SEQUENCE` to the current bidirectional implementation. Return the declared mode in outputs and training/checkpoint metadata.

### 14.4 Required negative and equivalence tests

1. **Future perturbation:** modify only chunk (C_j) and later. For every (i<j), causal-mode hidden states and logits for chunk (C_i) must remain bitwise equal where deterministic kernels permit, otherwise within a documented numerical tolerance.
2. **Prefix equivalence:** running the first (k) chunks alone must match the first (k) chunks of a longer run, with identical model state, positions and masks.
3. **Summary eligibility:** perturb a chunk's content and prove its own outputs do not change through its own summary; only later chunks may change.
4. **Batching invariance:** changing chunk microbatch size, padding shape or final-chunk length cannot change any valid prefix output.
5. **Gradient isolation:** loss on an earlier prefix must have zero gradient contribution from future-chunk input embeddings/summary paths.
6. **Reference equivalence:** compare sequential prefix scan with any optimized scan implementation.
7. **Cache parity:** causal chunk prefill/decode must preserve the existing physical KV append-offset contract independently of semantic position IDs.

### 14.5 Compute and memory implications

The first correct implementation is expected to process chunk prefixes sequentially per layer stage, which may reduce parallelism. Benchmark this cost against the invalid shortcut of global broadcast; do not compare only wall-clock time without matching causal correctness. Store only the prefix states needed by later stages, and report their bytes separately from token hidden states, KV cache, reducer activations and temporary workspaces.

### 14.6 Promotion gate

The causal path remains `PROPOSED` until the API is separate, all negative/equivalence tests pass, autoregressive next-token training uses only this path, and held-out next-token loss plus long-range task quality are measured. A passing unit test alone does not establish language quality.


## 14. Full-context partial-chunk and non-periodic position path audit

The full-context implementation now has one shared `_position_ids_for_chunks` helper used by both periodic-exchange and non-periodic chunk/microbatch execution. It constructs request-global positions in the same `[chunk, batch]` flattening order as hidden states. In a partial final chunk, only padding slots reuse the last real token position; valid positions are never clamped. Both paths pass explicit positions into model attention.

A further preflight check now rejects a full-context tensor whose sequence length exceeds `max_position_embeddings` before model execution. The 600KiB ingress-only CountingModel fixture explicitly declares a 1,000,000-position capacity, avoiding accidental conflation of its synthetic coverage count with the model's real RoPE capacity.

Regression added: a real model executes a 19-token context at exact capacity 19 with chunk size 8 in both periodic and non-periodic modes, including masked positions in the partial final chunk; a 20-token valid request is rejected before chunk execution. This remains pending exact-head CI.
