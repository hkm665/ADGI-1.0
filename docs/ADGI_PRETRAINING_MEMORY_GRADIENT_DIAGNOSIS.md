# ADGI pretraining memory-gradient diagnosis

Date: 2026-12-17
Status: source-audited finding; integration design required; no architecture change authorized.

## Executive finding

The supplied measurements show no evidence of vanishing gradients across the 48-layer Transformer: first-five-layer mean gradient norm 1.78 and last-five-layer mean 0.49 (ratio 3.6). Similar gradient norms in later layers do not establish functional redundancy; layer representations, gradient directions, update magnitudes and ablations are required before changing depth.

The memory-path measurements expose a more immediate training-coverage problem. A one-chunk stream has no later consumer for its memory write, so cross-chunk language-model loss cannot train that write. A two-chunk stream creates a consumer but the reported compressor/reducer gradient (~2e-4) is very small relative to the base-layer gradient (~0.5). Nonzero gradient alone is not evidence of useful memory learning.

## Source audit: default native pretraining does not train the chunk-memory path

The candidate's normal CLI path in adgi/native_pretrain.py calls build_text_dataloaders() and then train_native_transformer().

The default adgi/native_data.py TokenBlockDataset tokenizes each document and emits independent max_seq_len blocks with one-token overlap. The overlap preserves next-token targets at the block boundary, but the loader does not carry a recurrent memory state from one block to the next.

train_native_transformer() optimizes the native Transformer on those batches. This path does not instantiate LongContextCausalTrainer and does not include its chunk_compressor, memory_reducer, or causal-retrieval writer/retriever parameters. Therefore reducing max_seq_len in this loader alone would create more independent blocks; it would not activate cross-block memory training.

The separate adgi/long_context_causal.py LongContextCausalTrainer implements ordered causal chunk processing and request-local memory. It also has a local memory-compression auxiliary objective with coefficient 0.05 for memory writes, including the horizon=1 case. That objective only helps when this trainer is actually used. It is not currently wired into the default native_pretrain.py training path.

Thus the most important gap is not merely that the chunk is too large for short samples. It is that the default pretraining entrypoint trains independent token blocks and bypasses the recurrent chunk-memory trainer altogether.

## Interpretation boundaries

- The reported zero memory gradient for one chunk is expected under the current cross-chunk read contract when no memory write is materialized for a successor. It means such a sample does not train cross-chunk memory.
- The reported two-chunk gradient is a useful warning, not a universal threshold. Comparing raw gradient norms across modules is insufficient because parameter scales, loss scaling and optimizer dynamics differ.
- Similar gradient norms after layer 25 do not prove that those layers perform the same computation or that 48 layers are excessive.
- The 128K/256K token context targets belong to runtime admission and quality evaluation. They are not mandatory per-sample pretraining sequence lengths.
- Raw byte length must not be used as a proxy for token count. Chunking decisions use the frozen tokenizer's actual token IDs.

## Correct engineering response

1. Keep the 48-layer profile fixed during this investigation. Do not reduce to 12 layers or expand to 80 based on the supplied gradient norms.
2. Integrate a native pretraining mode that processes each document's token stream in order, carries request-local memory across sequential chunks, resets memory at document boundaries, and preserves exactly-once next-token target coverage.
3. Keep independent documents isolated. Batching may group independent streams, but it must not allow memory or next-token targets to cross document boundaries.
4. Support mixed document lengths. Short samples can train the base language model, but must be counted separately from memory-path training. Ensure a measurable share of training streams has at least one memory write followed by a later memory read.
5. Use actual frozen-tokenizer token lengths. Run a controlled chunk-size sweep (for example 256, 512, 1024, 2048 and 4096 tokens where feasible) rather than imposing a byte quota.
6. Compare memory loss coefficients using controlled sweeps. Do not multiply the auxiliary loss by 2,400 solely to match raw gradient norms.

## Required experiments and telemetry

- Per-document token count, chunks/document, chunk-size distribution and fraction of streams with at least one consumed memory write.
- Number of memory writes, subsequent reads, retrieved slots and percentage of target tokens whose forward pass had access to prior memory.
- Per-module gradient norm, parameter-relative update norm (learning-rate-scaled update divided by parameter norm), gradient cosine/projection between LM and auxiliary objectives, and optimizer-step confirmation.
- LM loss and memory auxiliary loss reported separately, including coefficient and normalization.
- Matched ablation: base-only versus memory-enabled, with identical data split, token exposure, order, seed, optimizer and compute budget.
- Held-out multi-chunk transfer: next-token loss with memory enabled versus disabled, memory retention/retrieval recall, evidence fidelity and cross-document leakage tests.
- Verify memory resets between documents and that held-out examples never receive gradients.

## Acceptance rule

Do not claim long-context memory was pretrained until the production pretraining entrypoint demonstrably updates the memory writer/reducer/retriever on multi-chunk streams, subsequent chunks consume those writes, and held-out memory-enabled evaluation improves over a matched memory-disabled baseline without leakage. Keep 128K/256K token-context runtime acceptance separate from pretraining acceptance.

## Review request

Doubao is asked to identify every existing memory-training entrypoint, independently verify this source audit, and return a concrete integration proposal with chunk-size and auxiliary-loss coefficient sweeps. No merge, release or deployment is authorized by this diagnostic.
## Clarification: context-prefix conditioning is trained; CMR recurrent memory is not

A further source audit distinguishes the supplied cognitive-context prefix from the separate LCSI record-state encoder/reader and from CMR recurrent chunk memory.

When `--use-cognitive-context` is enabled, `native_pretrain.py` calls `build_text_dataloaders(... include_cognitive_context=True ...)`. `CognitiveTokenBlockDataset` encodes each document's declared context records and attaches `context_input_ids` and `context_type_ids` to each text block. `collate_cognitive_token_blocks` supplies these tensors plus `context_attention_mask`. `train_native_transformer()` forwards them into `model(**prepared)` and backpropagates the language-model loss.

`NativeTransformer.forward()` embeds this prefix using the shared `token_embedding` plus `context_type_embedding`, concatenates it before the text tokens, and runs the combined sequence through the Transformer. Therefore this option trains context-prefix conditioning through the shared token embeddings, context-type embeddings and Transformer layers when context records are present.

Important limitation: `CognitiveTokenBlockDataset` does NOT emit `cognitive_state_input_ids`, `cognitive_state_type_ids` or `cognitive_state_attention_mask`, and it does not supply `cognitive_state_vectors`. Therefore this specific native-pretraining path does not call `encode_cognitive_state_records()` and does not establish training of the dedicated `cognitive_state_record_mlp` or cognitive-state cross-attention reader parameters.

By contrast, `LongContextCausalTrainer` supplies prior chunk memory as `cognitive_state_vectors` with `cognitive_state_mode="cross_attention"` to later chunks. In a multi-chunk run, the later-chunk LM objective can train the cognitive-state cross-attention reader, while the local memory auxiliary objective trains the memory writer/compressor/reducer. This trainer is still not wired into the default `native_pretrain.py` CLI.

Use these precise labels:
- Context-prefix conditioning: trained in native pretraining only when `--use-cognitive-context` is enabled and context records exist; gradients flow through token embeddings, context-type embeddings and shared Transformer layers.
- Dedicated LCSI record-state encoder/reader: not shown to be trained by `CognitiveTokenBlockDataset`; verify through an explicit batch containing `cognitive_state_input_ids` or vectors and parameter-gradient tests.
- CMR recurrent cross-chunk memory: separate `LongContextCausalTrainer` path exists; not wired into the default native-pretraining CLI.
- Native default without `--use-cognitive-context`: ordinary token-block LM training, with neither supplied context prefix nor recurrent CMR memory.

Do not regress the existing context-prefix path while integrating CMR. Keep externally supplied context-prefix conditioning, dedicated LCSI record-state encoding, and internally recurrent CMR memory as separately named and instrumented channels. Evaluate base-only, context-prefix-only, CMR-only and joint arms; add a separate LCSI record-state arm only when its input path is explicitly exercised.

## CMR objective calibration groundwork committed

The trainer now exposes `memory_aux_loss_coefficient` as an explicit finite non-negative constructor parameter (default remains 0.05), rather than a hard-coded-only constant. The coefficient is included in checkpoint identity, and the checkpoint schema is advanced to v3 so artifacts trained under different objective weights cannot be silently interchanged.

`backward_document()` now accepts independent `lm_loss_scale` and `memory_loss_scale` factors. This allows a future multi-document accumulation group to normalize next-token loss by total target tokens and memory consistency loss by total consumed memory writes, rather than accidentally weighting every document equally or comparing raw gradient magnitudes.

Regression tests cover the separate scaling contract and reject restoring a checkpoint under a different memory auxiliary coefficient before any trainer/optimizer state mutation. These are calibration primitives, not evidence that the default native-pretraining CLI is already integrated with CMR.

Next implementation step: an opt-in multi-document CMR training entrypoint should tokenize documents with the frozen artifact, reset memory at every document boundary, batch gradient accumulation across independent document streams, and report memory writes consumed by later chunks, per-module gradients, relative parameter updates, gradient cosine, and matched held-out memory-on/off loss. Keep context-prefix conditioning and any dedicated LCSI record-state path as separate optional channels.
The single-document fit/transfer experiment now exposes `--memory-aux-loss-coefficient` (default 0.05), validates it as finite and non-negative before file I/O, passes it into the trainer, and records the chosen coefficient in the report. Its end-to-end smoke fixture exercises a non-default coefficient; a negative-value regression ensures invalid sweeps fail closed. This enables controlled coefficient experiments without editing source constants.
## Multi-document CMR integration design (next implementation target)

### Data and stream contract

- Split at document/source-family level before tokenization and training. Use the same frozen tokenizer artifact for train and held-out data.
- Tokenize each document independently with BOS/EOS. Preserve its ordered token stream; do not concatenate unrelated documents into one CMR stream.
- For each document, create a fresh `LongContextCausalTrainer.backward_document()` call with no incoming memory state. This guarantees document-local memory reset.
- Short documents remain valid next-token LM examples. They contribute no CMR memory objective if they contain fewer than two predictor chunks; report them as base-LM-only examples rather than counting them as memory-path training.
- For each document with `T` tokens and chunk size `C`, predictor targets are `T-1`, chunks are `ceil((T-1)/C)`, and writes consumed by a later chunk are `max(chunks-1, 0)`. Report exact counts using tokenized lengths, never byte-size heuristics.

### Correct multi-document gradient accumulation

Group independent documents into an optimizer accumulation group. Compute group totals before backward:
- `group_targets = sum(T_i - 1)`
- `group_memory_writes = sum(max(ceil((T_i - 1)/C) - 1, 0))`

For each document i, call `backward_document()` with:
- `lm_loss_scale = (T_i - 1) / group_targets`
- `memory_loss_scale = writes_i / group_memory_writes` when the group has memory writes, otherwise zero.

The new independent scales make the group objective equivalent to token-weighted LM loss plus write-weighted memory consistency loss. `backward_document()` already applies target coverage and TBPTT normalization within each document. The optimizer steps only after all documents in the group have backpropagated; recurrent memory is never shared between them.

### Required report and experiment arms

- Run base-only, context-prefix-only, CMR-only and context-prefix+CMR as distinct ablation arms. Context-prefix conditioning and CMR recurrent memory must have separate parameter/gradient/read telemetry. Add a dedicated LCSI record-state encoder/reader arm only when the data pipeline explicitly supplies `cognitive_state_input_ids` or vectors.
- For CMR, compare memory-enabled and memory-disabled held-out loss using the same trained base Transformer weights and same token positions/targets.
- Record train/held-out token-length distributions, chunks/document, consumed writes, subsequent reads, targets predicted with prior memory, memory auxiliary loss, LM loss, per-module gradient norm, gradient cosine between LM and memory objectives, parameter-relative update, optimizer steps and hardware throughput.
- Ensure held-out documents never receive backward; ensure no memory crosses document boundaries; verify exactly-once target coverage including chunk boundaries.
- Bind tokenizer fingerprint, tokenizer metadata, corpus/split fingerprint, chunk size, backend, memory dimensions, TBPTT horizon, memory auxiliary coefficient and optimizer configuration into the checkpoint identity. Use the v3 `LONG_CONTEXT_CAUSAL_LM` checkpoint contract.

### Efficiency sequencing

First implementation should prioritize correctness with independent per-document streams and grouped gradient accumulation. Measure tokens/sec, peak memory and step time before optimizing. Then introduce length-bucketed multi-stream batching only with explicit per-row recurrent state, active-row masks, and proof that padding or another document cannot affect any stream. Do not use naive packed segments as a substitute for recurrent memory.

### Acceptance

CMR is considered integrated into pretraining only when the production-selected entrypoint actually invokes the recurrent trainer, multi-chunk writes are consumed by later chunks, CMR parameters receive finite nonzero gradients and measurable optimizer updates, the held-out memory-enabled arm improves over its matched no-memory arm, and document isolation/target-coverage tests pass. A merely nonzero gradient or a lower training loss is not sufficient.