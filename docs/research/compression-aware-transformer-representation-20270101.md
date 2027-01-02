# Compression-aware Transformer representations for ADGI

Status: research design only. No model change, training run, compression gain, or language-quality claim is made by this document.

## Motivation

Context compression should be treated as a representation-learning problem, not merely as a KV-cache storage optimization. The target is to transform a growing history into a smaller state that preserves the information needed by future prediction and task execution.

This direction is separate from the current Unicode interaction-embedding experiment. The latter changes how Unicode fallback codepoints are represented at the Transformer input. This proposal studies how contextual state is retained and updated inside the Transformer. Combining both changes in one experiment would confound their effects.

## Three distinct compression targets

Do not conflate these targets:

1. **KV-cache compression**: compress or evict per-layer attention keys and values. This primarily changes inference memory and attention cost.
2. **Hidden-state/context-token compression**: map a span or group of contextual representations to fewer learned state vectors. This changes the information presented to later Transformer computation.
3. **Input/code compression**: represent the original text with fewer code units. This changes sequence length before the Transformer and belongs to the fixed-width code/codec research.

A result on one target is not evidence for another. Report actual bytes and end-to-end latency for the target being studied.

## Research hypothesis

A Transformer trained with a constrained contextual-state channel can learn representations that are more compressible while preserving future predictive utility, compared with a model trained on full context and compressed only after training.

The hypothesis is falsifiable: compression-aware training may fail to outperform post-hoc compression at equal effective memory, compute, and training-token budgets.

## Proposed mechanism: learned state bottleneck

For a context span with hidden states H = [h_1, ..., h_n], a learned compressor produces Z = C(H) with m < n state vectors. A downstream continuation model predicts future tokens using Z and the uncompressed recent suffix.

The compressor must be causal: a compressed state for a span may depend only on tokens available before the continuation being predicted. Training examples must prevent future-token leakage through span boundaries, masks, cached teacher states, or preprocessing.

The first implementation should use a small fixed number of learned state slots per span. Avoid introducing semantic token classes, hand-authored memory categories, or a fixed partition of the codebook. If learned importance metadata is later added, it must remain open-ended and auxiliary.

## Training objective

Use a full-context teacher path and a compressed student path initialized from the same from-scratch ADGI model. No third-party pretrained weights are required.

Candidate objective:

L = L_next + lambda_distill * KL(p_teacher || p_student) + lambda_recover * L_recover + beta * L_budget

- L_next: next-code prediction loss on future continuation tokens.
- KL: teacher/student predictive-distribution agreement on the same future positions. Teacher context must be strictly causal and detached.
- L_recover: optional reconstruction of selected span information. This is auxiliary; exact reconstruction must not become a loophole that stores the whole span in a nominally compressed side channel.
- L_budget: penalty or hard constraint on actual compressed-state storage.

The first baseline should omit L_recover and test whether next-code prediction plus distillation is sufficient. Add reconstruction only as a separately ablated factor.

The budget must be measured in serialized bytes, including scales, quantization metadata, indexes, alignment, and any per-span headers. A reduction in state-slot count alone is not a compression result.

## Experimental matrix

At minimum, compare under paired seeds and document-disjoint splits:

1. Full-context baseline: no compression.
2. Post-hoc compressor: train the base model normally, then fit/use the compressor.
3. Compression-aware training: train the compressor and student jointly under the same state budget.
4. Random-slot or random-span control: same nominal capacity without learned content selection.
5. Fixed-window baseline: retain the recent suffix with no learned memory.

Use the same tokenizer/codec, model trunk, initialization per seed, optimizer family, training documents, future prediction targets, and training-token budget wherever the comparison permits. Explicitly report any unavoidable mismatch.

Run separate experiments for KV-cache compression and hidden-state bottleneck compression. Do not combine them in the first study.

## Evaluation

Primary outcomes:

- held-out next-code NLL and bits per original UTF-8 byte;
- task/continuation quality on document-disjoint held-out data;
- exact fact/constraint retrieval from earlier context after long intervening spans;
- robustness to multiple later questions about the same earlier context;
- actual serialized memory bytes at each target compression ratio;
- prefill latency, decode latency, throughput, peak memory, and measured compute.

Report quality-versus-bytes curves, not a single compression ratio. Include multiple paired seeds, per-seed deltas, mean, dispersion, confidence intervals, and sample counts. Report short/long context and language subsets separately.

A compressor that preserves next-token loss but loses facts needed by later questions has not solved the memory problem. A compressor that reduces bytes but increases total latency has not demonstrated end-to-end efficiency.

## Staged execution and stop conditions

1. **Specification and leakage audit**: formalize span boundaries, causal masks, teacher/student targets, byte accounting, and checkpoint format. Write tests for no future leakage and exact budget accounting.
2. **Minimal mechanism**: implement a research-only bottleneck behind an opt-in flag. Keep the default model path and existing checkpoints unchanged.
3. **Correctness tests**: test causality, batch/document isolation, gradients, serialization roundtrip, deterministic resume, and exact byte accounting.
4. **Data gate**: do not run a formal language experiment until the repository's real-corpus intake has accepted sources with per-document provenance and license review.
5. **Paired experiment**: run the matrix on the approved corpus, with multiple seeds and fixed compute/token budgets.
6. **Decision**: promote only if quality-versus-bytes improves consistently and end-to-end costs are measured. Otherwise retain as research-only or reject.

Stop if there is evidence of future leakage, hidden side-channel storage, non-reproducible byte accounting, or gains that disappear under matched budgets.

## Relationship to current ADGI work

- Keep the fixed-width natural-language code and Unicode fallback research independent.
- Keep the current interaction-aware Unicode embedding opt-in; do not change its default or mix it into the first compression experiment.
- Do not treat KV-cache compression as input-token compression.
- Do not claim language ability from synthetic unit tests.
- The current corpus intake is not yet sufficient for a formal real-language training claim; the data gate above is mandatory.

## Literature anchors

- Dynamic Memory Compression: Retrofitting LLMs for Accelerated Inference, ICML 2024. Learns different KV compression ratios across heads/layers; reports up to about 3.7x throughput improvement in its evaluated setup.
- Compressed Context Memory for Online Language Model Interaction, ICLR 2024. Recursively compresses KV state for growing online context; reports 5x smaller context memory in its setup.
- Pretraining Context Compressor for Large Language Models with Embedding-Based Memory, ACL 2025. Pretrains a decoupled embedding-based compressor using reconstruction and completion objectives; evaluates 4x and 16x compression settings.
- Core Context Aware Transformers for Long Context Language Modeling, ICML 2025. Groups context and dynamically pools tokens into core representations.

These results motivate the question but are not directly comparable: they use different models, tasks, compression targets, and hardware. Their reported ratios must not be treated as expected ADGI gains.


## Minimal implementation status (2027-01-01)

A research-only module now exists at `adgi/experimental_context_bottleneck.py`:

- `LearnedContextBottleneck` maps each input row from `[batch, context_length, d_model]` to a fixed `[batch, num_slots, d_model]` memory using learned queries and cross-attention.
- A boolean validity mask prevents masked positions from contributing.
- Batch rows are processed independently.
- The API accepts contextual states only; it does not accept continuation targets, raw text, or a separate payload channel.
- The module is not connected to the production/native language-model path and does not change default model behavior.
- `update_memory(previous_memory, new_context_states)` concatenates prior fixed-slot memory with newly available context and recompresses to the same slot count. It does not mutate either input and supports repeated updates.
- Recursive updates now expose a controlled query-strategy ablation: `query_mode="static"` retains the original learned global slot queries; `query_mode="memory_conditioned"` uses the previous memory slots as the next update's queries. The latter gives each slot a state-dependent query anchor across updates, which may help preserve slot identity, but can also entrench earlier allocation errors or make new information harder to incorporate. Neither outcome is established yet.
- The update API validates shape, batch, device, dtype, and optional new-context masks. Prior memory slots are always readable; masked new-context positions are excluded.
- Repeated updates can accumulate information loss. Fixed output shape is not evidence that earlier facts remain recoverable.

Focused tests in `tests/test_experimental_context_bottleneck.py` cover output shape, mask invariance, batch isolation, gradient reachability, strict state-dict roundtrip, invalid inputs, repeated fixed-shape updates, new-context mask isolation, and gradients through both prior and new state.

The initial one-shot bottleneck test suite passed in dedicated GitHub Actions run [53109807718](https://github.com/hkm665/ADGI-1.0/actions/runs/53109807718). The recursive-update implementation and its 5 additional tests passed in [53109934850](https://github.com/hkm665/ADGI-1.0/actions/runs/53109934850): 12 tests ran, all successful. The two-mode query-strategy ablation and its 3 new tests passed in [53110234606](https://github.com/hkm665/ADGI-1.0/actions/runs/53110234606): 15 tests ran, all successful. A third, memory-gated update rule has since been added with tests for blending behavior, gate gradients, and parameter-count matching; its CI result is pending. This validates interface behavior, shape preservation, mask handling, batch isolation, gradient flow, and distinct query paths, but does not test factual retention across repeated updates. The module still does not implement serialization, quantization, exact byte-budget enforcement, or a training objective. It therefore makes no compression-ratio, memory-saving, speed, or language-quality claim.

The caller-side causal contract remains essential: only pass a context span ending before the prediction target. The module cannot infer or verify the temporal meaning of arbitrary hidden-state tensors.


## Recursive update query-strategy ablation (2027-01-01)

The recursive update interface now supports three update strategies in the same module and with the same total parameter count and fixed slot count. **This is not an active-parameter-matched ablation**: different strategies activate different subsets of those parameters, so total parameter equality alone does not establish equal effective capacity or equal optimization exposure.

1. **Static queries**: every update uses the same learned global slot queries. This is the original implementation and remains the default for backward compatibility.
2. **Memory-conditioned queries**: the previous memory vectors are used as the queries when recompressing previous memory plus new context. This creates a recurrent, slot-specific query anchor. It may stabilize slot roles, but may also lock in stale allocations or reduce plasticity for newly arriving information.
3. **Memory-gated update**: uses memory-conditioned queries to form a candidate, then applies an elementwise learned gate to blend the previous memory and candidate: (M_{t+1}=g\odot M_t+(1-g)\odot\hat M_{t+1}). The gate parameters are instantiated in every mode so parameter counts match; they are only active in this update mode. This exposes an explicit retention/plasticity control, but does not guarantee that the learned gate will make a useful trade-off.

Focused tests verify distinct paths, gradients through old memory and new context, gradients through the gate, identical total parameter counts, and the strategy-specific active-parameter sets (the static slot queries are unused by the two recurrent-query modes; the update gate is unused outside memory-gated mode). These are interface/gradient tests only. They do not show that any strategy remembers facts, handles contradictory updates, or outperforms a full-history baseline. The default remains static until a trained, controlled retention study provides evidence.

### Required next experiment before selecting a strategy

Train both strategies from the same initialization and on identical sequential context streams. Use document-disjoint held-out sequences with facts introduced at known update indices, distractor-only updates, explicit later corrections, and delayed probes. Keep slot count, model width, optimizer steps, training tokens, and serialized memory budget matched. Compare exact retrieval accuracy by fact age, update count, correction adoption, false recall, and new-fact acquisition. Include full-history, static-query, memory-conditioned-query, fixed-window, and random-slot controls. Measure actual serialized bytes and update FLOPs/latency. Report paired per-seed deltas and confidence intervals. Until the compressor is trained on approved real data, synthetic streams are diagnostic only and cannot support a language-capability claim.


### Gated retention/plasticity update rule (2027-01-01)

A third research ablation, `query_mode="memory_gated"`, has been added. It first computes a candidate using previous-memory-conditioned queries, then interpolates the previous state and candidate with a learned elementwise gate. The gate module is instantiated in every mode, so static, memory-conditioned, and memory-gated configurations have the same parameter count. The gate is active only in memory-gated updates. The new tests cover distinct outputs, gradients to old memory/new context/gate parameters, and equal parameter counts. This is still untrained: it does not establish retention, correction behavior, compression savings, or improved prediction quality.


### Parameter participation caveat (2027-01-01)

The three runtime modes share one parameterized module, but their active trainable subsets differ. Static mode uses the learned global slot queries and does not use the update gate. Memory-conditioned mode uses prior-memory queries, so the learned global slot queries are not on that forward path; it also does not use the update gate. Memory-gated mode uses prior-memory queries and the gate, but not the global slot queries. A regression test now checks these gradient-presence expectations. Consequently, report (a) total parameter count, (b) active parameter count/identity, (c) optimizer-state and gradient exposure, and (d) measured FLOPs separately. Do not describe the modes as fully parameter-matched; a future capacity-controlled study must either match active capacity or explicitly account for this difference.


## Compression-aware distillation objective prototype (2027-01-01)

Added research-only loss helper at `adgi/experimental_compression_objective.py`:

- Student next-token cross-entropy is computed only at valid target positions.
- A full-context teacher distribution is distilled into the compressed-context student with temperature-scaled KL divergence, using detached teacher logits.
- The total objective is `L_next + lambda_distill * T^2 * KL(p_teacher || p_student)`.
- The helper returns total, next-token, and distillation components separately for logging and ablation.
- It validates shape, dtype, device, mask, temperature, and loss-weight contracts.

This is loss plumbing, not a trained compressor or a completed teacher/student training pipeline. The caller must provide teacher and student logits for exactly the same future positions, with the teacher seeing the approved full context and the student seeing only the causally valid compressed memory. The helper cannot enforce those semantic contracts itself.

No artificial slot-count penalty is included. A slot count is not a physical byte budget: dtype, quantization, metadata, serialization format, and any auxiliary state all affect actual storage. A budget penalty should be introduced only alongside measured serialized bytes and a clearly defined storage format.

Seven focused unit tests cover finite loss components, student-only gradient flow, identical-logit KL behavior, masked-position invariance, zero-weight behavior, and invalid inputs. These tests validate the loss calculation only; they do not demonstrate improved retention, prediction quality, or compression.


### Synthetic key/value retention diagnostic scaffold (2027-01-01)

A runnable diagnostic has been added at `scripts/experimental_memory_retention_diagnostic.py`. It trains the bottleneck and a small query reader end-to-end on sequential synthetic key/value facts, then measures delayed retrieval on independently generated held-out episodes. It compares the three update modes and emits per-seed MSE, value cosine similarity, total parameter count, and parameters receiving gradients. The dedicated CI workflow runs only a tiny smoke configuration to validate the execution path; that smoke run is not a performance experiment.

Interpretation limits:
- This is a controlled mechanism diagnostic, not natural-language training or evidence of semantic memory.
- It uses synthetic random key/value vectors and a small reader, not the ADGI Transformer encoder/decoder.
- Modes have equal total parameter counts but different active parameter subsets; the script reports both and does not claim full capacity matching.
- A proper comparison still needs paired multi-seed runs, a budget-matched full-history baseline, fixed-window and random-slot controls, correction/adversarial episodes, serialized-byte accounting, and measured update FLOPs/latency.
- Do not promote a mode based on the CI smoke test. Treat results as exploratory until those controls are implemented and run.


### Native Transformer read-only memory-prefix path (2027-01-01; CI passed)

The native code encoder now accepts optional `memory_states` with shape `[batch, slots, d_model]`, and the language-model forward method passes this through without changing the default no-memory path.

The attention mask enforces the intended causal boundary:

- Memory slots may attend to other memory slots, because the supplied memory is assumed to have been computed entirely from an earlier context span.
- Memory slots are blocked from attending to any continuation code position.
- Each continuation code position may attend to every memory slot and only its own causal code prefix.
- The encoder returns continuation-code states only, preserving target alignment for the existing joint next-code objective.

Memory slots are prepended as hidden states, not converted back into code IDs. The API validates batch, width, device, dtype, non-empty slot count, and rejects memory-prefix use with a non-causal encoder. It does not itself prove that caller-supplied memory was derived from an earlier span; that remains a caller-side data-boundary contract.

A focused test module, `tests/test_experimental_native_memory_prefix.py`, checks that memory affects continuation states, later continuation codes cannot affect earlier continuation states, the native joint objective accepts the memory path, and invalid/non-causal inputs are rejected. Dedicated research CI run [53126095828](https://github.com/hkm665/ADGI-1.0/actions/runs/53126095828) passed all 43 experimental tests and the synthetic diagnostic smoke test. This establishes the causal memory-prefix interface, not learned retention or quality improvement.


### Native teacher/student training-step integration (2027-01-01; CI pending)

An opt-in helper now exists at `adgi/experimental_native_compression_training.py`. Given shifted input/target code sequences and a context/continuation split, it:

1. Runs the full causal teacher over the complete input sequence with gradients disabled.
2. Sends only teacher hidden states strictly before the split to the learned context bottleneck.
3. Runs the student on continuation input codes with compressed memory slots as read-only causal prefix states.
4. Computes the native ADGI joint next-code loss and the factorized native-code chain-rule KL against teacher continuation states.
5. Returns the total and per-factor losses plus memory states for diagnostics.

The teacher's individual train/eval flags are restored after the no-gradient pass. The helper explicitly rejects shared teacher/student instances and invalid split boundaries. The teacher hidden states are detached before compression; gradients are intended to update the compressor and student only. The caller remains responsible for choosing document-safe splits, preparing shifted targets, and applying optimizer steps/checkpointing.

Focused tests in `tests/test_experimental_native_compression_training.py` cover finite losses, gradient routing, teacher mode restoration, and the key leakage invariant: changing continuation codes after the split must not change the compressed memory. Research CI run 49 is pending. This is one training-step helper, not a full trainer, not a trained experiment, and not evidence of improved language quality or compression efficiency.


### Training-step gradient-routing correction (2027-01-02; rerun pending)

The first training-step CI attempt (run `53126490465`) executed 46 tests: 45 passed and the compressor-gradient assertion failed. Inspection showed the bottleneck call had accidentally been placed inside the teacher's `torch.no_grad()` scope. That froze the compressor as well as the teacher, contradicting the intended optimization boundary. The helper now detaches teacher context states inside the no-gradient scope, restores the teacher's per-module training flags, and invokes the compressor outside `no_grad`. The training-step test explicitly checks that student and compressor gradients exist while teacher gradients remain absent.

The PR path filters were also corrected to include the new training helper and its test for both push and pull-request events. The fix is committed, but no post-fix CI run has yet been returned; gradient routing therefore remains unverified until that run completes.



### Exact-byte quantized memory serialization prototype (2027-01-02; CI pending)

Added `adgi/experimental_memory_serialization.py` as a research-only storage path:

- Per memory slot, quantizes float32 values symmetrically to signed int8 using one float32 scale.
- Serializes a versioned header, all per-slot float32 scales, and the int8 payload.
- Deserialization validates magic/version, dimensions, exact blob length, and finite positive scales.
- The reported storage size is `len(serialized_blob)`, so header and scale overhead are included rather than inferred from slot count.
- The format currently targets uncompressed int8 memory with per-slot scales. It does not include entropy coding, GPU transfer costs, checkpoint container overhead, or end-to-end latency.

The format's current byte count is:
`17-byte header + 4 * batch * slots scale bytes + batch * slots * d_model int8 payload bytes`.

Focused tests check exact length, roundtrip identity of quantized values/scales, bounded quantization error, zero-valued slots, and corrupted/non-finite input rejection. This is a storage-accounting primitive only; it is not evidence that compressed memory retains enough information for language tasks. Next step is to connect this serialized representation to the memory-prefix evaluation and compare quality at equal serialized-byte budgets.


A follow-up integration test now round-trips quantized memory through the versioned byte format, then supplies the decoded float memory to the native ADGI Transformer memory-prefix path. It checks exact serialized length, deterministic decode, finite model states, and equality of repeated inference from the same decoded memory. This verifies the serialization-to-model interface, not retention quality or a quality/bytes trade-off. The integration test is included in the native memory-prefix test module and is pending CI.


### Recurrent int8 storage-budget diagnostic

The synthetic key/value retention diagnostic now accepts `--storage-format int8|fp32`. In int8 mode, every recurrent update uses straight-through fake quantization: the forward pass sees dequantized int8 values while gradients pass to the floating-point bottleneck. Held-out memory is serialized and decoded from the actual versioned byte blob before retrieval. The output reports exact total serialized bytes, amortized bytes per example, fp32 payload bytes, fp32-to-stored ratio, and the maximum quantization error measured before rounding.

All three update modes in a run share the same slots, width, and storage format. The fp32 arm counts tensor payload bytes only; it is a payload baseline, not a byte-identical container-format comparison. Run both formats with identical seeds/settings to estimate the quantization effect. This remains a synthetic key/value diagnostic, not language-model evidence. Full-history, fixed-window, and random-retention baselines remain unimplemented and are required before drawing broader memory-efficiency conclusions.


The research CI now runs a paired pilot on the GitHub-hosted runner: 50 training steps, 6 recurrent updates, 2 memory slots, batch size 32, and seeds 1729/2718/31415, separately for fp32 and int8. Both reports are saved as a workflow artifact. The smoke test is still separate. This pilot is intended to reveal whether quantization changes synthetic delayed-retrieval behavior at a measured byte cost; it is not a full statistical benchmark or language-model evaluation. Results must be inspected before any claim about retention or efficiency.


#### First paired cloud pilot result (2027-01-02)

GitHub Actions PR run `53244149578` completed successfully. The pilot ran 50 training steps, 6 recurrent updates, 2 slots, batch size 32, and three matched seeds (1729, 2718, 31415) for each of the three update modes under fp32 and int8 storage. All 51 focused tests passed; the diagnostic smoke test and paired pilot completed; the two JSON reports were uploaded as artifact `18442874468` (ZIP SHA-256 `922b4de7854b38a737f07e1ea549d5fa1ef9ef52b8df8c22d82427cc62559c34`). The 18 per-seed result rows were also saved to `experiments/adgi_model_output/memory_retention_byte_budget_pilot_20270102.json`.

| Update mode | fp32 mean held-out MSE | int8 mean held-out MSE | fp32 mean cosine | int8 mean cosine |
|---|---:|---:|---:|---:|
| static | 1.00607 | 1.00610 | 0.04002 | 0.03981 |
| memory_conditioned | 0.99876 | 0.99882 | 0.09001 | 0.08961 |
| memory_gated | 0.99542 | 0.99550 | 0.11145 | 0.11096 |

For this batch/shape, fp32 stores 256 payload bytes per example; int8 uses 18,449 bytes for the full batch, or 72.07 amortized bytes per example including header and scales: 3.552x lower storage. Mean paired int8-minus-fp32 MSE deltas were +0.000036 (static), +0.000054 (memory-conditioned), and +0.000081 (memory-gated); mean cosine deltas were -0.000212, -0.000401, and -0.000484 respectively.

Interpretation: in this small synthetic pilot, int8 caused only small average changes in delayed key/value retrieval while reducing the serialized memory payload by about 3.55x. This is not a universal compression ratio (the header is amortized over a batch), not proof of no quality loss, and not language-model evidence. Three seeds and 50 steps are insufficient for a firm conclusion. The current diagnostic still lacks full-history, fixed-window, and random-retention baselines, plus latency/throughput and GPU memory measurements.
