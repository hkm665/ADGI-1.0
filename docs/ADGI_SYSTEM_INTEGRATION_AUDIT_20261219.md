# ADGI system integration audit — 2026-12-19

## Audit identity and evidence boundary

- Code-bearing candidate reviewed: `dbe29b4818e6cf4957d558136aeba60821389398`.
- Current PR #133 branch when this audit was refreshed: `960938f29d445e0f48cbad06b3cb1ea87ff8b93f`; the last code-bearing snapshot reviewed below remains `dbe29b4818e6cf4957d558136aeba60821389398`.
- PR #133 remains Draft/open and unmerged.
- At the code-bearing SHA, Package Build `50384764225`, Native Transformer `50384764498`, and Test suite `50384764130` succeeded. On exact HEAD `960938f`, Native Transformer `50407022437` is in progress; Package Build `50407022803` and Test suite `50407022501` are pending. See the integration ledger for the latest evidence status.
- This is a source and test-coverage audit, not a claim that the model has been trained or that long-context semantic capability has been qualified.

## Status vocabulary

- **Implemented** — source code exists.
- **Callable** — a public API, CLI, or workflow can invoke it.
- **Integrated** — it participates in a coherent training or inference path.
- **Tested** — the named behavior has automated test coverage on a stated code revision.
- **Qualified** — the complete declared acceptance protocol, real artifacts, and independent held-out quality gates pass.

These states are not interchangeable.

## Native Transformer and cognitive-state integration

| Area | Verified implementation | Boundary |
|---|---|---|
| Canonical Transformer | Native Transformer implementation has a 48-physical-layer baseline; the Native workflow includes canonical-profile and numerical tests. | A tested architecture is not a trained general-purpose language model. 80-layer configurations remain research-only. |
| Tokenizer | Byte-level BPE tokenizer supports training, encoding, decoding, and metadata reconstruction. | Production corpus coverage, provenance, quality, and binding to a qualified trained checkpoint remain to be demonstrated. |
| LCSI training input | `native_training._prepare_batch()` accepts cognitive-state vectors and typed cognitive-state token records; `train_native_transformer()` passes them to the model. | This confirms the training input path exists; it does not prove that learned gates use memory effectively on natural-language tasks. |
| LCSI Transformer integration | Transformer layers contain cognitive-state projections, gates, and cross-attention paths. Both pooled and cross-attention modes are supported. | Learned benefit requires controlled ablation and independent held-out evaluation. |
| Training lifecycle | Tests cover typed LCSI records, cross-attention backpropagation, checkpoint save/restore, resumed generation, and source-reviewed replay samples. | Small-scale synthetic tests do not establish large-corpus training quality or broad generalization. |

## Causal memory: two real paths, one remaining integration gap

### Inference-side window memory

- `CausalMemoryRuntime` is a differentiable PyTorch neural-memory module with explicit state, retrieval, write operations, and causal parent-record relationships.
- `LongContextRuntime` calls the memory module while processing successive bounded windows; later windows can retrieve earlier-window memory.
- The runtime stores session state in instance-local dictionaries such as `_session_memory_states`, `_session_positions`, and `_session_memory_evidence`.
- This is state continuity within a runtime instance, not durable cross-process persistence.
- The request-processing path runs under inference mode and sets the memory module to evaluation mode. It is not a gradient-producing training trajectory.

### Joint training-side path

- `LongContextCausalTrainer` supports both `latent_reducer` and `causal_retrieval` backends.
- For `causal_retrieval`, it retrieves prior state before processing the current chunk, supplies retrieved vectors through the Transformer's cognitive-state cross-attention path, and writes current-chunk memory for later chunks.
- The trainer places the Transformer and neural memory module in one trainable module, supports TBPTT, and saves/restores memory and optimizer state.
- Tests cover short-sequence joint training, nonzero memory-parameter gradients, and checkpoint lifecycle.

### Multi-document runner integration — wired; exact-HEAD verification pending

The multi-document runner now exposes both `latent_reducer` and `causal_retrieval` backends:

1. CLI configuration includes `memory_backend`, `causal_retrieval_slots`, and `causal_temporal_decay`.
2. State digest/layout handles both tensor state and structured `CausalMemoryState`; byte hashing uses pure PyTorch and does not require NumPy.
3. Each document receives an explicit fresh empty state for its selected backend. The reset audit hashes that concrete state and verifies no prior document state is injected.
4. The run report records backend, slots, temporal decay, structured field layouts and per-document observations. The existing checkpoint v4 identity already pins backend, memory slots, causal retrieval slots, temporal decay, chunk size, gradient horizon and objective settings.
5. New end-to-end smoke coverage exercises both backends, structured-state layout/digest, document reset isolation, checkpoint creation and backend identity fields.

Remaining qualification:
- Exact-current-HEAD test and Native Transformer workflows have not yet completed.
- The runner test asserts saved checkpoint identity, while the trainer's existing test suite covers checkpoint restore; a full runner-level causal-retrieval resume round-trip remains a useful additional integration test.
- No multi-seed real-corpus held-out result yet establishes that causal retrieval improves over the matched memory-off or latent-reducer baselines.

The former runner wiring gap is now implemented. This is an integration milestone, not evidence that the causal-retrieval backend improves long-context semantic generalization.

## Long-context execution and actual capability

- `context_budget.py` defines token-based request budgeting and output reserve.
- `LongContextRuntime.process_request()` checks the canonical serialized request before model execution.
- The canonical 48-layer configuration currently uses bounded active windows of 4,096 tokens. Windows execute the physical Transformer layers; window boundaries do not become one dense global-attention sequence.
- Cross-window causal memory can carry selected information forward, but this does not prove arbitrary long-range semantic dependency preservation.
- 128K tokens is the first stable end-to-end acceptance milestone. 256K tokens is the formal first-generation design target; larger scales remain research.
- Budget calculations and bounded window processing exist. A trained-checkpoint, production-tokenizer, end-to-end 128K held-out semantic evaluation has not been demonstrated; therefore 128K capability is not yet qualified. The 256K target is not yet qualified either.

## Model and release readiness

- The Native Transformer, training pipeline, LCSI, causal-memory components, tokenizer, and package build path are implemented.
- No production-quality trained model checkpoint is currently qualified or included in the Alpha.89 candidate package.
- Synthetic variable-binding and composition experiments provide mechanism evidence only. They are not natural-language generalization evidence.
- PR #133's candidate wheel/sdist artifact is a software package, not a trained-model package.
- The current candidate remains Draft; no merge, formal release, PyPI publication, or deployment is claimed.

## Public API naming ambiguity

The repository contains two distinct classes named `CausalMemoryRuntime` in different modules:

- `adgi/causal_memory.py`: SQLite-backed persistent evidence memory.
- `adgi/causal_memory_runtime.py`: differentiable PyTorch neural memory module.

The top-level `adgi` export currently resolves to the SQLite-backed class. This creates a public API naming ambiguity. A compatibility-preserving resolution should introduce explicit public names (for example, `PersistentCausalMemory` and `NeuralCausalMemoryRuntime`) while retaining a documented deprecation/compatibility path; do not silently swap the existing top-level symbol.

## Next acceptance work

1. Complete structured-state support in the multi-document CMR runner: backend selection, digest/layout, concrete reset audit, report/checkpoint identity, and end-to-end resume tests.
2. Compare `latent_reducer` and `causal_retrieval` with matched tokenizer, split, initialization, training budget, and held-out tasks. Include wrong-memory and random-memory controls.
3. Measure whether LCSI gates actually use retrieved memory; report gate distributions, evidence hit rate, wrong-memory dependence, accuracy, and compute cost.
4. Qualify 128K end-to-end execution with a real checkpoint and tokenizer before attempting 256K capability qualification.
5. Keep software-package release qualification separate from trained-model quality qualification.
