# ADGI Semantic Field Producer–Consumer Audit

**Status:** static source audit and integration-gap register  
**Inspected source branch:** `chatgpt/nlp-system-integrated-20261214`  
**Audit date:** 2026-12-15  
**Important:** this is not an end-to-end execution trace. A static import or function reference does not prove a field reaches a live decision path. Rows marked “verify” require runtime instrumentation/tests before being upgraded.

## 1. Confirmed source-level components

The inspected branch contains these relevant components:

- `language_provider.py`: provider contract; validates a candidate intent draft and prevents provider output from directly selecting or executing a capability.
- `language_understanding.py`: projects provider output into a semantic graph with candidate epistemic status.
- `nlp_system.py`: conversation turn/state and interpretation orchestration; supports an abstract store, in-memory store and durable store adapters; the module header explicitly disclaims world-state mutation, capability resolution, authorization and tool execution.
- `dialogue_state.py`: reconciles explicitly resolved dialogue update candidates without applying them; incomplete context suppresses reconciliation.
- `nlp_memory_bridge.py`: stores interpretation evidence and candidate claims in the existing cognitive ledger; it does not validate claims.
- `task_model.py`: projects a stored interpretation into a non-executable task-model candidate and checks semantic-graph structure.
- `task_candidate_compiler.py`: compiles only explicit comparison constraints over caller-supplied trusted finite domains; it is deliberately narrow and fail-closed.
- `expert_routing.py`: deterministic lexical route proposal, not a trained classifier or neural MoE router.
- `expert_orchestration.py`: validates bounded work-item DAGs and reconciles supplied proposal results; its module contract says it does not invoke experts or execute capabilities.
- `native_semantic_prompt.py`: versioned v1/v2 prompt field lists; v2 adds `discourse_updates`.
- `native_training.py` / `native_pretrain.py`: training/checkpoint lifecycle and document-based next-token pretraining pipeline. The CLI warns that pretraining loss is not evidence of semantic understanding.
- `native_language_provider.py`: loads a versioned native Transformer checkpoint behind the provider boundary.

## 2. Semantic field matrix

| Semantic field | Producer | Persisted / projected representation | Known consumer | Gap / required verification |
|---|---|---|---|---|
| `operation_hint` | language provider | semantic frame and intent node | task-model candidate may retain as advisory hint | prove no downstream handler treats it as capability selection; model hints must remain non-authoritative |
| `user_goal` | provider | intent node / task candidate | task-model and routing proposal inputs | verify source-span grounding and behavior when absent or contradictory |
| `arguments` | provider | intent node and task candidate | caller-reviewed typed binding path | ensure model values never silently fill required execution arguments |
| `speech_act` | provider | semantic frame / intent node | dialogue UX and clarification policy | no complete speech-act benchmark/threshold established by this static audit |
| `entities` | provider | semantic graph entity nodes | task-model semantic graph projection | identity linking across turns and external grounding remain distinct; verify both |
| `relations` | provider | semantic graph relation nodes | task-model graph projection | typed roles, polarity, modality, quantifier and scope require broader coverage |
| `constraints` | provider | semantic graph constraint nodes | task candidate / finite-domain compiler where supported | unsupported or ambiguous constraints must remain unresolved; no generic constraint compiler is claimed |
| `temporal_context` | provider | semantic graph temporal nodes | task candidate | normalization, timezone, intervals, relative-time resolution and correction scope need dedicated tests |
| `coreferences` | provider | semantic graph coreference nodes | task candidate / clarification | no general guarantee of unique referent resolution; ambiguity must block silent commitment |
| `ambiguities` | provider | semantic graph ambiguity nodes | clarification gate | verify unresolved alternatives survive storage, truncation and task conversion |
| `clarification_questions` | provider | semantic graph question nodes | user-facing response path | question selection quality and whether answers close the correct slot need benchmark coverage |
| `discourse_updates` | v2 provider prompt | semantic graph discourse-update nodes; dialogue-state proposal | candidate reconciliation in `dialogue_state.py` | proposal remains unapplied; verify exact target-turn resolution and later reviewed application path |

## 3. State and evidence transitions

The intended candidate-only flow is:

`user turn → provider draft → semantic frame/graph → conversation interpretation record → cognitive evidence + candidate claim → task candidate → optional finite-domain proposal`

The dialogue-update path is:

`new interpretation → discourse update event → target-turn validation → dialogue-state proposal`

The proposal builder explicitly returns `applied: false`, `world_state_mutated: false`, and `dispatch_authority: none`. It marks unresolved targets for clarification and suppresses reconciliation when context is incomplete. This is a conservative boundary, not a completed correction-application mechanism.

The cognitive ledger stores evidence and candidate claims with provenance. The ledger's existence does not establish claim truth. A claim should only become validated through an explicit evidence-backed review path.

## 4. Runtime boundary audit

| Boundary | Source-level status | Do not claim |
|---|---|---|
| provider returns candidate draft | implemented contract | live provider quality is not proven by mocks |
| semantic graph projection | implemented bounded projection | graph does not ground entities in reality |
| conversation persistence | store adapters and request/version contracts exist | cross-process concurrency and durability must be tested on the selected deployment |
| NLP-to-cognition bridge | candidate-only bridge exists | candidate is not verified memory |
| task candidate | non-executable candidate normalization exists | it is not a complete natural-language-to-workflow compiler |
| finite-domain compilation | narrow comparison constraints only | not general planning, arithmetic, policy or arbitrary code execution |
| expert route proposal | deterministic lexical proposal | not a trained semantic router or neural MoE |
| expert DAG/reconciliation | bounded plan/result validation | no live specialist calls or worker execution |
| action authorization/dispatch | separate future boundary | do not enable external side effects from model output |
| native Transformer | architecture, training and provider adapter exist | checkpoint load or low next-token loss does not prove conversation competence |

## 5. Priority gaps to close

### P0 — exact semantic field consumption
1. Add a field-consumer integration test that starts with a provider response and verifies the exact persisted interpretation, graph nodes, task candidate, and downstream consumer output.
2. Assert that every field is either consumed, intentionally advisory, or explicitly rejected; do not silently drop it.
3. Add tests for `discourse_updates` through persistence and retrieval, not only the pure proposal builder.
4. Add a reviewed correction-application contract with optimistic concurrency, exact target revision, dependency invalidation, idempotency and audit history. Until implemented, label updates as proposals only.
5. Instrument actual Runtime handler calls to prove which stages are reachable from the supported entry point.

### P0 — trust and action boundaries
1. Keep provider `operation_hint` and `arguments` non-authoritative.
2. Ensure candidate claims cannot be retrieved as validated facts.
3. Ensure task candidate compilation requires explicit trusted finite domains and caller-selected capabilities.
4. Keep identity, authorization, confirmation, dispatch, independent observation and compensation as separate gates.
5. Test forged digests and nested-object substitution; hashes are integrity checks, not signatures.

### P1 — semantic breadth
1. Add typed proposition fields for polarity, modality, quantifier/scope, temporal interval, conditional scope and reported speech.
2. Add multi-turn reference resolution with adversarial candidate competition and explicit ambiguity outcomes.
3. Test Chinese connective/negation scope, ellipsis, topic shifts, date correction and multiple simultaneous intents.
4. Test incomplete/truncated context never yields a false resolved update.
5. Test multilingual paraphrase and unfamiliar domains.

### P1 — learned routing and workers
1. Replace or augment the lexical router only after a frozen multilingual task-family benchmark exists.
2. Report route precision/recall, tie/abstention quality, calibration and latency.
3. Keep the current orchestrator described as proposal DAG validation until a bounded worker runtime is implemented.
4. Before specialist invocation, add timeouts, cancellation, retry/idempotency, isolated context packages, output-size ceilings, worker attempt ledger and independent review.

### P1 — model and data evidence
1. Separate next-token pretraining metrics from semantic-frame and live dialogue metrics.
2. Record data provenance/license, deduplication, train/validation/blind split manifests, tokenizer and prompt digests.
3. Use human-reviewed blind test cases that were not generated from the same templates as training.
4. Compare provider-only and provider-plus-ADGI ablations on identical tasks.
5. Report per-field metrics, unsupported inference, abstention and end-to-end success.

## 6. Required audit artifacts before marking a field integrated

For every semantic field, retain:

- provider/model and prompt version;
- input turn ID and context revision;
- raw response digest and normalized field value;
- semantic graph node ID;
- persistence record ID;
- each downstream consumer name/version and input digest;
- consumer result and whether it influenced a decision;
- verification status and test case ID;
- explicit drop/rejection reason if it did not reach a consumer.

A field is **integrated** only when an automated end-to-end test demonstrates the field survives the path and changes the expected downstream behavior. Static presence is **implemented source**, not integration proof.

## 7. Audit conclusion

The repository already has substantial building blocks: provider boundary, candidate semantic graph, multi-turn conversation storage, candidate memory bridge, task-candidate projection, narrow compiler, lexical route proposal, expert DAG validation and native Transformer training/serving adapters.

The remaining gap is not “add more module names.” It is to connect and measure the actual path: semantic field → persisted state → consumer → verified behavior. The most important missing capability is a reviewed, dependency-aware correction path and a full end-to-end benchmark that demonstrates robust multi-turn conversation behavior.

No new runtime implementation or test pass is claimed by this audit document.
