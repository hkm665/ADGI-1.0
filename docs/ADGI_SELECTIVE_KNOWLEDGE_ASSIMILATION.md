# ADGI Selective Knowledge Assimilation — implementation design

Status: implementation baseline and staged integration contract. This document extends the existing Native Transformer direction; it does not replace Native5, the Native Transformer, the current tokenizer/data pipeline, or the OGM memory design.


## 1A. Current implementation status (2026-12-15)

K0 routing baseline is extended with the first executable K1/K2 bridge:

- `KnowledgeKind.SEMANTIC_FOUNDATION` is an explicit parameter-learning candidate class; it is still subject to the same verification, generalizability, review, privacy and low-volatility gates.
- Any explicit `valid_from` or `valid_until` interval routes a fact to the versioned store rather than directly into weights.
- Atoms carry `license_status` and `license_ref`. The candidate manifest records these fields but remains `training_authorized=false`.
- `build_knowledge_candidate_dataloaders` in `adgi/native_data.py` is the guarded bridge into the existing Native Transformer data pipeline. It requires explicit caller opt-in, eligible atoms and explicit license evidence. It groups shared `split_family_id` and normalized duplicate content before deterministic train/validation/sealed-test splitting, then returns ordinary loaders accepted by `train_native_transformer`.
- `adgi/native_evidence.py` converts already-authorized retrieval records into the existing `evidence` cognitive-context channel. It carries source/version/scope/validity/observation metadata, excludes expired/future/out-of-scope records, supports caller-defined freshness windows, refuses contradicted evidence and refuses to truncate provenance silently.
- The evidence context is directly consumable by `ADGINativeTransformer.forward(context_input_ids, context_type_ids, context_attention_mask)`; the test suite includes a forward-pass integration test.

These additions prove data-path and context-path compatibility, not that the model has learned retrieval planning or can answer correctly from evidence. Production-grade retrieval infrastructure, a quality-validated semantic query planner, a tenant-wide ACL policy engine, domain-specific freshness policies and natural-language evidence-use training/evaluation remain future work. Strict retrieval-plan parsing, caller-supplied per-record ACL callbacks, BM25/dense/hybrid in-memory retrieval adapters and provenance-aware evidence encoding are implemented, but remain caller-policy-dependent and quality-unverified; no production-scale index or accepted evidence-use model is established. The loader's `authorize_training=True` is an explicit caller gate, not a legal determination or an approval to train on arbitrary data. No production corpus or checkpoint was modified in this change.


## 1B. Native retrieval planning (K2 implementation increment)

`adgi/native_retrieval.py` adds a model-facing retrieval-plan contract:

- `propose_retrieval_plan` prompts the Native Transformer and parses its generated completion as one strict JSON plan: `retrieve`, `no_retrieval`, or `clarify`.
- Retrieval plans can request only an allowed knowledge kind, query, domain, entities and bounded result count. Extra fields (including model-claimed authorization) are rejected.
- `execute_retrieval_plan` invokes a caller-supplied provider only for `retrieve`. Caller-trusted scope is supplied separately from model output; the provider is explicitly required to perform current ACL checks. This adapter cannot itself prove the provider enforces those checks.
- `build_retrieval_plan_dataloaders` creates prompt-masked causal-LM examples: prompt tokens are ignored by the loss and target plan tokens are trained. It creates deterministic train/validation/sealed-test partitions and groups duplicate requests and declared split families to reduce leakage.
- Tests exercise strict parsing, authority-field rejection, provider boundaries, model-generation parsing, prompt-masked training batches and a real Native Transformer forward/loss calculation.



### K2 dense semantic retrieval head (new implementation increment)

- `ADGINativeTransformer.forward(..., return_hidden_states=True)` exposes final normalized token states without changing the default logits/loss/checkpoint contract.
- `NativeSemanticRetrievalHead` pools unmasked final token states, applies a trainable projection and L2-normalizes the resulting query/document vectors. The default freezes the Native Transformer backbone so this increment cannot silently modify its language-model weights; callers may explicitly unfreeze it for controlled joint training.
- `contrastive_retrieval_loss` implements in-batch InfoNCE and optional per-query hard negatives. `retrieval_recall_at_k` provides a separate retrieval metric.
- `build_semantic_retrieval_dataloaders` accepts only explicitly approved, licensed, reviewed and independently verified query/positive pairs; it groups split families, normalized queries, positive and hard-negative document identities/content before train/validation/sealed-test splitting. Hard negatives carry their own provenance/license/review evidence.
- `train_semantic_retrieval_epoch` performs actual optimizer-backed training from query/positive pairs and optional per-query hard negatives, with finite-loss checks and gradient clipping. Unit tests verify hidden-state/logit equivalence, optimizer updates, frozen-backbone invariance, normalized embeddings, hard-negative loss and recall@k.
- `scripts/train_native_semantic_retrieval.py` loads an existing base checkpoint and trains a separate projection checkpoint bound to the exact base checkpoint SHA-256; it reports validation and sealed-test Recall@1/Recall@5. `load_native_semantic_retrieval_checkpoint` refuses to load the projection unless base SHA, model config, tokenizer metadata and projection dimension match. The base checkpoint is never overwritten. The CLI smoke test executes a real optimizer run, checks the separate artifact and reloads it against the exact base.
- This is a trainable dense-retrieval component. A guarded training CLI, reviewed pair loader, base-SHA-bound projection artifact loader and ACL-checked dense corpus provider are now implemented. The provider indexes only the foundation validator's training-eligible records and rechecks authorization for every record before ranking/returning it. A HybridFoundationRetriever now combines BM25 and dense rankings using reciprocal-rank fusion, requires both providers to share the exact corpus/ACL object, and therefore repeats per-record authorization in both channels. Held-out retrieval quality still requires substantive reviewed data and benchmark results.

### K2 retrieval provider and guarded training command

- `FoundationCorpusRetriever` provides a deterministic BM25 lexical baseline over only the validator's `training_eligible.jsonl`. It refuses validation/sealed-test files and revalidates the record's approved license, expert-review and independent-verification metadata at load.
- The provider requires a caller-supplied authorization callback and trusted scope; it invokes that callback for every corpus record on every retrieval call and fails closed unless the callback returns the boolean `True`. It verifies the validator record schema, empty quarantine list, source/license/review/negative-case evidence and content SHA-256 before indexing; cached rows are immutable between calls.
- Static records without a trustworthy observation timestamp remain usable only with `observed_at=unknown` explicitly present in model context. If a freshness window is requested, records without observation time are excluded rather than assigned a fabricated timestamp.
- Retrieval-plan SFT now requires explicit caller authorization plus per-example source, license evidence, expert review, independent verification and a non-empty split-family ID. Family hashes are recorded per partition and kept disjoint. The CLI `scripts/train_native_retrieval.py` requires `--authorize-reviewed-data`, loads an existing Native Transformer checkpoint and its tokenizer, trains with the existing optimizer/checkpoint lifecycle, and evaluates the sealed test partition. A CLI integration test trains one step from a base checkpoint, reloads the output and checks sealed-test evaluation.
- BM25 remains an explainable lexical baseline. NativeDenseCorpusRetriever is the learned-vector provider; it loads a separate projection artifact only when base checkpoint SHA-256, model config, tokenizer metadata and projection dimension match. It computes query/document cosine similarity and rechecks per-record ACLs on every call before returning results. HybridFoundationRetriever fuses BM25 and dense ranks with reciprocal-rank fusion and rejects providers that do not share the exact validated corpus and ACL callback. The index is currently in-memory and built from validated training-eligible foundation records; it is not yet a scalable production vector database.

- `generate_with_foundation_retrieval` now connects the full inference path: prior cognitive context enters Native Transformer retrieval planning → per-record-authorized BM25, Native dense or hybrid retrieval → provenance/freshness-aware evidence encoding → prior cognitive context plus retrieved evidence enter a second Native Transformer generation. The dense path requires a base-SHA-bound projection checkpoint. It returns the plan, hits, encoded evidence, answer and an explicit `pipeline_integrated_not_quality_verified` status. This proves wiring, not answer quality.

Important status boundary: retrieval planning is trainable but the current base checkpoint is not yet proven to plan well; the dense projection is trainable and its CLI is smoke-tested, but no meaningful generalization benchmark has yet been reported. The dense provider and in-memory index are implemented, but no production-scale index or trained production artifact is included. The next acceptance step must train on a substantial reviewed corpus and evaluate held-out action accuracy, query quality, retrieval recall/precision, abstention and downstream evidence-use across BM25, dense and hybrid modes.

## 1. Objective

ADGI is being built as its own evolving language model. The model's parameters should absorb reusable knowledge and cognitive skills, not become a dump of every fact ever encountered. Information whose truth depends on software version, organization, time, place, market state, or a particular task must remain externally updateable and must not be blindly fossilized in weights.

The design separates four destinations:

1. **Parameter learning candidates** — stable, reusable concepts, abstractions, reasoning patterns, and procedural skills. These are candidates for curated pretraining/SFT, never automatic online weight updates.
2. **Versioned knowledge store** — facts and rules valid for a declared version, period, jurisdiction, organization, product, or domain scope.
3. **Dynamic knowledge store** — frequently changing time/space/environment state. Query or refresh at use time; retain observation time and source.
4. **Working memory** — task/session-specific facts, assumptions, intermediate results, and unresolved questions with explicit expiry/closure behavior.

A fifth outcome, **quarantine/reject**, handles missing provenance, invalid metadata, privacy restrictions, contradictions, or insufficient verification. Uncertainty must not be silently routed into training.


## 2A. Resolve the knowledge-coverage paradox: learn how to understand, not every changing answer

Selective routing must never be interpreted as starving the model of semantic coverage. If a fact is not memorized in parameters, ADGI still needs enough learned language/domain structure to recognize the concepts, parse relations, formulate a retrieval request, interpret retrieved evidence and reason with it.

Therefore maintain two separate ledgers:

- **Capability coverage ledger (model-side):** language forms, concepts, entity/relation types, units, temporal/spatial semantics, common domain primitives, causal/quantitative patterns, code structures and reasoning operations the model must understand. This ledger is a training/evaluation coverage obligation, not a claim that every fact is permanently true.
- **Knowledge fact ledger (content-side):** individual claims with source, validity, version, scope and freshness. These are routed to parameter candidates, versioned store, dynamic store, working memory or quarantine.

A domain cannot be declared “covered” merely because its documents are stored or retrievable. Coverage requires held-out tests showing the Native Transformer can understand the domain vocabulary and relationships, identify missing evidence, generate a well-formed retrieval query, interpret returned records and solve compositional tasks using them.

### Three coupled learning/use channels

1. **Parameter channel — learn reusable representations and operations.** Train broad language and domain foundations, concept/ontology structures, syntax, units, relations, causal patterns, mathematical/programming primitives, procedural skills and transferable reasoning. Curated facts may also be learned when stable and justified, but parameterization is not the only learning path.
2. **Contextual evidence channel — reason over retrieved knowledge.** At inference, retrieved records are encoded as context and processed by the Native Transformer through its normal attention/hidden-state computation. The model must learn query planning, evidence selection, source/validity interpretation, contradiction comparison, synthesis and calibrated abstention. External vector similarity is only a candidate-retrieval mechanism; it is not the answer generator or a substitute for semantic reasoning.
3. **Continual improvement channel — selectively consolidate.** Successful, verified and reusable learning episodes can become candidate training examples. They enter a versioned, reviewed corpus and are trained through the existing Native Transformer lifecycle; promotion requires held-out capability gains and regression checks. A retrieval success alone is not proof of weight learning.

### Required end-to-end inference loop

`user request → Native Transformer semantic parse → identify knowns/unknowns → retrieval plan → authorized versioned/dynamic retrieval → evidence normalization → Native Transformer evidence-conditioned reasoning → answer or abstain → feedback/evaluation → optional consolidation candidate`

The model must be able to answer from parameters when appropriate, request current evidence when needed, and combine both without confusing stale parametric recall with fresh evidence. Context length/token budget remains real: global memory identity does not eliminate the cost of injecting evidence into the current model context.

### Retrieval must be model-connected, not a detached vector database

- Reuse the Native Transformer's semantic representations where appropriate; evaluate a dedicated contrastive retrieval projection/head only as an explicit trainable component, not as an assumed existing feature.
- Retrieval training should include paraphrase/query-document alignment, hard negatives, entity/relation and temporal-scope matching, freshness/source ranking, contradiction-aware selection and query reformulation.
- The generator must consume retrieved passages with provenance and validity metadata; tests must prove it can distinguish source evidence from user assumptions and prior parametric beliefs.
- Compare parameter-only, retrieval-only, and parameter+retrieval conditions. Measure retrieval recall separately from evidence-use accuracy; high recall with poor reasoning is not success.
- For unseen terminology or domains, the model should use compositional language understanding and context to formulate a search, ask for clarification, or abstain rather than hallucinate familiarity.

### New acceptance gates

- **Semantic coverage:** held-out vocabulary, paraphrase, entity/relation, unit, time and spatial interpretation.
- **Retrieval competence:** query formulation, recall@k, precision@k, source/validity ranking and freshness.
- **Evidence-use competence:** answer correctness conditioned on retrieved evidence, contradiction handling, source attribution and abstention.
- **Compositional transfer:** solve new combinations of known primitives with retrieved unfamiliar facts.
- **No false familiarity:** when evidence is absent or out of scope, the model must not claim it knows the current fact.
- **Consolidation benefit:** after training on reviewed examples, parameter-only performance should improve on sealed related tasks without catastrophic forgetting or leakage.

This is the resolution of the apparent paradox: facts need not all be encoded as weights, but the model must learn the general semantic and cognitive machinery needed to understand and use facts supplied at inference time.

## 2. Non-negotiable model principles

- ADGI's owned Native Transformer remains the model substrate. Continue from the existing decoder-only Transformer, GQA, RoPE, RMSNorm/pre-norm residual blocks, SwiGLU, tokenizer, cognitive-context interface, training lifecycle, checkpoint and generation path.
- Do not create a parallel model or a second general-purpose training stack for this feature.
- A retrieval hit, memory write, prompt injection, or successful task completion is not proof that the model learned it in its parameters.
- Parameter learning is for transferable representations and skills, not for memorizing volatile facts or current state.
- “Stable” means comparatively stable under an explicit review horizon, not eternally true. Scientific correction, standards changes, and model regressions must remain possible.
- A single source document may contain several knowledge types. Split it into atomic claims/skills first; route each atom independently. Do not assign one destination to an entire mixed document.
- The classifier may not invent semantic atoms. In the first implementation, an upstream annotator supplies atom boundaries and metadata; the routing engine validates and decides. Later a learned classifier can propose labels, but deterministic policy remains the final gate.
- No arbitrary user text, model output, or unverified execution result may update weights online.

## 3. Knowledge atom contract

Each record is an independently routable atom with at least:

| Field | Meaning |
|---|---|
| atom_id | Stable unique identifier |
| content | One claim, principle, or skill description |
| knowledge_kind | principle, procedural_skill, versioned_fact, dynamic_state, task_context |
| source_ref | Traceable source/document/evidence reference |
| confidence | Calibrated review score in [0,1], not model self-confidence |
| verification_status | unverified, candidate, corroborated, verified, contradicted |
| domain | Subject area |
| version | Optional product/standard/policy/data version |
| valid_from / valid_until | Validity interval, if known |
| spatial_scope / subject_scope | Place, organization, entity, or population scope |
| update_frequency | low, medium, high |
| generalizability | Reviewed transferability score in [0,1] |
| privacy_class | public, internal, restricted, secret |
| human_reviewed | Whether an independent reviewer accepted the atom |
| split_family_id | Group identifier preventing related examples crossing train/validation/test |

The record also needs provenance timestamps and source/license evidence before production-scale ingestion. Missing fields are not guessed.

## 4. Routing policy

Routing precedence is conservative:

1. Invalid schema, duplicate ID, missing source, contradicted claim, restricted/secret data without an approved policy path, or malformed scores → QUARANTINE.
2. task_context → WORKING_MEMORY.
3. dynamic_state, high update frequency, or short-lived validity → DYNAMIC_STORE.
4. versioned_fact, explicit version, jurisdiction/organization/entity scope, or bounded validity interval → VERSIONED_STORE.
5. principle/procedural_skill may become PARAMETER_CANDIDATE only when all gates pass:
   - verification_status = verified;
   - confidence >= 0.95;
   - generalizability >= 0.80;
   - human_reviewed = true;
   - privacy_class is public or explicitly approved internal;
   - update_frequency = low;
   - no expiry, spatial scope, or subject-specific scope;
   - complete source provenance.
6. Everything else → QUARANTINE pending review or metadata completion.

The numeric thresholds are initial policy defaults, not scientific constants. They must be versioned and calibrated against false-absorption and missed-learning costs. Changing thresholds requires an evaluation report and policy-version bump.

## 5. Runtime and model boundary

The route result is metadata, not model input by itself.

- Versioned and dynamic records are stored externally with source, version, scope, validity and freshness metadata. Retrieval checks current authorization and freshness on every read.
- Working memory reuses the existing ADGI conversation/task/cognitive context and OGM concepts. It does not create per-agent duplicate stores. OGM entity uniqueness does not imply shared model context or free tokens.
- Only accepted parameter candidates enter a curated dataset build. They pass deduplication, source/license checks, privacy review, contradiction checks, split-family isolation, human review and independent held-out evaluation.
- The Native Transformer consumes the resulting frozen training dataset through the existing `native_data` and `native_training` path. Its current byte/BPE tokenizer, causal objective and checkpoint lifecycle remain the baseline.
- Retrieval/context injection and parameter training are measured separately. Never report retrieved knowledge as model-weight mastery.

## 6. Training integration

The first delivery is an explicit routing and manifest layer. It does not silently alter the existing pretraining corpus.

Recommended sequence:

1. Ingest source documents with immutable IDs, source/license evidence and hashes.
2. Atomize mixed documents into independently reviewable claims or skills.
3. Validate atom schema and provenance.
4. Route atoms using a versioned policy.
5. Quarantine uncertain, contradictory, private, stale, or incomplete atoms.
6. Deduplicate exact and near-duplicate atoms; preserve source lineage.
7. Group by split_family_id and domain; split groups before augmentation.
8. Build separate datasets:
   - foundation pretraining: transferable concepts and language/code structure;
   - procedural/SFT: verified demonstrations of reusable problem-solving behavior;
   - evaluation: sealed, human-reviewed held-out tasks;
   - versioned/dynamic retrieval corpora: never mixed into parameter corpus by default.
9. Train with existing Native Transformer training lifecycle; record corpus fingerprint, tokenizer version, policy version, data lineage, seed, config and checkpoint identity.
10. Evaluate on sealed tasks and counterfactual/version-shift tests. Promote only if capability improves without unacceptable regressions.

No incremental online weight mutation is included in MVP. A future continual-learning controller must use staged candidate checkpoints, replay/retention sets, regression gates, rollback and explicit promotion.

## 7. Required evaluation

Evaluate the routing system and the model separately.

### Routing quality
- Confusion matrix by knowledge kind and destination.
- False absorption rate: volatile/scoped/unverified atoms incorrectly sent to parameter learning.
- False externalization rate: stable transferable skills incorrectly kept out of parameter learning.
- Quarantine rate and reviewer resolution outcomes.
- Provenance completeness, duplicate leakage and split-family leakage.

### Model capability
- Held-out language understanding and multi-turn task completion.
- Transfer to paraphrases and new combinations, not exact training recall.
- Version-shift tests: changed APIs, policies, prices, dates and jurisdictions must not be answered from stale parameter memorization when current retrieval is required.
- Temporal/spatial freshness tests.
- Contradiction correction and uncertainty/abstention.
- Forgetting/regression checks against previously passed capabilities.
- Compare parameter-only, retrieval-only, and parameter+retrieval conditions.

Acceptance must be pre-registered per benchmark. Aggregate averages cannot conceal critical per-seed or per-domain failures.

## 8. Implementation components

| Component | Responsibility | Initial implementation |
|---|---|---|
| KnowledgeAtom | Typed atomic knowledge record | dataclass/schema |
| KnowledgeRouter | Deterministic destination policy | `adgi/knowledge_assimilation.py` |
| ParameterCandidateManifest | Frozen list/fingerprint of eligible atoms | manifest builder |
| Dynamic/Versioned adapters | Store and retrieve with freshness/scope | integrate with existing memory/OGM contracts |
| Learning controller | Dataset build, train/evaluate/promote/rollback | later stage on native_data/native_training |
| Lifecycle manager | supersede, expire, archive, conflict and provenance | later stage; preserve history |

The K0 atom-validation/router baseline intentionally implements deterministic routing and parameter-candidate manifests only. Later K1/K2 increments in this document add guarded dataset construction, retrieval-plan parsing, BM25/dense/hybrid providers and evidence-context wiring. Those components remain subject to caller authorization and held-out quality evaluation; the presence of an adapter or training smoke test is not a capability-gain claim.

## 9. Delivery stages and gates

- **K0 — Contract and router: `IMPLEMENTED_AND_TESTED`.** Deterministic atom schema validation, routing and parameter-candidate manifests.
- **K1 — Corpus curation: `PARTIAL`.** Provenance/license gates, split-family isolation and review fields exist; automated semantic atomization, contradiction adjudication and large reviewed corpus coverage remain incomplete.
- **K2 — Native training bridge: `IMPLEMENTED_NOT_LIVE`.** Guarded dataset construction, retrieval-plan SFT, dense projection training and checkpoint-bound loaders exist. They do not alter the default pretraining corpus and have not established broad knowledge-learning capability.
- **K3 — Retrieval integration: `PARTIAL`.** BM25/dense/hybrid in-memory providers, per-record caller ACL callbacks, validity/freshness filters and evidence encoding are implemented; production-scale storage and independent answer-quality evaluation remain missing.
- **K4 — Learning controller: `PARTIAL`.** Separate candidate checkpoints and guarded training/evaluation CLIs exist; a complete automated promotion/rollback controller with approved corpus lineage and sealed regression gates is not established.
- **K5 — Continual evolution: `NOT_IMPLEMENTED_AS_A_LIVE_AUTOMATIC_CYCLE`.** Replay/EWC components exist elsewhere in the Native Transformer path, but scheduled review/learning/promotion cycles are not enabled; no unreviewed live weight writes.

A stage is complete only with exact commit identity, reproducible artifacts, tests, and clearly scoped capability claims.

## 10. Explicitly out of scope for the first implementation

- Automatically deciding semantic atom boundaries from arbitrary long documents.
- Automatically trusting sources or proving real-world truth.
- Writing knowledge directly into live model weights.
- Treating vector/database storage as model learning.
- Building a second memory platform instead of reusing ADGI/OGM.
- Enabling the native model as the production conversation provider before its separate language-quality acceptance gates pass.
