# ADGI Selective Knowledge Assimilation — implementation design

Status: implementation baseline and staged integration contract. This document extends the existing Native Transformer direction; it does not replace Native5, the Native Transformer, the current tokenizer/data pipeline, or the OGM memory design.

## 1. Objective

ADGI is being built as its own evolving language model. The model's parameters should absorb reusable knowledge and cognitive skills, not become a dump of every fact ever encountered. Information whose truth depends on software version, organization, time, place, market state, or a particular task must remain externally updateable and must not be blindly fossilized in weights.

The design separates four destinations:

1. **Parameter learning candidates** — stable, reusable concepts, abstractions, reasoning patterns, and procedural skills. These are candidates for curated pretraining/SFT, never automatic online weight updates.
2. **Versioned knowledge store** — facts and rules valid for a declared version, period, jurisdiction, organization, product, or domain scope.
3. **Dynamic knowledge store** — frequently changing time/space/environment state. Query or refresh at use time; retain observation time and source.
4. **Working memory** — task/session-specific facts, assumptions, intermediate results, and unresolved questions with explicit expiry/closure behavior.

A fifth outcome, **quarantine/reject**, handles missing provenance, invalid metadata, privacy restrictions, contradictions, or insufficient verification. Uncertainty must not be silently routed into training.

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

The initial code intentionally implements only the deterministic atom validation, routing decision and parameter-candidate manifest. It does not claim semantic atomization, persistent stores, automated training promotion, or model capability gain.

## 9. Delivery stages and gates

- **K0 — Contract and router:** schema validation, deterministic routing, fail-closed behavior, unit tests.
- **K1 — Corpus curation:** source/license evidence, atomization workflow, duplicate and contradiction review, split-family protection.
- **K2 — Native training bridge:** build a separate eligible dataset manifest and pass it to the existing native data loader; no change to default corpus until reviewed.
- **K3 — Retrieval integration:** versioned/dynamic stores with current ACL, validity and freshness checks; OGM reuse for working memory.
- **K4 — Learning controller:** candidate checkpoint, controlled training, held-out evaluation, regression comparison, rollback and promotion.
- **K5 — Continual evolution:** scheduled review and learning cycles; no unreviewed live weight writes.

A stage is complete only with exact commit identity, reproducible artifacts, tests, and clearly scoped capability claims.

## 10. Explicitly out of scope for the first implementation

- Automatically deciding semantic atom boundaries from arbitrary long documents.
- Automatically trusting sources or proving real-world truth.
- Writing knowledge directly into live model weights.
- Treating vector/database storage as model learning.
- Building a second memory platform instead of reusing ADGI/OGM.
- Enabling the native model as the production conversation provider before its separate language-quality acceptance gates pass.
