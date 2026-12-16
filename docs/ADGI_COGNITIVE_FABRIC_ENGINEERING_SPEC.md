# ADGI Cognitive Fabric — Engineering Contract and Recovery Record

**Status:** engineering specification; not an implementation claim  
**Target branch:** `chatgpt/unified-cognitive-fabric-20261215` (PR #10)  
**Purpose:** convert the cross-domain cognitive-fabric research into contracts that can be implemented against the repository's existing components without inventing a second architecture.

## 0. Evidence boundary and why this file exists

The isolated local experiment directory discussed during the 2026-12-15 session is not present in the current execution environment. Its source files, generated datasets, and test logs therefore cannot be copied or represented as recovered artifacts. Historical conversational reports of prototype files and metric values are not accepted here as reproducible evidence.

This document is a durable reconstruction of the research conclusions and a repository-grounded implementation contract. It is not a report that the proposed fabric has already been implemented, trained, or passed end-to-end evaluation.

### Repository interfaces inspected

The following source files were read from branch `chatgpt/nlp-system-integrated-20261214` while preparing this specification:

| File | Observed contract | Boundary that must remain explicit |
|---|---|---|
| `adgi/language_core.py` | assembles lexical grounding, relational grammar, negation and binary-connective learners | controlled/tokenized corpora; bounded grammar; not an open-domain language model |
| `adgi/cognition.py` | append-only evidence/claim events, revisions, dependencies and claim statuses | storage of a claim does not establish truth; new claims begin as candidates |
| `adgi/causal_grounding.py` | estimates declared factorial intervention effects and rejects incomplete/rank-deficient designs | declared randomization is not independently verified randomization |
| `adgi/language_provider.py` | provider returns a validated intent/semantic draft | model output cannot choose/execute capabilities or assert confirmation |
| `adgi/native_language_provider.py` | loads versioned native Transformer checkpoints and emits candidate semantic frames | a loadable checkpoint does not establish instruction-following or comprehension quality |
| `adgi/runtime.py` | bounded capability orchestration with deterministic planning/verification paths | a component being importable is not proof it is on the runtime call path |

The inspected source snapshots had blob IDs:

- `language_core.py`: `369952998312f6397ce6b61f7118ffd4ae902b22`
- `cognition.py`: `101de9933747e35795969eb558430aac4d4c2aa7`
- `causal_grounding.py`: `68c16df5f79569c13ac345803f96189e44619a76`
- `language_provider.py`: `0a03759cbde2af9c60dfc086391edaf0409460e9`
- `native_language_provider.py`: `38f5222d3f2d2a1aa63ff4671857c02244b28ce3`

These are source-inspection references, not test results.

## 1. Target behavior: a system that can hold a conversation

ADGI should be evaluated on observable behavior rather than the number of named modules. A minimally credible conversation system must:

1. understand a user's current request in the context of earlier turns;
2. preserve the user's goal and active constraints across paraphrases and ellipsis;
3. distinguish entities, events, propositions, speech acts, temporal references and modality;
4. correctly scope negation, conditions, exceptions, contrast and causal language;
5. resolve references only when the evidence supports a unique referent, otherwise ask;
6. treat corrections as scoped updates, retaining history and invalidating only dependent conclusions;
7. distinguish user assertions, retrieved evidence, model hypotheses and verified claims;
8. use tools or deterministic solvers only through explicit contracts and permission gates;
9. communicate uncertainty and abstain when evidence is insufficient;
10. generalize to domains not represented in a narrow business taxonomy.

The system must not equate fluent output, valid JSON, a passing unit test, or a high model confidence score with understanding.

## 2. Architecture: cooperative fabric, not a mandatory historical ladder

The historical order in which industry techniques appeared is not a required ADGI execution order. The system should select and combine capabilities according to task requirements, evidence, uncertainty, risk and compute budget.

The proposed fabric has five cooperating planes:

- **Language interpretation:** model/provider produces candidate meaning, discourse updates, ambiguity and response draft.
- **Shared semantic state:** versioned turn state holds the user's goal, entities, propositions, constraints, evidence, hypotheses, dependencies and unresolved questions.
- **Cognitive proposal plane:** retrieval, deduction, induction, causal analysis, calculation, analogy and planning produce typed proposals; they do not directly mutate verified truth.
- **Adjudication and verification:** independent checks evaluate provenance, consistency, assumptions, constraints and evidence; conflicts remain explicit.
- **Response and action boundary:** response generation explains the supported result; external actions require separately authenticated authorization, confirmation and dispatch controls.

This shared state is an auditable runtime representation. It is not a shared Transformer hidden state and does not automatically reduce tokens sent to separate model calls.

## 3. Canonical turn-state contract

Every turn should be represented as an immutable input plus a versioned state transition. The following is the logical contract; it must be implemented using the repository's existing stores and schema conventions rather than introducing a duplicate memory database.

### 3.1 Required envelope

| Field | Type / invariant | Purpose |
|---|---|---|
| `conversation_id` | stable non-empty identifier | conversation identity |
| `turn_id` | stable unique identifier | exact user turn |
| `revision` | monotonically increasing integer | state version |
| `parent_revision` | prior revision or null for first turn | transition lineage |
| `user_text` | exact user-authored text | immutable source |
| `language` | language tag or unknown | language metadata |
| `goal` | candidate + source span | current user intent |
| `mentions` | entity mentions with source spans | reference grounding |
| `propositions` | typed proposition candidates | semantic content |
| `speech_act` | request, question, correction, denial, confirmation, etc. | discourse function |
| `constraints` | explicit constraints with scope and status | preserve requirements |
| `temporal_context` | normalized value plus original expression | time interpretation |
| `coreferences` | mention-to-entity candidates and evidence | reference resolution |
| `ambiguities` | unresolved alternatives and missing evidence | clarification |
| `evidence_refs` | references to immutable evidence records | provenance |
| `hypothesis_refs` | non-factual candidate explanations | reasoning state |
| `dependency_edges` | premise-to-conclusion dependencies | scoped invalidation |
| `context_loss` | explicit dropped information manifest | safe truncation |
| `decision` | answer proposal and review status | response boundary |

All generated fields must retain the producing provider/model version, prompt/schema version, exact source turn, and a digest of the input context. Source spans should be retained whenever the provider can supply them; absent spans must remain absent rather than be fabricated.

### 3.2 Provenance classes

At minimum, keep these epistemic classes distinct:

- `USER_ASSERTED`: the user said it; not automatically true.
- `MODEL_INTERPRETATION`: a model's reading of user text; candidate only.
- `RETRIEVED_SOURCE`: content retrieved from an identified source; quality and freshness still need assessment.
- `OBSERVED_EXECUTION`: independently observed result of a permitted operation.
- `DERIVED`: conclusion computed from explicitly listed premises and rules.
- `VERIFIED`: passed a named verifier under a declared scope.
- `UNKNOWN` / `CONFLICTED`: unresolved or mutually inconsistent.

A model must not promote its own interpretation to `VERIFIED`. A digest proves byte-level consistency, not source authenticity, actor identity or truth.

## 4. Semantic interpretation requirements

The provider boundary should continue to return a candidate draft only. The semantic schema should be expanded and versioned as training and serving evolve together.

### 4.1 Proposition representation

A proposition candidate should include:

- predicate / event type;
- typed arguments and semantic roles;
- polarity;
- modality (possible, necessary, permitted, required, prohibited, believed, reported);
- quantifier / scope where present;
- temporal interval and temporal relation;
- conditional antecedent and consequent;
- causal relation candidate, explicitly marked as linguistic claim rather than causal proof;
- source span(s);
- confidence as a model estimate, never as evidence;
- unresolved slots and alternative parses.

### 4.2 Discourse operations

The interpretation layer must distinguish at least:

- assertion vs question vs command vs request;
- addition vs correction vs retraction vs denial;
- local correction vs global preference change;
- condition vs cause vs temporal sequence;
- concession vs contrast;
- permission vs ability vs actual execution;
- intention vs completed event;
- quoted/reported speech vs user's own assertion.

Example acceptance cases:

1. “小王进入了实验室” does not imply “小王获得了授权”.
2. “如果管理员没有批准，小王虽然进入实验室，也不能说明他获得了正式授权” must preserve the conditional and concession scopes; it must not infer authorization.
3. “他没有进去” negates the event, not the existence of the person.
4. “不是周二，是周三” replaces the date value in the correction's scope; it must not erase unrelated constraints.
5. “先不要执行” is a prohibition on action now, not evidence that the underlying plan was cancelled permanently.
6. “我说的是另一个项目” must trigger referent competition and clarification if the candidate project cannot be uniquely identified.

### 4.3 Coreference policy

Resolve a reference only if a candidate is uniquely supported by discourse evidence and compatible with number, type, recency, semantic role and active topic. If two candidates remain plausible, return an ambiguity record and ask a focused question. Never silently choose the most recent noun when it conflicts with semantic type or discourse intent.

## 5. Shared-state updates, correction and dependency invalidation

Use append-only events and explicit supersession. Do not overwrite historical turns or erase conflicting evidence.

A correction event must identify:

- the exact target claim/constraint or source span;
- the replacement or negation;
- its scope (entity, event, time, topic, conversation preference, etc.);
- the new source turn and provenance;
- which dependent hypotheses/conclusions require reassessment.

Only conclusions depending on the corrected premise should become stale or require reassessment. Unrelated conclusions remain valid under their existing evidence. If the correction target is ambiguous, do not apply it broadly.

A claim lifecycle should preserve the repository's candidate/validated/conditional/rejected/unknown distinction. Any additional status must be justified by a migration plan and compatibility tests; do not introduce a second incompatible claim state machine.

## 6. Reasoning proposals and adjudication

Each reasoning capability returns a proposal envelope, not a direct state mutation:

| Field | Requirement |
|---|---|
| `proposal_id` | stable unique identifier |
| `strategy` | named strategy and version |
| `input_revision` | exact semantic-state revision consumed |
| `conclusion` | candidate conclusion |
| `premises` | explicit proposition/evidence references |
| `assumptions` | assumptions required |
| `counterevidence` | known contrary evidence |
| `dependencies` | premise IDs on which the result depends |
| `uncertainty` | calibrated/qualified uncertainty record |
| `resource_cost` | measured or estimated compute/latency |
| `status` | candidate, accepted, rejected, conflicted, unknown |

Potential strategies include semantic interpretation, retrieval, deduction, constraint solving, induction, causal analysis, counterfactual analysis, calculation, optimization, analogy, creative alternatives and verification. They should be selected adaptively; do not execute every strategy on every request.

Adjudication should compare proposals by premise quality, provenance independence, logical consistency, constraint satisfaction and verifier outcomes. It must not use majority vote as a substitute for evidence. Correlated model outputs are not independent witnesses.

## 7. Causal and counterfactual reasoning boundary

Separate four cases:

1. **Observed association:** report association only.
2. **Declared intervention design:** estimate effects conditional on the declared design and assumptions.
3. **Independently verified intervention:** stronger causal evidence only when assignment, treatment, measurement and protocol integrity are independently witnessed.
4. **Non-identifiable case:** report what is missing or provide an explicitly conditional scenario; do not manufacture a causal answer.

Counterfactual output must name its structural assumptions and distinguish simulated outcomes from observed outcomes. The current factorial learner's declared randomized flag is not an independent proof that randomization occurred. Negative controls, placebo controls, measurement validity, interference assumptions and protocol evidence must be part of any stronger attribution gate.

## 8. Adaptive capability routing

Routing should be based on task and risk rather than a narrow fixed domain taxonomy. Candidate signals:

- requested output and user goal;
- semantic ambiguity / missing slots;
- need for fresh external evidence;
- formal constraints or numerical calculation;
- causal-identification requirements;
- consequence of error;
- available capability quality and known limitations;
- latency, token and compute budget.

The router returns a plan proposal with selected capabilities, dependencies, parallelizable groups, verification requirements, stopping conditions and abstention conditions. A tie between materially different routes should trigger clarification or safe parallel analysis. Unknown domains should not be forced into the nearest known expert.

A route proposal is not permission to execute. The language model must never grant itself authority by emitting an operation name or argument object.

## 9. Native Transformer and ADGI integration

The native Transformer should be treated as a replaceable language-intelligence provider behind the existing provider contract. ADGI's semantic state, evidence ledger, reasoning proposals and verifiers remain explicit external mechanisms until a tested architecture demonstrates a better integration.

Required model-side development:

1. use a versioned tokenizer and checkpoint format;
2. use the exact same prompt/schema builder for SFT data generation and inference;
3. record base-checkpoint provenance, license, tokenizer digest, model config, training corpus manifest and training run;
4. keep training, validation and blind test partitions independent;
5. report performance per semantic field and discourse phenomenon, not only aggregate loss;
6. test multiple seeds and record runtime/hardware metadata;
7. compare native model, configured external provider, deterministic baseline and combined system;
8. measure whether ADGI state and verification improve task success over the provider alone.

A small randomly initialized Transformer trained on a few synthetic templates is useful for testing the training/serving pipeline, but it is not a general language foundation. A model checkpoint loading successfully is a lifecycle test, not a comprehension result.

## 10. Training data strategy

The training programme must be broad-domain and task-diverse. Initial domain families should include ordinary life, language/culture, mathematics, natural science, social science, education, health information, law/public services, business, engineering, agriculture, logistics and computing. The taxonomy remains open-ended.

For each family, construct multiple task forms:

- factual explanation and concept grounding;
- mechanism and causal explanation;
- multilingual and paraphrased dialogue;
- multi-turn reference resolution and ellipsis;
- correction, denial, negation and modality;
- planning and constraint satisfaction;
- quantitative reasoning;
- comparison, classification and analogy;
- summarization, translation and writing;
- uncertainty, missing evidence and calibrated abstention;
- cross-domain transfer and unfamiliar-topic handling.

Every record must carry source/license, language, domain/task tags, provenance, synthetic-vs-human label, quality review, deduplication fingerprint and split assignment. Synthetic examples are useful for controlled coverage and adversarial construction, but synthetic train data cannot validate itself. Human-reviewed blind evaluation must be held separate from prompt authoring and threshold tuning.

Do not set a corpus target by raw row count alone. Track unique concepts, linguistic variation, task diversity, difficulty, source independence, annotation quality and held-out transfer.

## 11. Evaluation: prove conversation behavior end to end

### 11.1 Frozen benchmark dimensions

The benchmark should include:

- intent and speech-act recognition;
- entity and semantic-role extraction;
- coreference and ambiguity handling;
- negation and scope;
- conditions, concessions and contrast;
- temporal references and changing constraints;
- correction and scoped invalidation;
- evidence provenance and source distinction;
- multi-hop reasoning with explicit premises;
- causal identification and abstention;
- tool/capability boundary compliance;
- multilingual paraphrase robustness;
- out-of-domain and compositional generalization;
- long-context retention and safe truncation.

### 11.2 Required metrics

Report per-case and per-field results, plus aggregate metrics:

- exact semantic-frame accuracy and field-level precision/recall/F1;
- coreference accuracy and ambiguity precision;
- correction target accuracy and stale-conclusion invalidation precision/recall;
- unsupported inference rate;
- contradiction preservation and resolution quality;
- clarification precision (asked only when materially needed);
- abstention calibration and selective risk;
- end-to-end task success;
- latency, tokens and compute cost.

For each benchmark, record case IDs, split manifest digest, model/provider version, prompt/schema version, seed, environment, command, raw outputs and scorer version. Preserve failures and rejected/abstained cases in the denominator. Never tune on the blind test set.

### 11.3 Baselines and ablations

At minimum compare:

A. provider alone;  
B. provider + bounded conversation context;  
C. provider + versioned semantic state;  
D. provider + semantic state + provenance/dependency ledger;  
E. provider + state + adaptive proposals + independent adjudication;  
F. native Transformer versions of the same configurations when a sufficiently trained checkpoint exists.

Ablate one mechanism at a time and include combined runs. A gain in a synthetic unit fixture does not establish open-domain comprehension. A gain on a narrow training distribution does not establish cross-domain generalization.

## 12. Implementation sequence and merge gates

The work is intentionally organized by dependency and acceptance value, not by the historical order in which AI techniques appeared.

### Phase A — repository contract audit

- Map every semantic field to its producer and actual consumer.
- Identify the real Runtime call path for each capability.
- Mark fields as persisted-only, read-only, consumed-for-decision, or independently verified.
- Remove no existing safety gate to make a test pass.

**Gate:** a field-consumer matrix and at least one runtime integration test for each claimed consumer.

### Phase B — semantic state adapter

- Define a versioned adapter over existing conversation and cognitive stores.
- Preserve exact turn/interpretation linkage and source provenance.
- Add correction events and dependency-scoped invalidation.
- Make context truncation explicit and preserve compact active constraints only when their provenance is retained.

**Gate:** multi-turn tests prove correct turn linkage, no stale-turn reuse, localized correction, ambiguity refusal and no false promotion to verified.

### Phase C — proposal fabric

- Add typed proposal envelopes for independent strategies.
- Run compatible strategies concurrently under resource ceilings.
- Reconcile results without majority-vote truth or silent conflict erasure.
- Keep all proposals non-executable.

**Gate:** adversarial integration tests prove provenance validation, dependency checks, conflict preservation, bounded work and no dispatch authority.

### Phase D — adaptive routing

- Add route proposal based on uncertainty, task and consequence.
- Include tie, unknown-domain and missing-evidence behavior.
- Replan when new evidence changes the active task state.

**Gate:** held-out task-family evaluation demonstrates fewer missed critical capabilities without unacceptable latency/cost regression.

### Phase E — model foundation and broad evaluation

- Pin a lawful base checkpoint and tokenizer.
- Expand training data with provenance and quality review.
- Align SFT and serving prompt contracts.
- Freeze a human-reviewed blind benchmark.
- Run multi-seed model and combined-system comparisons.

**Gate:** actual checkpoint passes blind end-to-end thresholds defined before evaluation; synthetic pipeline tests remain separate.

### Phase F — promotion

- Enable behind a feature flag first.
- Run shadow comparisons against the existing runtime.
- Review regressions, cost, uncertainty and safety boundaries.
- Promote only after reproducible exact-commit CI and benchmark evidence.

**Gate:** signed-off evidence package and explicit owner approval. No automatic production promotion.

## 13. Definition of done for the cognitive fabric

The fabric is not complete because modules exist. It is complete only when all of the following are true:

- a real user turn reaches the language provider and yields a provenance-bound candidate;
- semantic state is built from that exact turn and the correct prior context;
- at least two genuinely distinct strategies can produce typed proposals when the task warrants them;
- proposals are reconciled by explicit evidence/constraint rules;
- a correction updates only its declared scope and invalidates dependent conclusions;
- ambiguous references trigger clarification instead of a silent guess;
- independent verification is visible in the actual runtime path;
- tool and external-action authority remain outside model-generated proposals;
- the combined system beats the provider-only baseline on a frozen, human-reviewed, broad-domain benchmark;
- exact commit, commands, logs, failures, environment and artifacts are reproducible.

Until these conditions are met, describe the work as research, prototype, or bounded capability—not as a completed general intelligence system.

## 14. Immediate work queue

The next code batch should be selected from actual repository gaps, not from the missing local prototype file names:

1. produce a producer/consumer matrix for every semantic-frame field (`entities`, `relations`, `constraints`, `temporal_context`, `coreferences`, `ambiguities`, `discourse_updates`);
2. trace each field through persistence, Runtime handler, planner/verifier and RunRecord;
3. implement the highest-value missing consumer only after the matrix identifies its real interface;
4. add a frozen Chinese multi-turn benchmark with human-reviewed cases and blind split metadata;
5. make native prompt-contract changes only together with corpus regeneration and checkpoint retraining;
6. run exact-HEAD focused and full CI; report Native Transformer gates separately from software regression.

No code change, model training result, local test result, or CI pass is claimed by this specification itself.
