# NLP semantic-field consumption audit

- Contract reviewed: `adgi-task-model-candidate-v1`
- Scope: static code-path recheck against PR #16 HEAD `7025264b513735891f95fe02a7530b4a6e6bac23` (Native evidence-use / multi-turn integration branch).
- Status: semantic-graph projection remains a non-executable candidate boundary. The dialogue-update path has since gained a conservative, non-mutating proposal reducer; this document distinguishes that implemented projection from the still-missing durable accepted dialogue-state lifecycle.

## Field-by-field map

| Provider semantic-frame field | TaskCandidate destination | Current downstream consumer | Authority / current status |
|---|---|---|---|
| `operation_hint` | `intent.operation_hint` | Candidate display/review only | Untrusted hint. Not a capability selector. |
| `user_goal` | `intent.user_goal` | Missing-goal check contributes an unresolved slot | Candidate goal only; not a Problem DSL. |
| `speech_act` | `intent.speech_act` | Candidate display/review only | Candidate classification only. |
| `arguments` | `candidate_arguments` | No consumer in `prepare_capability_binding_candidate`; binding requires caller-supplied `arguments` | Never copy directly into a write-capability request. |
| `entities` | `entities` | Candidate display/review only | Not resolved against authoritative employee/org data. |
| `relations` | `relations` | Candidate display/review only | Retained, not converted into verified predicates or planner constraints. |
| `constraints` | `constraints` | `compile_task_candidate_to_csp()` through Runtime capabilities `nlp_task_candidate_csp_proposal` (v1) and `nlp_task_candidate_csp_proposal_v2` (versioned contract) | Narrow consumer: only exact comparison constraints over caller-supplied finite domains are compiled. Unsupported/malformed constraints fail the entire compilation. Output is review-only and has no dispatch authority. |
| `temporal_context` | `temporal_context` | Candidate display/review only | Not yet normalized against a trusted clock/calendar or planner domain. |
| `coreferences` | `coreferences` | Candidate display/review only | Still not committed into a provenance-preserving active-context ledger. |
| `ambiguities` | `unresolved_slots[]` | `review_status` gate | Any unresolved ambiguity keeps the candidate at `needs_clarification`. |
| `clarification_questions` | `unresolved_slots[]` | `review_status` gate | Any question keeps the candidate at `needs_clarification`. |
| `discourse_updates` | `discourse_updates[]` via `semantic_graph.nodes[type=discourse_update]` | Unresolved/ambiguous/contradictory updates add `unresolved_slots[]` and block confirmation | Typed, provenance-bearing proposal only; resolved corrections must target an earlier persisted turn or are downgraded to unresolved. No correction is applied to dialogue or world state. |
| Context truncation metadata | `provenance.context_truncated` and `context_loss_manifest`; `unresolved_slots[].kind=context_incomplete` | `review_status` gate | Fail-closed: incomplete context cannot become confirmation-ready. |
| Original user utterance | `source_text` and SHA-256 provenance | Candidate digest and capability-binding provenance | User source is retained; model-generated fields remain candidates. |

## Actual call path

1. `NLPSystem.process()` stores the user turn and `CandidateInterpretation`; provider output is explicitly candidate-only.
2. `prepare_task_model_candidate()` reloads the exact persisted user turn and interpretation, checks turn/conversation provenance, validates the semantic graph, recomputes it from the persisted source turn and frame to detect drift, then projects typed graph nodes into a non-executable `adgi-task-model-candidate-v1` object. Legacy frame-only interpretations remain supported.
3. `prepare_capability_binding_candidate()` accepts an explicit caller-supplied `capability_id` and explicit caller-supplied `arguments`. It validates those arguments against a trusted versioned schema. It does not read `intent.operation_hint` or `candidate_arguments` to select or populate a binding.
4. `run_nlp_task_pipeline()` requires a caller-supplied declarative Problem DSL. It stores only the digest/provenance of `semantic_candidate`; the candidate cannot mutate the Problem. Planning and verification operate on that explicit Problem. `execute_plan()` is deterministic state-model simulation, not external dispatch.

## Gaps that remain real

- The semantic graph is consumed by task-candidate preparation as the canonical typed projection and integrity boundary; its nodes and edges are not general planner/verifier inputs.
- `constraints` have one narrow, separately gated CSP proposal consumer: only `kind=comparison` with a declared caller-trusted variable, supported operator, exact primitive type, and finite domain is compiled. This is not a general TaskCandidate-to-Problem compiler and does not execute the solver.
- `entities`, `relations`, `temporal_context`, and `coreferences` are projected into task candidates but do not yet have trusted domain consumers or change planner/verifier decisions.
- `discourse_updates` are schema-validated and carried as append-only proposals. `NLPSystem._context()` reconstructs provenance-bearing update events from persisted interpretations, validates that each target is a prior persisted user-input turn, and calls `build_dialogue_state_proposal()`.
- `build_dialogue_state_proposal()` groups candidate updates by `(target_turn_id, target_field)` and can classify candidate proposals as pending review, superseded, duplicate, retracted, conflicted, or requiring clarification. It deliberately returns `applied=false`, `world_state_mutated=false`, and `dispatch_authority=none`; this is a proposal projection, not an accepted-state commit.
- `NLPSystem.process()` persists the new user turn and candidate interpretation, but does not persist a separate validated active dialogue-state projection or expose that projection as an accepted state to downstream business handlers. The next-turn context recomputes the proposal from the append-only interpretation history.
- Target-turn provenance validation does not prove that the model selected the correct entity, field, value, or semantic scope. Field-level scope, supplement-vs-replacement semantics, and conditional/temporal branch preservation still need adversarial tests and independent validation. No candidate proposal may become a verified world/business fact.
- There is no general, safe `TaskCandidate -> Problem DSL` compiler. Do not invent one by forwarding model fields. A future compiler must be domain-specific, schema-versioned, provenance-aware, and independently validated; unsupported or conflicting fields must remain unresolved.
- The current context-loss mechanism detects truncation and blocks confirmation, but it does not yet summarize and preserve all active user constraints across arbitrarily long conversations.
- Capability binding is a proposal boundary, not identity authentication, authorization, policy approval, explicit confirmation, or dispatch.

## Acceptance rule

A field is considered **consumed** only when a named downstream component reads it to change a validated decision and a positive plus adversarial negative test demonstrates that behavior. Merely persisting, displaying, hashing, or copying a field into another candidate object does not count as consumption.


## Narrow CSP consumer added after the original field map

The Runtime registers `nlp_task_candidate_csp_proposal` (v1) and `nlp_task_candidate_csp_proposal_v2`. Both reload the exact persisted latest user turn and interpretation, then pass the digest-verified TaskCandidate to `compile_task_candidate_to_csp()`. The compiler accepts only non-empty comparison constraints with exactly `kind`, `variable`, `operator`, and `value`; variables must exist in caller-supplied finite domains, types must match exactly, and ordering comparisons require numeric domains. Any unsupported or invalid constraint rejects the entire proposal.

The v2 endpoint additionally requires a versioned caller-authored contract containing contract identity/version and per-variable meaning, explicit unit, source, and finite domain. Its normalized contract receives an independent SHA-256 digest and is labelled `caller_asserted_not_independently_verified`. This digest protects integrity of the supplied contract; it does not authenticate the caller or prove the asserted meaning/unit/source is true.

The compiler calculates the Cartesian search-space size before producing a proposal and rejects values above `max_assignments`. It emits a review-only Problem-spec proposal with source-turn/interpretation mapping, `requires_human_review=true`, `executable=false`, `dispatch_authority=none`, and `world_state_mutated=false`. It does not invoke the planner, verifier, solver, external tools, or world-state mutation. A trusted caller still owns problem identity and variable domains.

Runtime tests exercise the registered handler path, including stale-turn rejection, unresolved ambiguity, malformed/mixed/non-finite domains, unknown variables, search-space ceiling, digest-envelope integrity, and no-dispatch guarantees. These tests establish the current proposal boundary; they do not establish that the model extracted the correct real-world variable, unit, relation, or user intent.


## CCL follow-up audit: proposal reducer versus durable dialogue state

The following distinction is normative for subsequent work:

| Layer | Current status | Permitted meaning |
|---|---|---|
| Original user turns | Persisted with turn IDs, role, source and timestamps | Immutable conversational evidence; not automatically verified world truth |
| Candidate interpretations | Persisted with semantic frame/graph and candidate epistemic status | Model-proposed interpretation only |
| Discourse-update event ledger | Reconstructed from persisted candidate interpretations, bounded for model context | Provenance-bearing proposals; not applied updates |
| Dialogue-state proposal projection | Recomputed by build_dialogue_state_proposal() from the bounded ledger | Candidate reconciliation labels such as pending review, superseded, conflicted or clarification-required |
| Accepted dialogue-state projection | Not yet a separately persisted, validator-approved versioned state in NLPSystem | Must not be implied to exist |
| World/business state and capability execution | Remain owned by existing domain, policy and capability layers | Never mutated or authorized by a language-model proposal |

### Safe next increment

Do not build another parser, reducer, conversation store, or business-state store. First extend tests around the existing proposal reducer and make the update semantics explicit. Only after those semantics are independently validated should a separate accepted dialogue-only projection be considered. If introduced, it must:

1. be derived only through a deterministic validator/reducer over persisted source turns and candidate events;
2. preserve original user turns and the append-only proposal history;
3. keep claims, verified facts, unresolved hypotheses and conditional branches as distinct epistemic types;
4. version and commit atomically with the conversation version, including CAS and idempotent retry behavior;
5. be scoped to dialogue continuity only, never silently mapped to employee, payroll, scheduling, finance or other business records;
6. retain source-turn and interpretation provenance for every projected field;
7. fail closed on missing context, conflicting updates, invalid scope, stale targets or uncertain supplement/replacement semantics;
8. feed the next model turn with explicit provenance and context-budget accounting;
9. be evaluated separately from semantic-frame exact match and separately from business workflow outcomes.

### Required adversarial tests before any accepted projection

- a local correction changes only its explicitly named field and retains all unrelated constraints;
- a correction with a wrong target, wrong entity or over-broad scope is unresolved;
- a supplement adds information without silently replacing an existing value;
- a retraction removes only the explicitly retracted candidate assertion and does not erase the original user turn;
- two conflicting corrections remain conflicted rather than last-write-wins;
- conditional and temporal branches remain separate;
- quoted, hypothetical and negated text does not become an active request;
- truncated context suppresses reconciliation;
- concurrent requests and idempotent replay cannot duplicate or reorder state transitions;
- no dialogue-state projection can authorize a business capability or mutate world state.

This audit is a static contract correction. It is not evidence that the accepted-state lifecycle or these additional tests have been implemented.
