# NLP semantic-field consumption audit

> **Historical snapshot (2026-12-14):** this audit describes the named PR #4 implementation at that revision. It is not a claim that every listed downstream gap remains unchanged in the current repository; re-audit current consumers before using it as a release checklist.

- Contract reviewed: `adgi-task-model-candidate-v1`
- Scope: current PR #4 implementation on `chatgpt/nlp-system-integrated-20261214`
- Status: code-path audit; semantic-graph projection is now consumed by task-candidate preparation, but no model-produced field is thereby verified as a world fact or made executable.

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
- `discourse_updates` are schema-validated and carried as append-only proposals. There is not yet a dialogue-state reducer that computes superseded versus active candidate assertions. The current gate checks target-turn existence/order only; entity-level identity and scope semantics still require a trusted reducer.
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
