# NLP semantic-field consumption audit

- Contract reviewed: `adgi-task-model-candidate-v1`
- Scope: current PR #4 implementation at `a1dabeb0023499b77a1b282ea70352baa5493f96`
- Status: code-path audit; this document does not claim that candidate semantics are verified facts or executable task inputs.

## Field-by-field map

| Provider semantic-frame field | TaskCandidate destination | Current downstream consumer | Authority / current status |
|---|---|---|---|
| `operation_hint` | `intent.operation_hint` | Candidate display/review only | Untrusted hint. Not a capability selector. |
| `user_goal` | `intent.user_goal` | Missing-goal check contributes an unresolved slot | Candidate goal only; not a Problem DSL. |
| `speech_act` | `intent.speech_act` | Candidate display/review only | Candidate classification only. |
| `arguments` | `candidate_arguments` | No consumer in `prepare_capability_binding_candidate`; binding requires caller-supplied `arguments` | Never copy directly into a write-capability request. |
| `entities` | `entities` | Candidate display/review only | Not resolved against authoritative employee/org data. |
| `relations` | `relations` | Candidate display/review only | Retained, not converted into verified predicates or planner constraints. |
| `constraints` | `constraints` | Candidate display/review only | Not yet compiled into Problem DSL constraints. |
| `temporal_context` | `temporal_context` | Candidate display/review only | Not yet normalized against a trusted clock/calendar or planner domain. |
| `coreferences` | `coreferences` | Candidate display/review only | Not yet committed into a provenance-preserving active-context ledger. |
| `ambiguities` | `unresolved_slots[]` | `review_status` gate | Any unresolved ambiguity keeps the candidate at `needs_clarification`. |
| `clarification_questions` | `unresolved_slots[]` | `review_status` gate | Any question keeps the candidate at `needs_clarification`. |
| Context truncation metadata | `provenance.context_truncated` and `context_loss_manifest`; `unresolved_slots[].kind=context_incomplete` | `review_status` gate | Fail-closed: incomplete context cannot become confirmation-ready. |
| Original user utterance | `source_text` and SHA-256 provenance | Candidate digest and capability-binding provenance | User source is retained; model-generated fields remain candidates. |

## Actual call path

1. `NLPSystem.process()` stores the user turn and `CandidateInterpretation`; provider output is explicitly candidate-only.
2. `prepare_task_model_candidate()` reloads the exact persisted user turn and interpretation, checks turn/conversation provenance, and copies semantic fields into a non-executable `adgi-task-model-candidate-v1` object.
3. `prepare_capability_binding_candidate()` accepts an explicit caller-supplied `capability_id` and explicit caller-supplied `arguments`. It validates those arguments against a trusted versioned schema. It does not read `intent.operation_hint` or `candidate_arguments` to select or populate a binding.
4. `run_nlp_task_pipeline()` requires a caller-supplied declarative Problem DSL. It stores only the digest/provenance of `semantic_candidate`; the candidate cannot mutate the Problem. Planning and verification operate on that explicit Problem. `execute_plan()` is deterministic state-model simulation, not external dispatch.

## Gaps that remain real

- The semantic graph is a review/audit representation; its nodes and edges are not currently planner/verifier inputs.
- `entities`, `relations`, `constraints`, `temporal_context`, and `coreferences` are preserved but do not yet have trusted domain consumers.
- There is no general, safe `TaskCandidate -> Problem DSL` compiler. Do not invent one by forwarding model fields. A future compiler must be domain-specific, schema-versioned, provenance-aware, and independently validated; unsupported or conflicting fields must remain unresolved.
- The current context-loss mechanism detects truncation and blocks confirmation, but it does not yet summarize and preserve all active user constraints across arbitrarily long conversations.
- Capability binding is a proposal boundary, not identity authentication, authorization, policy approval, explicit confirmation, or dispatch.

## Acceptance rule

A field is considered **consumed** only when a named downstream component reads it to change a validated decision and a positive plus adversarial negative test demonstrates that behavior. Merely persisting, displaying, hashing, or copying a field into another candidate object does not count as consumption.
