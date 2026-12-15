# ADGI Integrated NLP System

## Purpose

`adgi.nlp_system.NLPSystem` is the conversation-aware natural-language ingress layer. It combines the configured LLM provider with ADGI's semantic-frame and semantic-graph boundary, and retains provenance-labelled conversation turns so later requests can resolve references against prior dialogue.

It is an orchestration layer around a serving LLM. It does not train foundation-model weights and does not claim human-level open-domain understanding.

## Configure a model provider

The existing OpenAI-compatible adapter reads:

- `ADGI_LLM_API_BASE`: API base URL (for example, an OpenAI-compatible `/v1` endpoint).
- `ADGI_LLM_MODEL`: model identifier.
- `ADGI_LLM_API_KEY`: required for remote HTTPS endpoints; do not commit secrets.
- `ADGI_LLM_PROVIDER`: optional provider label.
- `ADGI_LLM_TIMEOUT_SECONDS`: optional request timeout.

Remote endpoints must use HTTPS and an API key. Plain HTTP is permitted only for loopback development endpoints such as local Ollama/vLLM. If no provider is configured, the system returns `unavailable`; it never fabricates a semantic result.

## Python API

```python
from adgi import NLPSystem, NLPConfig, InMemoryConversationStore

store = InMemoryConversationStore()
nlp = NLPSystem.from_environment(
    store=store,
    config=NLPConfig(context_turn_limit=16, context_char_limit=16000),
)

first = nlp.process("conversation-001", "员工 E-100 原来属于销售部")
second = nlp.process("conversation-001", "不对，他现在调到市场部了")

assert second["conversation_version"] == 2
assert second["dispatch_authority"] == "none"
assert second["world_state_mutated"] is False
```

## Runtime capability

The static capability registry exposes `nlp_system_process` with:

- Required: `conversation_id`, `text`
- Optional: `request_id`, `expected_version`, `conversation_db_path`,
  `cognitive_state_path`, `scope`

It is invoked through the ADGI Runtime capability interface. Without a database path,
the default runtime store is process-lifetime in-memory and is explicitly labelled in
each result. Set `ADGI_CONVERSATION_DB_PATH` or pass `conversation_db_path` to select
the durable `SQLiteConversationStore` with transactional compare-and-swap and request
idempotency. Supplying `cognitive_state_path` additionally records a successful
semantic frame as a candidate in the existing `CognitiveStateStore`; it is never
automatically validated.

## State and epistemic contract

- User utterances are stored as `user_input`.
- Model interpretations are stored separately as `candidate_not_verified_fact`.
- Prior model interpretations are passed back as candidates, never silently promoted to facts.
- Conversation versions use optimistic concurrency; stale writes fail with `ConversationConflict`.
- Context is bounded by turn and character limits; truncation is surfaced in the response.
- Missing provider, provider failure, ambiguity and clarification remain explicit outcomes.

### Append-only dialogue update ledger

Each persisted semantic interpretation may propose cross-turn updates through
`discourse_updates` (supplement, correction, retraction, clarification, or
contradiction). On subsequent turns, `NLPSystem._context` derives a compact
`discourse_update_ledger` from the retained interpretation history. Each event
carries a stable digest-based event ID, its source turn and interpretation IDs,
the proposed update, the original epistemic status, and `applied=false`.

The ledger is a replayable view of proposals, not an applied dialogue-state mutation.
Each proposed `target_turn_id` is checked against persisted turn provenance and receives
one of five validation statuses: `resolved_user_turn`, `unknown_target_turn`,
`target_is_not_user_input`, `target_not_specified`, or `target_not_prior_user_turn`. Only an existing turn whose
role is `user`, source is `user_input`, and position precedes the interpretation's
source turn is labelled as a resolved user target. A later user turn is marked
`target_not_prior_user_turn`; existence alone is not sufficient. This check validates provenance and
ordering only; it does not prove that the proposed correction
is semantically justified, and it never applies the update. The prompt tells the model
not to supersede statements using unknown or non-user targets.

It is passed separately from the eight most-recent detailed interpretation
candidates so a correction can remain visible after its full interpretation leaves
that short window. The prompt explicitly treats ledger entries as unverified
proposals. The context currently carries at most 32 events; additional events or
events removed to satisfy the character budget are counted and hashed in the
context-loss manifest, which forces the existing incomplete-context/clarification
path. The source history remains bounded by `max_interpretations`; when that retention
window is saturated, context is conservatively marked incomplete and the existing
clarification gate applies rather than claiming full continuity. This ledger is not
yet a replacement for an independently durable, tenant-scoped memory store.

## Security and execution boundary

The NLP subsystem may identify a semantic operation hint and candidate arguments. It cannot choose a registered capability, authorize it, assert user confirmation, mutate world state, promote memory, or execute a tool. ADGI Runtime, policy checks, capability schema validation and any required user confirmation remain mandatory downstream gates.

## Validation

Run:

```bash
python -m unittest tests.test_nlp_system tests.test_language_provider tests.test_language_understanding
```

CI must also run the complete repository regression suite. Mock-provider tests validate contracts and orchestration only; a live-provider end-to-end test requires an explicitly configured model endpoint and must be reported separately. The live dialogue benchmark also fails a case if any turn reports truncated context or `incomplete_requires_clarification`; a model must not receive a continuity pass when the context needed to interpret the turn was discarded.


## Cognitive memory bridge

The runtime capability `nlp_system_process` can connect a completed NLP interpretation
to the existing `CognitiveStateStore` when the caller supplies an explicit
`cognitive_state_path`; no parallel memory database is created. The lower-level
`nlp_candidate_record` capability is available for controlled replays. The bridge
requires provenance fields `conversation_id`, `turn_id`, `interpretation_id`,
`raw_text`, `semantic_frame`, `provider`, `model`, and `prompt_version`.
An optional `scope` object records the applicability boundary.

The bridge writes one provenance-bearing evidence record and one claim with status
`candidate`. Repeating the same interpretation ID with identical content is idempotent;
reusing that identity with changed content is rejected. It never sets a claim to
`validated`, never authorizes reuse, and never invokes a capability. Existing
CognitiveStateStore review, counterevidence, dependency invalidation, and explicit
validation remain authoritative.

This is an opt-in automatic bridge from the NLP Runtime capability into the existing
candidate ledger, not automatic promotion or a complete retrieval-to-plan pipeline.
Provider/model identity is read from the actual NLP audit; missing metadata blocks
persistence. Do not invent or substitute placeholder metadata. Semantic retrieval remains lexical and advisory. The bounded pipeline below now orchestrates it with the existing planner and verifier without granting the model execution authority.


### Guarded memory retrieval

The runtime capability `nlp_memory_retrieve` delegates to
`CognitiveStateStore.find_reusable_knowledge`. It returns only conditional or
validated claims whose evidence revisions, counterevidence, dependencies, and
requested scope checks pass. Candidate NLP interpretations are deliberately
excluded from reusable-knowledge results. The current matcher is deterministic
lexical token overlap (including Chinese bigrams), not embedding or semantic
similarity. Results remain advisory and must be revalidated against the current
task before transfer. No planner or executor is invoked by retrieval.


When `cognitive_state_path` is omitted, NLP processing does not silently write to a
default file; the response reports `memory_record.status=not_configured`. If a provider
does not supply auditable provider/model identity, the candidate is not persisted.
This keeps provenance explicit and avoids fabricated model metadata.


### Durable conversations and request idempotency

`SQLiteConversationStore` uses SQLite transactions (`BEGIN IMMEDIATE`), WAL mode,
optimistic version checks, and an atomic conversation-state + request-result commit.
The Runtime selects it only when `ADGI_CONVERSATION_DB_PATH` or the explicit
`conversation_db_path` input is supplied; otherwise it reports
`process_lifetime_in_memory`. A caller-provided `request_id` is idempotent within a
conversation: a retry with identical text returns the stored response without another
provider call, while reuse with different text is rejected. Callers should always
supply stable request IDs for network retries.

When the model returns `response_draft` or clarification questions, the conversation
stores them as assistant turns with source `model_candidate`; they are context, not
verified facts or user-confirmed outcomes. The full serialized context budget includes
prior interpretations, user turns, and context rules. Older candidates/turns are
dropped first; if even the minimal safe envelope cannot fit, processing fails explicitly.


### Bounded NLP-to-planning vertical pipeline

The Runtime capability `nlp_task_pipeline` connects the existing subsystems in one
auditable path:

1. Accepts `conversation_id`, `task_id`, `run_id`, the original user text, and an
   explicit declarative Problem DSL.
2. Optionally retrieves reusable, scope-checked knowledge from the existing
   CognitiveStateStore before planning. The result is advisory; unvalidated NLP
   candidate claims remain excluded.
3. Reads prior successful RunRecords through the existing ExperienceMemory,
   reconstructs each sequence against the current Problem, and independently
   re-verifies it with the current verifier.
4. Generates fresh candidates with the existing bounded planner and independently
   verifies every candidate. A recalled plan is never trusted merely because it
   passed verification in an earlier run.
5. Simulates the selected verified plan with the deterministic state-model executor
   and appends a RunRecord to the existing JsonlMemory format.
6. That same append-only RunRecord JSONL is the source for future ExperienceMemory
   retrieval; no second episodic database is introduced. Failed/unverified records
   are retained for audit but are not reusable experiences.

Required inputs include `conversation_id`, `task_id`, `run_id`, `user_text`,
`problem`, and `run_history_path`. Optional inputs include
`semantic_candidate`, `cognitive_state_path`, `scope`, `candidate_limit`,
`experience_limit`, and `memory_limit`.

Important boundary: the Problem DSL must be explicitly supplied by a trusted caller
and is compiled/validated by ADGI. A model semantic frame is retained only as
provenance and cannot modify the executable problem, goal, operators, permissions,
or confirmation state. The current pipeline performs deterministic simulation only;
it does not dispatch external capabilities or claim that the DSL matches real-world
conditions. External actions still require the existing Runtime workflow and its
capability schema, policy, permissions, confirmation, and execution gates.

A stable `run_id` is idempotent for sequential retries: the original RunRecord is
returned when the request digest matches, and reuse with different inputs is rejected.
The append-only JSONL adapter is not a cross-process transactional ledger; deployments
must serialize writers until that adapter's concurrency contract is upgraded.


### Provenance-bound task-model candidate

The Runtime capability `nlp_task_model_candidate` loads a conversation from the same
conversation store used by `nlp_system_process` and requires the exact
`conversation_id`, `turn_id`, and `interpretation_id` returned by that process.
It rejects missing IDs, cross-turn interpretation references, assistant/model-generated
turns, stale user turns superseded by a later user message, and interpretations without
a usable semantic frame. Candidate preparation must therefore use the latest user
utterance and its own interpretation after any correction or clarification.

The resulting `adgi-task-model-candidate-v1` is a reviewable, non-executable
normalization of the semantic frame. It preserves source text digest, turn and
interpretation provenance, candidate entities/arguments/constraints/temporal context,
and explicit unresolved slots. Missing goal, unknown operation hint, ambiguities, or
clarification questions block the candidate at `needs_clarification`; otherwise it
remains `awaiting_user_confirmation`. Both states have
`executable=false`, `capability_id=null`, `user_confirmed=false`, and
`dispatch_authority=none`.

The task candidate now validates and consumes the persisted semantic graph as its
canonical projection when one is present. It checks graph schema/epistemic status,
unique node IDs, edge endpoints, required typed-node values, and recomputes the
graph from the persisted source utterance plus semantic frame to detect drift.
Legacy interpretations without a graph remain readable through the prior frame
projection. This is still candidate normalization, not factual grounding or planner
constraint compilation.

### Multi-turn discourse correction events

The provider contract accepts optional `discourse_updates` as typed candidate events:
`supplement`, `correct`, `retract`, `clarify`, `contradict`, or `unknown`.
Each event declares `resolved`, `ambiguous`, or `unresolved` status and may cite
`target_turn_id`, `target_entity_id`, `target_field`, prior/new values, scope, and
rationale. A resolved correction/retraction/clarification/contradiction must cite a prior
`target_turn_id`; task-candidate preparation verifies that the referenced turn exists
and precedes the current turn. Missing or non-prior targets become unresolved slots.
These events are represented as `discourse_update` nodes in the semantic
graph and carried into the reviewable task candidate.

Prior interpretations remain provenance-labelled candidates in later model context.
A correction is not silently applied to stored user statements or world state:
ambiguous/unresolved updates block confirmation, and even a resolved event is only
an append-only proposal (`dialogue_update_policy=append_only_proposal_not_applied`).
The current `adgi.dialogue_state.build_dialogue_state_proposal` adds a conservative,
non-mutating review projection over these events. It only reconciles explicitly
`resolved` proposals with a provenance-validated prior user target and a named field.
Sequential revisions supersede earlier *candidates* only when the declared
`previous_value` matches the prior candidate value; divergent proposals become
`conflicted`, retractions remain `retracted_candidate`, and incomplete or untrusted
updates require clarification. A retraction is accepted as a candidate only when its
`previous_value` matches the currently proposed value. If upstream context was truncated,
all otherwise-pending candidates are downgraded to clarification-required. This projection
is not a canonical fact store: it does not alter the append-only ledger, promote facts,
mutate world state, or authorize dispatch.

This stage does not bind operation hints to Runtime capability IDs and does not
compile a Problem DSL. A separate trusted domain adapter and an explicit
confirmation/authorization workflow are still required before any action can be
considered. A durable conversation database must be configured consistently for
both NLP processing and candidate preparation; otherwise the process-local store
is used and explicitly reported.


## Explicit capability-binding candidate

The `nlp_capability_binding_candidate` Runtime capability adds a guarded bridge
between a clarification-complete task candidate and the static capability
registry. It requires the caller to provide an explicit `capability_id` and an
explicit `arguments` object. The model's `operation_hint` and
`candidate_arguments` are never used to select or populate a capability call.

The stage verifies the task-candidate digest, source-text provenance digest,
clarification status, and non-executable state. It then checks the selected
capability exists in the static registry and that argument names satisfy the
registry's documented required/optional field list. Unknown and missing fields
are rejected. Unsupported contract syntax fails closed.

The typed schema registry is versioned as `adgi-capability-input-schema-v1`
and currently enables only a deliberately small allowlist:
`bounded_counter_problem_modeling`, `nlp_task_model_candidate`, and
`nlp_system_process`. Other capabilities fail closed at the binding stage until
their schemas are explicitly authored and tested. The implemented JSON Schema
subset checks scalar types (including the bool-vs-integer distinction), required
fields, unknown fields, string minimum length, numeric bounds, and enums; nested
objects/arrays can be validated through explicit property/item schemas.

This is still not an authorization system. The candidate digest is a content
integrity check, not a signature or proof of who created the candidate; source
provenance remains traceable data, not authenticated identity. The stage does
not authorize the caller, evaluate policy, collect confirmation, compile an
executable workflow, or dispatch a capability. Its output remains
non-executable, unconfirmed, and without dispatch authority. Identity-bound
confirmation, policy/permission checks, and trusted provenance are still
required before real actions.


The native provider also enforces its own tokenizer budget for the derived discourse-update ledger. If the ledger is too large, it removes oldest events first, records the dropped event IDs/count/digest in `context_loss_manifest.native_token_budget`, and marks continuity incomplete; it never silently treats omitted correction history as retained context.


### Incomplete-history reconciliation is fail-closed

The dialogue-state projection does not retain decisive local statuses when its event
history is incomplete. If any relevant context was truncated, every visible update
(including locally detected conflicts, retractions, duplicates and supersessions) is
downgraded to `needs_clarification`; its prior local status is retained only as
`pre_incomplete_status` for diagnostics. Conflict, supersession and retraction
summary counts are reset because the visible subset cannot establish a complete
history. The projection marks `reconciliation_suppressed=true`. This remains a
non-mutating candidate view and never applies facts or dispatches actions.
