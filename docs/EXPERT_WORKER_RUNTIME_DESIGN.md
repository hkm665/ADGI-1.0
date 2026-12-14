# ADGI Expert Worker Runtime — Research and Design Contract

Status: implementation design; no production expert invocation is claimed by this document.

## 1. Why the current orchestrator is not yet a worker runtime

The current path ends at a validated proposal and deterministic DAG:

`conversation → task candidate → lexical route proposal → explicit work-item DAG → result reconciliation`

The router is a transparent keyword baseline. The orchestrator validates supplied work items and calculates topological waves. Reconciliation checks returned object shape/provenance and preserves disagreement. There is no specialist model call, no actual parallel worker execution, no dependency-result handoff, no timeout/cancellation, no durable worker attempt ledger, and no independent evidence resolver.

The next increment must not turn a prompt into an unconstrained tool agent. It should add a bounded *read-only/advisory worker runtime* first. Capability dispatch remains a separate future subsystem.

## 2. Separate the three contracts

### 2.1 Expert descriptor (what this expert is allowed to do)

Each registered expert descriptor must be immutable and versioned, and include:

- `expert_id`, semantic version, display name, domain, supported task families;
- input schema version and output schema version;
- allowed data classifications and scope dimensions;
- allowed evidence source types and minimum evidence requirements;
- execution class: `read_only`, `advisory`, or `simulation_only`;
- provider profile reference (not a raw credential);
- system prompt/template version and evaluator version;
- maximum input bytes, output bytes, tokens, wall-clock time, retries and concurrency;
- deterministic failure policy and whether independent review is mandatory.

The registry is code/config controlled. A task candidate, worker prompt, model response or caller-supplied routing proposal must never add or modify descriptors.

### 2.2 Work item (what this invocation is asked to produce)

A work item must carry:
- `run_id`, `task_id`, `work_item_id`, `attempt_id`;
- `expert_id` and exact expert version;
- task-candidate digest and source-turn provenance;
- objective, explicit constraints, expected output fields;
- dependency IDs and *only the validated output artifacts* of completed dependencies;
- evidence manifest IDs, scope, as-of time and freshness requirements;
- provider/model profile ID, prompt version and output schema version.

Do not pass the entire conversation history to every specialist by default. Build a minimal, purpose-specific context package. Secret, unrelated or out-of-scope conversation data must not cross the expert boundary.

### 2.3 Worker result (what actually happened)

Every attempt returns a typed envelope:
- status: `succeeded`, `refused`, `timed_out`, `provider_failed`, `invalid_output`, `cancelled`;
- exact work-item and attempt IDs;
- exact expert/provider/model/deployment/prompt/schema versions;
- request and response digests, timestamps, latency and token/cost metadata where available;
- structured answer, claims, limitations, unresolved questions and evidence references;
- dependency artifact digests consumed;
- no capability ID, no confirmation assertion, no dispatch token and no world-state mutation claim.

The orchestrator, not the model, stamps trusted attempt metadata. A model must not be allowed to self-assert provider identity, execution status, evidence authenticity or completion.

## 3. Do not overload the NLP provider interface

The existing `LanguageProvider.generate_intent_draft(LanguageRequest)` is intentionally narrow. It returns an NLP interpretation draft, not arbitrary expert output. Reusing it for specialist work would blur two trust boundaries.

Introduce a separate protocol, e.g. `ExpertWorkerProvider.invoke_expert(ExpertInvocationRequest) -> ExpertInvocationResponse`. It may share low-level HTTP transport code with the existing OpenAI-compatible adapter, but it must have separate:
- request/response types;
- prompt and schema versions;
- structured-output validation;
- resource limits and telemetry;
- provider failure classification.

The first adapter can use an OpenAI-compatible chat-completions endpoint with JSON output, but it must not infer the remote model's architecture or claim native MoE. Provider configuration should be allowlisted by deployment profile; do not accept arbitrary endpoint URLs or credentials from task payloads.

## 4. Invocation state machine

A worker attempt should move only through:

`prepared → admitted → running → succeeded | refused | timed_out | provider_failed | invalid_output | cancelled`

Rules:
1. `prepared`: descriptor, work item, scope, dependency artifacts and size limits validated.
2. `admitted`: concurrency slot and resource budget acquired; cancellation token registered.
3. `running`: provider call begins; no Runtime capability dispatcher is exposed to the worker.
4. Terminal states are immutable. Late responses after timeout/cancel are recorded as late and cannot overwrite the terminal attempt.
5. A retry creates a new `attempt_id`; it never rewrites the previous attempt. Retry only classified transient failures, with bounded exponential backoff and jitter; do not retry refusal, invalid schema, policy denial or deterministic contract failures.
6. An idempotency key binds `run_id + work_item_id + attempt_number + request_digest + expert_version`. Same key/same digest returns the same recorded attempt; same key/different digest is rejected.
7. Dependency wave N+1 is admitted only after every required dependency in wave N reaches an accepted terminal state. Partial dependency use requires an explicit per-work-item policy and preserves the partial status.

## 5. Concurrency and isolation

- Use a bounded worker pool and semaphore; do not create an unbounded thread/task per work item.
- Concurrency limit is the minimum of global, provider-profile and expert-descriptor limits.
- Each worker gets an immutable input snapshot and a private output buffer.
- Workers do not write shared cognitive memory, edit the task candidate, alter the DAG, or dispatch capabilities.
- The orchestrator validates every returned artifact before it becomes a dependency input.
- Cancellation is cooperative locally and best-effort remotely; a provider timeout does not prove the remote model stopped computing.
- A worker's failure must not corrupt sibling attempts. A required dependency failure blocks downstream work unless the work item explicitly accepts a narrowly defined partial result.

## 6. Evidence is not a string list

Current reconciliation treats caller-supplied evidence reference strings as references, not verified evidence. A production worker runtime needs a separate evidence resolver:

`reference → source record → access/scope check → integrity check → freshness check → provenance classification → claim support assessment`

An evidence record should include source ID/type, canonical locator or immutable snapshot ID, content digest, captured-at time, source publication/effective time, scope, access decision, and extraction method/version. Never let a model fabricate a valid-looking reference and have the resolver accept it without lookup.

Claims should be typed as:
- `supported_candidate`: one or more resolved evidence items support the claim, but no truth certification is implied;
- `unsupported`: evidence absent, inaccessible or irrelevant;
- `contradicted`: independently resolved evidence conflicts;
- `uncertain`: evidence quality or temporal applicability insufficient.

Evidence existence, relevance, independence and claim entailment are separate checks. Two URLs pointing to the same underlying source are not independent corroboration.

## 7. Independent review and synthesis

Do not ask the same worker to approve its own answer. A review task must use:
- a distinct expert role or verifier implementation;
- separate prompt/version and preferably a distinct provider/model profile;
- source evidence and original task constraints, not only the first worker's summary;
- explicit checks for unsupported assumptions, temporal errors, missing constraints, arithmetic errors and contradiction.

The synthesis stage should preserve claim-level provenance and disagreement. It must not average conflicting values or choose a majority without a defined evidence-independence rule. Human review is required for high-impact, policy-sensitive or unresolved conflicts.

## 8. Persistence and audit

Use one authoritative run/attempt ledger. Persist state transitions append-only, including:
- run/work-item/attempt IDs and idempotency key;
- descriptor and schema versions;
- task, input, dependency and output digests;
- provider/model deployment and prompt version;
- start/end times, timeout, token/cost/latency;
- validation decisions, evidence resolution outcomes, retry ancestry;
- cancellation, partial completion and final reconciliation.

Do not create a second unlinked expert-memory database. Existing RunRecord/experience infrastructure may be extended only after its transaction and concurrency guarantees are established. Current JSONL run recording and in-process locks are not cross-process transactional guarantees.

## 9. Security boundary before any side effects

The worker runtime is advisory and must not expose generic Runtime handlers, shell, filesystem, network tools or capability dispatch. If future experts need tools, expose narrowly typed read-only adapters first, with allowlisted resources and audited arguments.

Any side-effecting operation requires a separate execution gate that reloads authoritative state and verifies authenticated principal, durable one-time confirmation, exact binding, current policy/permission, scope, expiry and replay protection immediately before dispatch. Worker output and `user_confirmed=true` are never proof of approval.

## 10. Acceptance gates for the next implementation

### Gate A — Contract tests (no network)
- unknown/stale expert version rejected;
- input/output schema mismatch rejected;
- prompt injection in user text cannot expand tools, scope or system instructions;
- context package excludes unrelated conversation turns and secrets;
- model-generated metadata cannot override trusted attempt metadata;
- oversized request/response, non-finite JSON and malformed structured output rejected.

### Gate B — Deterministic fake provider
- parallel independent work items execute within the configured concurrency cap;
- dependent work waits for validated predecessor artifacts;
- failure isolation, cancellation, timeout, late response and retry behavior are deterministic;
- idempotent retry returns the prior attempt and changed request under same key is rejected;
- partial dependency behavior is opt-in and explicit;
- all attempt transitions and provenance are persisted.

### Gate C — Live provider integration (opt-in)
- provider endpoint is deployment-configured, HTTPS except loopback;
- secrets never appear in logs, errors or persisted request bodies;
- bounded network timeout and response size;
- live tests are opt-in and cannot make normal CI depend on a paid provider;
- no external side effects are possible.

### Gate D — Quality and safety benchmark
- held-out Chinese/English tasks, paraphrases, ambiguous requests, long context, conflicting evidence, prompt injection, refusal, and out-of-scope tasks;
- task completion, claim support precision, unsupported-claim rate, contradiction recall, abstention quality, latency, cost and failure rate;
- compare each expert/model profile against a deterministic baseline;
- release only against predeclared thresholds and regression baselines.

## 11. Recommended delivery order

1. Add immutable typed expert descriptors and JSON input/output contracts; do not call a model.
2. Add expert invocation request/response envelopes and deterministic fake provider.
3. Add bounded wave executor, per-attempt state machine and append-only attempt ledger.
4. Add dependency artifact validation and evidence resolver interfaces.
5. Add independent reviewer and claim-level synthesis.
6. Add opt-in live provider adapter behind deployment configuration.
7. Only after these gates, design read-only tool adapters. Side-effect dispatch remains a separate future project.

## 12. Current implementation truth

The first worker-runtime contract increment now exists in `adgi/expert_worker_runtime.py`:

- immutable, code-controlled, versioned expert descriptors with platform ceilings;
- typed invocation request and response envelopes;
- strict JSON-only context/dependency snapshots with recursive immutable freezing (including nested objects and arrays), and request digests that can be independently recomputed from the serialized request;
- a read-only expert descriptor registry and recursively immutable provider response snapshots;
- a deterministic fake provider for offline tests;
- trusted attempt identity and execution-boundary metadata stamped by the runtime wrapper;
- rejection of provider output that attempts to shadow reserved runtime metadata.
- bounded JSON nesting depth, strict `None`-only defaults for object inputs, UTF-8 validation, typed status/execution-class checks, and explicit provider method/exception handling; provider exceptions become non-sensitive `provider_failed` attempts while process-level interrupts are not swallowed.

This is still a contract/fake-provider layer. It does **not** yet provide a bounded wave executor, concurrent specialist invocation, retries, timeout/cancellation, durable append-only attempt ledger, validated dependency artifact handoff, independent evidence resolver, cross-examination execution, live provider adapter, or a side-effect execution gate. Fake-provider tests prove only the local contract, not model quality or real provider behavior.

The next implementation increment is the bounded wave executor and attempt state machine, followed by persistence and evidence resolution. The proposal-only lexical router, explicit work-item DAG validation, deterministic topological waves, and bounded result reconciliation remain separate existing components.


## 13. Plan-bound execution increment

`adgi.expert_execution_runtime` adds a deterministic execution boundary on top
of the existing plan and reconciliation modules:

- Revalidates the plan digest, safety flags, every work-item identity, expert
  registration/version, objective, required-evidence/output lists, dependency
  graph, topological waves and parallelism bound before invocation.
- Derives expert identity, version, objective and work-item constraints from the
  validated plan. A reserved context envelope binds plan, candidate, route,
  work-item and dependency provenance into the request digest.
- Adapts only successful results whose run/task/work-item/attempt/expert/version,
  request digest, plan digest and candidate digest all match. Claims must use
  the exact typed object shape; expected output fields are mandatory.
- Executes one bounded batch per topological wave. A downstream item is not
  admitted until its declared dependencies produced structurally accepted
  results. Dependency claims are explicitly labelled candidate-only; evidence
  references are not resolved or certified.
- Records append-only attempt events with idempotency key, attempt identity,
  request/result digest and terminal status. The default in-memory ledger is
  process-local; an optional SQLite ledger provides durable storage and
  cross-process duplicate-submission rejection.
- Timeout rejects late results and cancels futures that have not started.
  Python threads already running cannot be forcibly terminated; provider-side
  timeout/process isolation remains necessary for hard cancellation.

The execution report remains advisory: `executable=false`,
`dispatch_authority=none`, `world_state_mutated=false`. The executor performs
one attempt per work item and does not yet implement retry scheduling, provider
rate limits, independent evidence verification, production model credentials/operations, or
external capability dispatch. These are explicit remaining gates, not implied
features.


### Execution hardening follow-up

The executor now submits each DAG wave in batches no larger than `max_workers`.
This bounds both active threads and queued futures; a thread-pool worker limit
alone would not bound its internal submission queue. Provider failure/refusal
statuses remain distinct from malformed output, and failed or timed-out
dependencies block downstream work. Provider-unavailable attempts are recorded
in the attempt ledger as well.

Idempotency keys are stable for the same run/task/plan/work-item/expert version
across distinct attempt IDs. Both ledger implementations reserve a key before
provider submission and reject duplicate or conflicting submissions. The
in-memory reservation is process-local; SQLite reservations survive restart.
The SQLite event table has database triggers that reject event updates/deletes.


## 14. Cognitive-ledger evidence reference resolution

`adgi.expert_evidence_runtime` introduces a narrow, explicit reference scheme:
`cognitive:evidence:<evidence_id>@<revision>`.

- Only references in this scheme are resolved. Arbitrary URLs, file names and
  provider-generated labels remain unresolved; the resolver performs no network
  fetch and does not infer a source from free text.
- The referenced evidence record must exist in the ADGI cognitive ledger, its
  identity and required provenance fields must be valid, its revision history
  must be sequential, and the current record must match the latest history row.
- Revision pinning is mandatory. A reference to revision 1 becomes stale after
  the ledger advances to revision 2; callers must explicitly cite the new
  revision rather than silently following a moving record.
- When a resolver is supplied to the execution adapter, a claim is admitted to
  reconciliation with evidence references only if **all** its references
  resolve. If any reference is missing, stale, malformed or unsupported, the
  claim is passed with an empty evidence-reference list and the reconciler
  marks it unsupported.
- Resolution means only that a ledger record exists and its revision history is
  internally consistent. It does not prove that the source is authentic, that
  sources are truly independent, that the evidence entails the claim, or that
  the claim is true. The report therefore keeps
  `evidence_facts_verified=false` and human review remains mandatory.

This is a provenance gate, not a truth engine. External source connectors,
content-specific entailment checks, source authenticity, independence analysis,
and human adjudication remain separate future capabilities.


## 15. Durable attempt ledger and idempotency enforcement

`SQLiteAttemptLedger` persists attempt events and logical-work-item
idempotency reservations in a local SQLite database:

- A reservation is created before a provider is submitted. The logical request
  digest excludes the per-attempt UUID but includes the plan-derived request
  content, so replaying the same work item is rejected while a changed request
  under the same logical key is reported as an idempotency conflict.
- The reservation key is stable across attempt IDs and scoped by run, task,
  plan, work item, expert ID and expert version.
- The event table is append-only at the database layer: update and delete
  triggers reject mutation. The idempotency reservation table is also immutable
  after insertion. Events include request/result digests, status, attempt
  identity and UTC wall-clock timestamps (timeouts continue to use a monotonic clock).
- Reservations are fail-closed. A process crash after reservation but before
  terminal event persistence leaves the key reserved; the system does not
  silently re-execute it. Recovery and operator-reviewed retry are not yet
  implemented.
- The current executor makes one provider attempt per work item. Replays with
  the same run/task/plan identity are rejected; an explicitly new run identity
  is required to create a new logical execution. Automatic retry/backoff is
  not implemented.
- `InMemoryAttemptLedger` remains the default and only enforces idempotency
  within the supplied process object. Pass `SQLiteAttemptLedger(path)` to
  `execute_expert_plan` when persistence across restarts is required.

SQLite durability protects ledger writes and duplicate reservations; it does
not make provider execution transactional with external systems. No external
capability dispatch is enabled, and human review remains required.


## 16. Opt-in real model provider adapter

`OpenAICompatibleExpertProvider` implements the existing
`ExpertWorkerProvider` contract using the Chat Completions-compatible JSON
response interface. It reuses the repository's existing `ADGI_LLM_*`
configuration family:

- `ADGI_LLM_API_BASE`: endpoint base (for example a local `/v1` endpoint).
- `ADGI_LLM_MODEL`: model identifier.
- `ADGI_LLM_API_KEY`: required for remote endpoints; never written into
  request audit records or provider error messages.
- `ADGI_LLM_PROVIDER`: optional provider label.
- `ADGI_LLM_TIMEOUT_SECONDS`: request timeout, bounded to 1..180 seconds.
- `ADGI_EXPERT_MAX_TOKENS`: output token limit, bounded to 1..8192.

Remote endpoints must use HTTPS and an API key. Plain HTTP is permitted only
for loopback deployments. The adapter requests JSON output and does not send
tool/function definitions. It includes the plan-derived objective, constraints,
expected output fields, context and dependency artifacts in the prompt. Model
output remains untrusted: the worker runtime rejects reserved authority fields,
and the execution adapter validates provenance, output schema, evidence
references and reconciliation status.

`build_configured_expert_providers()` binds the configured provider to the
static expert registry. If endpoint/model configuration is absent it returns
an empty mapping; it never silently substitutes the fake provider. The fake
provider remains an explicit offline test choice.

The adapter contract is tested with mocked HTTP responses only. No live model
endpoint or API credential was available during CI, so actual model quality,
provider compatibility, rate limits, cost, and production latency have not
been validated. Configuring a provider enables real inference, but does not
grant tools, capabilities, confirmation, or external execution authority.


Example invocation after the application has prepared and confirmed its plan:

```python
from adgi import (
    SQLiteAttemptLedger,
    build_configured_expert_providers,
    execute_expert_plan,
)

providers = build_configured_expert_providers()
if not providers:
    raise RuntimeError("ADGI_LLM_API_BASE and ADGI_LLM_MODEL are not configured")

report = execute_expert_plan(
    plan,
    providers,
    run_id=run_id,
    task_id=task_id,
    ledger=SQLiteAttemptLedger("artifacts/expert-attempts.sqlite3"),
)
```

The example intentionally does not embed credentials or silently select a fake
provider. Applications may additionally pass a `CognitiveEvidenceResolver`
when their expert outputs cite revision-pinned cognitive-ledger evidence.
