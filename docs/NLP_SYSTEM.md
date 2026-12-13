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

## Security and execution boundary

The NLP subsystem may identify a semantic operation hint and candidate arguments. It cannot choose a registered capability, authorize it, assert user confirmation, mutate world state, promote memory, or execute a tool. ADGI Runtime, policy checks, capability schema validation and any required user confirmation remain mandatory downstream gates.

## Validation

Run:

```bash
python -m unittest tests.test_nlp_system tests.test_language_provider tests.test_language_understanding
```

CI must also run the complete repository regression suite. Mock-provider tests validate contracts and orchestration only; a live-provider end-to-end test requires an explicitly configured model endpoint and must be reported separately.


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
persistence. Do not invent or substitute placeholder metadata. Semantic retrieval and
ExperienceMemory plan reconstruction remain separate, guarded stages.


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
