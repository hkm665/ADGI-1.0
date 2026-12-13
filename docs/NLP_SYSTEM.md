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
- Optional: `request_id`, `expected_version`

It is invoked through the ADGI Runtime capability interface. The default runtime store is process-lifetime in-memory and is explicitly labelled in each result. It does not survive process restarts. A production service must inject a durable `ConversationStore` implementation with transactional compare-and-swap semantics.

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
