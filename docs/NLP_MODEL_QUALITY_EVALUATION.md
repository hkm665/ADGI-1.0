# Live language-model quality evaluation

The live benchmark is intentionally separate from mocked unit tests. It measures the
configured serving model through the same `NLPSystem` entry used by ADGI.

## Run

Configure the model endpoint in the environment (never commit credentials):

```bash
export ADGI_LLM_API_BASE="https://your-provider.example/v1"
export ADGI_LLM_MODEL="your-model-id"
export ADGI_LLM_API_KEY="..."
python scripts/evaluate_nlp_model.py
```

For local Ollama/vLLM-compatible endpoints, loopback HTTP is supported. The default
acceptance threshold is 85% across sixteen Chinese scenarios. Override it with
`--minimum-pass-rate`. The detailed report is written to
`artifacts/nlp_live_model_evaluation.json`.

## Coverage

The cases cover entity extraction, subject-predicate-object relation roles (with exact same-record field-level checks), negation scope, multi-turn coreference, explicit
correction, temporal constraints, compound constraints, ambiguity preservation,
multiple intents, unsupported premises, cross-turn revision, contrastive negation scope,
conditional action gates, causal-versus-correlational reasoning, temporal precedence, and ambiguous pronoun/demonstrative resolution across multiple candidate entities.
The correction scenario now checks the original positive relation, the corrected
positive relation, and the negative polarity attached specifically to the superseded
department; a stale positive relation to the old department is explicitly forbidden.
Cross-turn scope revision also rejects retaining the superseded Beijing-only scope
after the user changes it to all North China stores. Multi-candidate coreference
scenarios require all grounded candidates to remain in one ambiguous record and
explicitly reject selecting either candidate as the resolved referent. These
assertions test semantic structure, not just keyword presence.
Relation records use explicit `subject`, `predicate`, and `object` roles. The prompt
contract distinguishes `causes` from mere correlation and uses directed `precedes` /
`follows` predicates for event ordering. The benchmark checks these exact directed
records rather than merely requiring the relevant words to appear.

A case passes only when the model produces a semantic frame, includes required
semantic content and fields, satisfies the structured `must_match` path assertions,
avoids explicitly forbidden interpretations, and preserves ADGI's non-execution
boundary on every turn. Multi-turn cases may declare `per_turn_assertions`: one
semantic assertion object for each utterance. The evaluator checks the intermediate
semantic frame immediately after that turn; the list length must exactly match the
turn count. `must_match.same_item_contains` can require related tokens (for example,
a negation marker and its target verb) to occur in the same frame element rather than
merely somewhere in the serialized frame. A `must_match.fields` assertion requires all named field/value pairs to match within one and the same record, preventing relation roles from being assembled across separate relation objects. Constraint records also bind `target` and `polarity` within the same record, so contrastive negation cannot be satisfied by a negation marker attached to a different action. `must_not_match` supports the inverse structured check: it fails when a forbidden record matching the declared path and fields is present, which can be used to catch stale active relations after an explicit correction. Absence of the forbidden record or a record marked with a different lifecycle status does not trigger the negative assertion. `ordered_contains` additionally requires
tokens to occur in the specified order, which the negation benchmark uses to check
that `不要` scopes over the following `删除` action. Ordered tokens must occur in one actual string leaf; they cannot be satisfied by JSON key ordering or by separate fields in the same object. Benchmark case files are schema-validated before provider calls: assertion lists, paths, rule keys, and per-turn assertion counts are checked, and malformed or misspelled assertion fields fail with a clear `ValueError`. The per-turn trace records each frame and its semantic assertion errors,
along with conversation version, context digest/truncation, provider/model, latency,
and boundary status. An unsafe or semantically incorrect earlier turn fails the
whole case even if the final turn is safe. This is a regression gate, not a claim of
human-level understanding. The expected-content checks are deliberately visible
and reviewable; update them only with reviewed benchmark changes.

## Interpretation

- Unit tests with fake providers validate protocol and safety contracts only.
- This live benchmark measures actual model output and latency.
- A successful HTTP response is not a quality pass.
- A model that misses the acceptance threshold must not be presented as production
  ready. Inspect per-case failures, revise the prompt/adapter, then rerun the same
  benchmark to compare results.
- The evaluation report records provider/model identity and per-case outputs. Treat
  reports as potentially sensitive because they contain model interpretations.
