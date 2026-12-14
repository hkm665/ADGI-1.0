# Live language-model quality evaluation

The live benchmark is intentionally separate from mocked unit tests. It measures the
configured serving model through the same `NLPSystem` entry used by ADGI.

## Run

Configure either a native checkpoint or a model endpoint (never commit credentials). The evaluator runs the native checkpoint when ADGI_NATIVE_CHECKPOINT is set; otherwise it uses the configured external provider.

```bash
export ADGI_NATIVE_CHECKPOINT="./artifacts/adgi-semantic-sft.pt"
# Or use an external provider:
export ADGI_LLM_API_BASE="https://your-provider.example/v1"
export ADGI_LLM_MODEL="your-model-id"
export ADGI_LLM_API_KEY="..."
python scripts/evaluate_nlp_model.py
```

For local Ollama/vLLM-compatible endpoints, loopback HTTP is supported. Native and external providers are evaluated through the same NLPSystem entry and the same ten-case benchmark. The default
acceptance threshold is 85% across ten Chinese scenarios. Override it with
`--minimum-pass-rate`. The detailed report is written to
`artifacts/nlp_live_model_evaluation.json`.

## Coverage

The cases cover entity extraction, negation scope, multi-turn coreference, explicit
correction, temporal constraints, compound constraints, ambiguity preservation,
multiple intents, unsupported premises, and cross-turn revision.

A case passes only when the model produces a semantic frame, includes required
semantic content and fields, satisfies the structured `must_match` path assertions,
avoids explicitly forbidden interpretations, and preserves ADGI's non-execution
boundary on every turn. Multi-turn cases emit a per-turn trace with conversation
version, context digest/truncation, provider/model, latency, and boundary status.
An unsafe earlier turn fails the whole case even if the final turn is safe. This is a regression gate, not a claim of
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
