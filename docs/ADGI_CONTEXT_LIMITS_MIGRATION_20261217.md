# ADGI context-limit migration audit — 2026-12-17

## Decision

The canonical request context is token-based:

- 128K tokens: first stable end-to-end acceptance milestone.
- 256K tokens: formal design target for the canonical 48-layer model.
- 512K tokens: later scale-up research target.
- 1M tokens: long-term research ceiling, not a current capability claim.

The token budget applies to the complete serialized request: system instructions, conversation history, current user input, retrieved memory, tool schemas/results and output reservation. It is not a per-message byte quota.

The former 614,400-byte / 600 KiB threshold is retired as a product or model-context constraint. A configurable 4 MiB raw UTF-8 safety guard remains as an allocation-protection policy. It is independent of the model token budget and can be tuned by deployment policy. Aggregate in-process evidence retention defaults to 64 MiB.

## Code and test migration

| Area | Previous behavior | Updated behavior |
|---|---|---|
| `adgi/context_intake.py` | `MIN_REQUEST_CAPACITY_BYTES=600*1024`, `MIN_REQUEST_BYTES` alias, 1 MiB default max | Removed the legacy minimum-capacity constants; configurable raw-byte safety default is 4 MiB |
| `adgi/long_context_runtime.py` | 614,400-byte per-input default and 6,144,000-byte aggregate retention default | 4 MiB configurable raw-input safety guard; 64 MiB aggregate retention; exact whole-request token budget remains authoritative |
| `scripts/benchmark_long_context_runtime.py` | Refused any source above 614,400 bytes | Accepts raw stress inputs up to 4 MiB; reports actual tokenizer token counts |
| `adgi/long_context_benchmark.py` | Default training probe used 614,400 bytes | Default probe is sized to exactly 128K tokens including BOS/EOS for the benchmark's byte tokenizer |
| Full-context compute tests and benchmark | 614,400-token estimate and 300 chunks at 2,048 tokens | 256K-token estimate and 128 chunks; attention ratio expectation updated to 1/128 |
| Intake/runtime tests | Treated 600 KiB as a required/maximum boundary | Exercise 4 MiB intake safety, one-MiB runtime input above the retired threshold, 128K token milestone and 256K compute estimates |

## Documentation migration

Updated:
- `docs/ADGI_48L_600KB_CONTEXT_ARCHITECTURE.md` — canonical 48L / 128K / 256K decision; old byte limit marked retired.
- `docs/ADGI_80L_600KB_CONTEXT_ARCHITECTURE.md` — explicitly historical/superseded; 80L remains research-only.
- `docs/ADGI_LONG_CONTEXT_RUNTIME_CONTRACT.md` — bounded runtime, 4 MiB raw safety guard and 64 MiB retention.
- `docs/ADGI_PRETRAINING_AND_RUNTIME_CONTEXT_CONTRACT.md` — separates token context, raw-byte safety, training sequence length and corpus volume.
- `docs/ADGI_FULL_CONTEXT_COMPUTE_CONTRACT.md` — examples rescaled to 256K tokens; compute figures are estimates, not measured performance.
- `docs/ADGI_MULTIDOCUMENT_CMR_PRETRAINING.md` and `docs/ADGI_PRETRAINING_MEMORY_GRADIENT_DIAGNOSIS.md` — no longer describe 600 KiB as the runtime acceptance target.

## Guardrails retained

1. Byte length is not token count; exact production tokenizer accounting is mandatory.
2. The token budget must count the complete canonical serialized prompt once, including framing and output reserve.
3. Over-budget requests fail before model execution; no silent truncation.
4. The 4 MiB byte guard is only a resource-safety setting; passing it does not imply 128K/256K context support.
5. The 4,096-token active compute window and 1M RoPE position ceiling are not total-context capability claims.
6. 128K/256K acceptance still requires real-checkpoint end-to-end coverage, long-range quality, and named-hardware resource measurements.

## Audit boundary

A source/document/test audit was performed over the repository's context-, runtime-, pretraining-, ingress- and full-context-related modules and artifacts. Active 614,400-byte enforcement constants were removed from the inspected request path, intake path and runtime benchmark. Remaining mentions of 600 KiB / 614,400 bytes in the updated context documents are explicitly historical/retired examples or regression-test labels, not active product limits.

## Validation status

The changes are committed to the alpha.89 candidate branch. Exact-head CI is pending; no test pass, 128K capability, 256K capability, package release or deployment is claimed by this document.
