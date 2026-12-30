# OASST1 Prompt-Replay Window Audit — 2026-12-30

## Status

- Scope: data-conditioning and token-cost audit only.
- Source branch: `research/oasst1-prompt-replay-windows-20261230`.
- Completed baseline/replay audit: GitHub Actions run `52719128497`, exact HEAD `996b3cef1b6ba64e14cea5f58fc6eba65a090a1e`, conclusion `success`.
- Artifact: `18228071614`, SHA-256 `15812d5cf7e6a102939eeb29e269420ab976dbb3d65eb88860e037030d927092`.
- This did not train a model, change the production data pipeline, or authorize formal pretraining.

## Matched split

All four context-length reports use the same 3,000 source documents, 2,700 train documents, and 300 validation documents, with seed 17 and validation fraction 0.1.

- Train document-ID SHA-256: `d23f0c6f13e93283b774dea432f62c7c1e5c71b5738bde2602d6ad3ab78ae056`
- Train document-order SHA-256: `6d6d18174b0b214fa9f73068408728b84ec2ef912b19caf9078aff810a37a7fc`
- Validation document-ID SHA-256: `b8283a05512055b9d0ceb24bf969960201f62901d8bf8b0e1ba8cdedc764868c`
- Validation document-order SHA-256: `9bb3e884727541064c52dc2ed33110da5809b93a76074a7ba204106551f39266`

The workflow downloaded the prior context-length audit artifact and verified all four fingerprints exactly.

## Results

The audit covers 1,927,823 assistant answer-body target tokens across 5,074 assistant turns. EOS targets are covered by the separate EOS audit and are not counted here.

| max_seq_len | Fixed-stride mean question-content visibility | Prompt replay question retention | Model input tokens per supervised target |
|---:|---:|---:|---:|
| 128 | 14.62% | 96.05% | 15.60 |
| 256 | 31.58% | 98.53% | 10.13 |
| 512 | 56.98% | 99.43% | 8.80 |
| 1024 | 82.15% | 99.85% | 5.95 |

The fixed-stride baseline is calculated at each answer target position using the exact one-token-overlap block alignment in `TokenBlockDataset`. Prompt replay is a hypothetical strategy that repeats role headers and the latest question tokens before each answer chunk. The cost metric counts shifted model input positions (sequence length minus one) across chunks.

## Interpretation

1. The current short fixed-stride windows can leave much of the corresponding user question outside the causal input context. This is a real property of the audited OASST1 training split, not merely a synthetic fixture.
2. Repeating the question before every answer chunk raises measured question visibility substantially, but the input cost is very high: roughly 5.95–15.60 model input positions per supervised target, depending on context length.
3. Prompt replay truncates questions that exceed the available prompt budget. The reported retention is therefore not universally 100%.
4. The initial replay estimator did not preserve earlier answer history. It is not a valid production windowing design and does not demonstrate any improvement in loss or dialogue quality.
5. These results do not establish that context truncation caused the earlier generation collapse. That pilot was also severely undertrained from random initialization; multiple factors remain.

## Follow-up: rolling answer history

A second audit prototype now simulates repeating the question and role headers while also carrying a rolling suffix of the already-generated portion of the same assistant answer as context. It varies history caps of 16, 32, 64, and 128 tokens at each tested context length.

This prototype:
- keeps every answer target exactly once as a supervised target;
- treats prior answer history as context-only in its cost accounting;
- allocates the finite window between question tail and prior answer history;
- measures the question-retention / history-retention / compute trade-off.

Exact-HEAD history audit completed successfully:
- Run `52720261907`, HEAD `9f717ebb3c9c11a0e253dc684a470c37b36a4d27`.
- Artifact `18227538257`, SHA-256 `9a5fff54ee3527596b1efe03fb5e886d14d6b9d1cc78074c77d13d8b7c5c1803`.
- Compile, unit tests, all four context-length audits, and exact train/validation fingerprint checks passed.

### History-reserved policy results

| max_seq_len | History cap | Question retention | Mean history tokens/chunk | Mean answer targets/chunk | Model input tokens / target |
|---:|---:|---:|---:|---:|---:|
| 128 | 16 | 95.04% | 15.56 | 6.51 | 19.42 |
| 128 | 32 | 93.60% | 30.99 | 5.04 | 25.12 |
| 128 | 64 | 87.73% | 61.84 | 2.90 | 43.67 |
| 128 | 128 | 24.70% | 119.59 | 1.22 | 104.41 |
| 256 | 16 | 98.40% | 14.85 | 23.23 | 10.69 |
| 256 | 32 | 98.26% | 29.64 | 20.44 | 12.20 |
| 256 | 64 | 97.87% | 59.05 | 16.50 | 15.21 |
| 256 | 128 | 96.42% | 119.27 | 9.26 | 27.35 |
| 512 | 16 | 99.40% | 13.62 | 52.50 | 9.01 |
| 512 | 32 | 99.37% | 26.94 | 51.91 | 9.13 |
| 512 | 64 | 99.31% | 53.62 | 47.19 | 10.13 |
| 512 | 128 | 99.17% | 105.49 | 41.97 | 11.51 |
| 1024 | 16 | 99.84% | 10.77 | 121.64 | 6.67 |
| 1024 | 32 | 99.83% | 22.32 | 110.37 | 7.53 |
| 1024 | 64 | 99.82% | 45.49 | 101.13 | 8.39 |
| 1024 | 128 | 99.78% | 91.21 | 92.21 | 9.38 |

The ratio is total shifted model-input positions divided by supervised answer-body targets, not a measured wall-clock slowdown. A higher history cap can sharply reduce answer targets per chunk and raise total computation. At 128 tokens, a 128-token history cap is pathological: it leaves almost no room for the question or new answer. At 512 and 1024, caps 16–32 retain nearly all of the question with much lower overhead than larger history caps, but they preserve only a short same-answer suffix.

### Question-first allocation comparison

A second policy uses the same total context budget but gives the current question priority, then uses only remaining slack for the rolling same-answer suffix. Exact-HEAD run `52720773084` passed compilation, unit tests, four context-length audits, and exact split-fingerprint verification. Artifact `18227054545`, SHA-256 `e4337c8866df8f1d6eea7146d959c29af4347edc00b9b6d9d9a922743be0c881`.

| max_seq_len | History cap | Question-first retention | Mean history tokens/chunk | Model input tokens / target |
|---:|---:|---:|---:|---:|
| 128 | 16 | 96.05% | 3.36 | 19.42 |
| 128 | 32 | 96.05% | 9.82 | 25.12 |
| 128 | 64 | 96.05% | 29.13 | 43.67 |
| 128 | 128 | 96.05% | 66.96 | 104.41 |
| 256 | 16 | 98.53% | 2.13 | 10.69 |
| 256 | 32 | 98.53% | 6.51 | 12.20 |
| 256 | 64 | 98.53% | 17.71 | 15.21 |
| 256 | 128 | 98.53% | 61.22 | 27.35 |
| 512 | 16 | 99.43% | 1.34 | 9.01 |
| 512 | 32 | 99.43% | 2.78 | 9.13 |
| 512 | 64 | 99.43% | 8.62 | 10.13 |
| 512 | 128 | 99.43% | 23.53 | 11.51 |
| 1024 | 16 | 99.85% | 1.42 | 6.67 |
| 1024 | 32 | 99.85% | 4.51 | 7.53 |
| 1024 | 64 | 99.85% | 9.68 | 8.39 |
| 1024 | 128 | 99.85% | 17.84 | 9.38 |

The question-first policy preserves the same question-retention level as prompt replay without answer history, while using leftover context for same-answer history. For a fixed context length and history cap, both allocation policies have the same model-input cost and chunk count: they redistribute context slots between question and answer history rather than changing total window occupancy. The reserve-history policy favors same-answer history; question-first favors the current question. At short windows, the cost remains high even when allocation is improved.

Important limitation: both history policies only carry the previous chunk(s) of the same assistant answer. They do not yet replay earlier user/assistant turns from the broader conversation. They are audit estimators, not training dataset implementations. These metrics do not establish a loss or dialogue-quality gain.

## Multi-turn history audit — first-pass findings

Exact-HEAD run `52729655628` completed successfully at HEAD `8276814d68842feec4c6784c30428c2e2c6a04bb`. Artifact `18231697396`, SHA-256 `817a8038c93cfbd395a81771a85fe23aec325903be83f2fb0f8fb12fc4e8d406`. Compilation, unit tests, four context-length audits, and exact train/validation split fingerprint checks passed.

This first-pass estimator extended each answer chunk with:
1. the current user question (priority);
2. a suffix of all preceding dialogue tokens in the same conversation tree;
3. up to 32 tokens of the already-seen prefix of the current assistant answer.

All answer-body targets were counted once. The previous dialogue suffix was treated as context-only; this was a token-geometry estimate, not yet a validated serialized training example.

| max_seq_len | Prior-history cap | Question retention | Mean prior-history tokens/chunk | Mean same-answer history/chunk | Input tokens / supervised target |
|---:|---:|---:|---:|---:|---:|
| 128 | 32 | 96.05% | 11.70 | 10.58 | 34.62 |
| 128 | 64 | 96.05% | 34.98 | 11.01 | 55.10 |
| 128 | 128 | 96.05% | 56.71 | 2.54 | 70.68 |
| 128 | 256 | 96.05% | 56.71 | 2.54 | 70.68 |
| 256 | 32 | 98.53% | 5.14 | 6.70 | 13.19 |
| 256 | 64 | 98.53% | 11.56 | 6.35 | 13.98 |
| 256 | 128 | 98.53% | 60.78 | 10.22 | 23.64 |
| 256 | 256 | 98.53% | 178.17 | 1.23 | 98.61 |
| 512 | 32 | 99.43% | 4.62 | 3.04 | 9.67 |
| 512 | 64 | 99.43% | 8.83 | 2.71 | 9.86 |
| 512 | 128 | 99.43% | 21.45 | 2.94 | 10.71 |
| 512 | 256 | 99.43% | 69.88 | 4.56 | 13.37 |
| 1024 | 32 | 99.85% | 4.62 | 4.53 | 7.58 |
| 1024 | 64 | 99.85% | 9.11 | 4.56 | 7.62 |
| 1024 | 128 | 99.85% | 17.63 | 4.64 | 7.70 |
| 1024 | 256 | 99.85% | 33.32 | 4.87 | 7.86 |

### Important defect found in the estimator

The first-pass allocator reserved only one answer target per chunk. When a large prior-history cap consumed nearly all remaining context, it could emit one-target chunks. This caused pathological chunk counts and inflated costs (e.g. 70.68 input positions per target at 128 tokens, and 98.61 at 256 tokens with cap 256). This is not evidence that the model itself needs this much compute; it is a poor window-allocation policy.

I corrected the next audit to reserve at least 16 new answer targets in every non-final chunk before allocating prior-dialogue and same-answer history. This is an explicit estimator guardrail, not a proven optimal training hyperparameter. The follow-up cloud run is testing it against the same corpus split.

## Decision gate

Do not change the production training pipeline or start formal training based on these estimates alone. First:
- verify the exact-HEAD history audit and all unit tests;
- compare question retention, same-answer history retention, and input-token cost;
- inspect multi-turn history loss separately;
- implement a dataset-level prototype with explicit masked labels and exact target accounting;
- run regression tests for no target loss/duplication, no cross-document leakage, deterministic splits, and checkpoint-resume consistency.

Corpus legal eligibility and independent dialogue evaluation remain separate gates.
