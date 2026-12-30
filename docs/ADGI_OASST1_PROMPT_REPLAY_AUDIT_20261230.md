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
- masks prior answer history conceptually as context-only in its cost accounting;
- allocates the finite window between question tail and prior answer history;
- measures the question-retention / history-retention / compute trade-off.

Important limitation: this first history prototype only carries the previous chunk(s) of the same assistant answer. It does not yet replay earlier user/assistant turns from the broader conversation. It is still an audit estimator, not a training dataset implementation.

Latest source changes after the completed baseline run are being validated in cloud Actions. The final history-cost results must be read from the successful exact-HEAD artifact before making a design decision.

## Decision gate

Do not change the production training pipeline or start formal training based on these estimates alone. First:
- verify the exact-HEAD history audit and all unit tests;
- compare question retention, same-answer history retention, and input-token cost;
- inspect multi-turn history loss separately;
- implement a dataset-level prototype with explicit masked labels and exact target accounting;
- run regression tests for no target loss/duplication, no cross-document leakage, deterministic splits, and checkpoint-resume consistency.

Corpus legal eligibility and independent dialogue evaluation remain separate gates.
