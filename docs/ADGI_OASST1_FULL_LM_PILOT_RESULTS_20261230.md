# OASST1 Full-LM From-Scratch Pilot Results (2026-12-30)

## Result

Workflow run `52713877231` completed the 9-epoch training phase and produced a checkpoint, but the workflow failed its held-out generation hard gate. This is a trained research artifact, not a usable or released dialogue model.

- Workflow: ADGI OASST1 dialogue-turn EOS pretraining
- Source run: `52713877231`
- Commit: `7a0e6a45642c6915d26155710a8b31768156d7b3`
- Artifact: `18228132398`
- Artifact SHA-256: `cafc9f8a982a694427cefbcbd702d01a9f1fdc8ed5a5cbdcb7832815dd433529`
- Best checkpoint SHA-256: `93f5a57b0e7ee9ec625f7273825d561ed8ab80598cf6a94417a75bcc0d830c46`
- Training report SHA-256: `5fa821b91afe1c98c9f310ecba0024dc2a1c5594584a040bf489a5d0edd19df0`
- Generation report SHA-256: `1bf364c1b1ad9f68ca9c0d329eaf477097cfb75998a19be4a8d85332ddce0338`

## Actual training configuration

The checkpoint's own training report is authoritative. This run used:
- Random initialization; no third-party pretrained weights.
- 12 Transformer layers, `d_model=128`, 4 attention heads, 2 KV heads, `d_ff=352`.
- 2,346,880 parameters.
- Byte-BPE vocabulary size 1,024.
- Maximum sequence length **128** (not 512).
- Batch size 2, 9 epochs, learning rate `3e-4`, seed 17, CPU.
- 2,239,866 train target tokens per epoch and 245,529 validation target tokens.
- 2,700 training documents and 300 validation documents, split by whole conversation tree.
- Training corpus fingerprint: `518b2ad306681889ed4df830bc77998f699920fc14af554a5be01300b2100fe5`.

The source corpus manifest still marks this data `INTERNAL_RESEARCH_PILOT_ONLY`; production training eligibility remains `NOT_APPROVED`.

## Training metrics

| Epoch | Train loss | Validation loss |
|---:|---:|---:|
| 1 | 4.5064 | 3.4326 |
| 2 | 3.1483 | 3.0370 |
| 3 | 2.8517 | 2.8941 |
| 4 | 2.6877 | 2.8367 |
| 5 | 2.5708 | 2.7826 |
| 6 | 2.4785 | 2.7719 |
| 7 | 2.4006 | 2.7566 |
| 8 | 2.3339 | **2.7537** |
| 9 | 2.2747 | 2.7541 |

Training completed 21,384 optimizer updates. Validation loss improved through epoch 8 and rose slightly at epoch 9. This is evidence of optimization progress, not evidence of conversational competence.

## Held-out generation

- 100 held-out user-to-assistant samples: 31 Chinese, 69 English.
- Human readability status: `REQUIRED_NOT_AUTOMATICALLY_PASSED`.
- Greedy UTF-8-valid sample fraction: 96%; sampled fraction: 95%.
- Greedy invalid UTF-8 samples: 4, all terminal incomplete codepoints; sampled invalid UTF-8 samples: 5, comprising 4 terminal incomplete codepoints and 1 malformed interior sequence.
- No invalid special-token IDs and no empty outputs.
- Mean repeated n-gram ratio: greedy 19.30%; sampling 1.74%.
- EOS termination rate: greedy 14%; sampling 18%.
- Maximum-length truncation rate: greedy 86%; sampling 82%.

The generation step failed with:
`generation output hard gate failed; sampled outputs contain malformed interior UTF-8 (1 samples)`.

A qualitative example:
- Prompt: `请简单叙述C++中if函数的用法`
- Greedy output begins: `我是一个 Open Assistant 的 Open Assistant is a communication for AI model...`
- Sampled output begins: `最后，通过在一种开源数学问题，将开始，因此是什么...`

Sampling substantially reduces the mechanical repetition metric but does not make the answer semantically coherent. It must not be counted as a quality pass.

## Same-configuration follow-up run

A second run, `52713857305` (commit `6fce22626b3f296b47455b5407bf3d202178889d`, artifact `18229827205`), completed the same 9-epoch, 21,384-update, 12-layer / 128-width / 1,024-vocabulary / 128-token-window configuration with the same seed and split, and also failed held-out generation.

| Metric | Run 52713857305 | Run 52713877231 |
|---|---:|---:|
| Best validation loss | 2.7574 | 2.7537 |
| Greedy repeated n-gram ratio | 21.48% | 19.30% |
| Sampled repeated n-gram ratio | 0.81% | 1.74% |
| Greedy UTF-8-valid samples | 96% | 96% |
| Sampled UTF-8-valid samples | 92% | 95% |
| Sampled malformed interior UTF-8 samples | 2 | 1 |
| Greedy EOS termination | 19% | 14% |
| Sampled EOS termination | 16% | 18% |

These are not independent-seed replications: both use seed 17 and the same data split. They are repeated executions of the same small configuration. Both show that optimization loss can improve while generated dialogue remains unusable, and both expose malformed interior UTF-8 in sampled output. This makes the failure reproducible at the configuration level, but does not isolate its cause.

## Interpretation

1. The model did train from random initialization and reached a validation loss around 2.75, but the 100-sample held-out dialogue evaluation failed.
2. This run was only 2.35M parameters, vocabulary 1,024, sequence length 128, and about 2.24M training target tokens per epoch. It is a small pipeline pilot, not the intended 12–16-layer natural-language baseline at adequate width and corpus scale.
3. The actual sequence length was 128. Do not cite this run as evidence that a 512-token or 1024-token training configuration has been validated.
4. The poor termination rates and UTF-8 defects are distinct from semantic incoherence. Fixing byte validity alone will not make the model useful.
5. The lower sampled repetition ratio is a decoding observation, not evidence that sampling solved the repetition root cause.
6. No causal attribution to FP32, attention design, or EOS weighting is established by this single run.

## Required next work

- Trace the malformed interior UTF-8 sample from generated token IDs through decoding and output validation. Keep terminal truncation and interior corruption as separate categories.
- Add a deterministic regression fixture for the exact malformed byte sequence and verify both greedy and sampled generation paths.
- Preserve the human-readability gate as mandatory; do not weaken it to make the workflow green.
- Separately address the scale and data limitations before treating another random-init run as the natural-language baseline.
- Run a controlled EOS-loss-weight comparison only after the baseline and generation path are stable; this run alone does not establish that EOS weight is the root cause.

## Status

Training phase: completed.
Held-out generation hard gate: failed.
Human readability: not passed.
Model release: not approved.
