# CrossWOZ Chinese holdout evaluation — 2026-12-30

## Result status

**Sample-count gate: READY_FOR_HUMAN_REVIEW. Human readability gate: NOT YET SCORED.**

The existing 12-layer, randomly initialized ADGI pilot checkpoint was evaluated on a new, independent Chinese task-oriented holdout from the official CrossWOZ test split. No training, fine-tuning, tokenizer fitting, checkpoint mutation, or weight update occurred in this evaluation.

## Reproducible source and cloud run

- Repository: `hkm665/ADGI-1.0`
- Pull request: #358 (Draft/Open/Unmerged)
- GitHub Actions PR run: `52718640654`
- Dedicated job: `native-bootstrap-hardening-contracts`, ID `163158682564` — success
- CrossWOZ repository: https://github.com/thu-coai/CrossWOZ
- Pinned source revision: `df82c9fdff91b9b130f2d6b89110d3870ba6260e`
- Official archive: `data/crosswoz/test.json.zip`
- Git blob SHA-1: `5408e20adcc61347533b5ab1fa9ca4e65f269743`
- Downloaded archive SHA-256: `e57703894995211bba8638f130dc7df81e8992b71f3c05c10022ad23d6ca5310`
- Declared repository/data license: Apache-2.0
- Split: official test only; evaluation-only, never training data.

The first real archive inspection exposed that the official source stores `messages` as a list of message objects, whereas a published dataset-card example uses parallel `content`/`role` arrays. The extractor now supports both formats and has regression tests for both. It extracts only user/system message content; goal, dialogue-act, database-state and annotation fields are not included in model prompts.

## Holdout construction

| Measure | Count |
|---|---:|
| Official test dialogue sessions | 500 |
| Distinct sessions remaining after contact/URL pattern filtering | 494 |
| Extracted user-to-next-system turn records | 3,089 |
| Turn records excluded by phone/email/URL pattern filter | 1,149 |
| Sessions with at least one reference meeting the 16-token rule | 490 |
| Eligible turn records after the 16-token reference rule | 2,510 |
| Short reference turns excluded by the tokenizer gate | 579 |
| Selected review samples | 50 |
| Distinct selected dialogue sessions | 50 |

The extractor compared normalized, role-label-stripped prompt/reference sequences against the full pilot corpus; no exact contiguous overlap was reported. Near-duplicate review and manual privacy review remain required before distributing the blind file to reviewers.

Each selected dialogue contributes at most one sample. The evaluator chooses one eligible turn per session, uses the checkpoint's existing tokenizer, keeps the latest prompt context within 128 tokens, and requires at least 16 reference-content tokens after tokenization. It does not refit or alter the tokenizer.

### Single-turn stopping contract

The OASST1 preparation code serializes a complete root-to-leaf conversation path as alternating `User:` / `Assistant:` messages and places EOS at the document boundary. It does not insert an EOS token after every assistant turn. Therefore a chat-style evaluation prompt ending in `Assistant:\n` must not wait only for document EOS.

The dialogue evaluator now truncates the visible assistant continuation at the first subsequent role marker:
- `User:\n`: normal end of the current assistant turn.
- `Assistant:\n`: unexpected duplicate assistant-role marker; stop and flag it rather than treating the marker and following text as part of the reply.

Internal diagnostics preserve the raw generated-token count, visible continuation-token count, whether EOS was reached, and the stop reason. Blind reviewers see only the truncated single-turn continuation. This aligns the evaluation unit with one assistant reply rather than the remainder of a whole dialogue tree.

## Model and generation evidence

- Checkpoint SHA-256: `802f16c4bc7a5e388913e1a7f6c2d5fe7bf5195075ef7a928ed42885eb755fbd`
- Training-corpus manifest fingerprint: `2c0b71cfd16eba29e46738880ae0b07ccae563a33f78ad9ca88e11018365a5da`
- Evaluation-records SHA-256: `2cc6971db7d4df94bd2a076779606a33a6136ac1f80ff8c0f87b5d8d948d40a7`
- Tokenizer metadata SHA-256: `6f7e94bea485662a70a024f1ec8a1e7b436c8707806c6f8e555faca89d2c07f1`
- Prompt limit: 128 tokens
- Minimum reference content: 16 tokens
- Maximum generation: 80 tokens
- Sampling: temperature 0.8, top-k 50, top-p 0.95
- Seed: 1729

The report records `READY_FOR_HUMAN_REVIEW` because 50 independent eligible Chinese sessions were generated. It explicitly leaves human readability review as required and not automatically passed.

## Artifact separation and integrity

The first successful generation run produced a combined artifact:

- Artifact ID: `18226858478`
- Name: `adgi-native-crosswoz-blind-review-11f62fae85c7beb7d615939eeb36b426068a2807`
- Size: 1,687,640 bytes
- Artifact ZIP SHA-256: `ac5245872b6f00257dcc5b942974aacff0f9721168eb0969f5604ca982a5c992`

**Do not distribute this combined artifact to reviewers.** The repository is public, and this archive contains the blind file together with sealed references and internal evidence. The two initial combined artifacts (`18226858478` from run `52718640654` and `18227023145` from run `52719260783`) were successfully deleted by the one-time cleanup step in run `52719656266`. A subsequent artifact listing confirmed that neither remains.

The workflow now has least-privilege read-only Actions permission and uploads only `internal-evidence.jsonl.blind.jsonl` as the reviewer artifact. Sealed references, internal records and the extracted source corpus are not uploaded. They remain reproducible from the pinned source revision, checkpoint digest and fixed generation seed after initial reviewer scoring is locked.

The corrected reviewer-only artifact is:

- Run: `52721018696`
- Artifact ID: `18227693192`
- Name: `adgi-crosswoz-reviewer-blind-36cfcc3e42b65314a19d5a4b483c9d7c54a4d9d4`
- Size: 9,198 bytes
- ZIP SHA-256: `44f584d252c1ddb404fb8fbdc2e75602515d0d7313a354014a7ed25f5e8f3ff6`
- Link: https://github.com/hkm665/ADGI-1.0/actions/runs/52721018696/artifacts/18227693192

It is a single JSONL file with 50 rows and exactly these fields: `sample_id`, `language_bucket`, `prompt`, `continuation`. The blind file contains no reference answers or dialogue IDs. Reviewer-only artifact `18228420373` was generated before the single-turn stop-policy correction and is superseded; do not use it. The two earlier combined artifacts containing sealed references were deleted.

The blind file schema is exactly `sample_id`, `language_bucket`, `prompt`, `continuation`. It contains no reference answers, document/dialogue IDs, checkpoint identity, tokenizer identity or generation configuration. The sealed reference schema is exactly `sample_id`, `reference_continuation`; the 50 IDs match one-to-one in the internal run output.

## Preliminary output inspection — not a formal human score

The final, turn-bounded blind file contains 50 single-turn continuations:

- 1/50 continuations is empty.
- 11/50 contain Unicode replacement character U+FFFD, indicating malformed UTF-8 bytes in the generated stream.
- 0/50 contain a visible `User:` or `Assistant:` role marker; the evaluator now truncates at the first role boundary.
- 48/50 contain at least one CJK character, but CJK character presence is not evidence of intelligible Chinese.
- Mean continuation length is 45.76 characters; median is 49.5 characters.

A manual inspection of all 50 visible continuations finds the dominant defect is still incoherent word/character sequences and semantic drift. The role-boundary correction removes subsequent dialogue turns from the scored response, but it does not repair the language itself. The checkpoint is therefore not demonstrated to be a usable Chinese dialogue model.

For context, the pre-boundary raw diagnostic output had role markers in 13/50 sampled and 8/50 greedy continuations. Those counts are not measurements of the corrected blind file and must not be used as reviewer scores. The raw generation often continued into later turns because the training corpus uses document-level EOS; the corrected evaluator now stops at the next role marker.

This inspection is diagnostic only. It is not a substitute for the two-reviewer blinded rubric. The formal human readability gate remains unscored and has not passed.

## Next actions

1. Have two fluent Chinese reviewers score only the blind JSONL under `docs/experiments/native-generation-human-review-rubric-v1.md`; keep the sealed references closed until initial scoring is locked.
2. Record per-dimension scores, severe-defect flags, reviewer agreement and adjudications. Do not lower the 50-session or 16-token gates.
3. Treat this checkpoint as not ready for use. Root-cause work should now focus on the basic language-learning pipeline (data volume/quality, tokenizer coverage, training-token budget and model capacity), changing one factor at a time. Do not divert to causal/LCSI/advanced ADGI mechanisms before the base model can produce readable language.

No merge, release or deployment was performed.
