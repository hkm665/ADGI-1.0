# Amazon Alexa Topical-Chat communication corpus audit — 2026-12-27

## Execution evidence

- Repository: `hkm665/ADGI-1.0`
- Branch: `adgi/12-layer-attention-diagnostics-20261226`
- Workflow run: `52098654821` — completed successfully
- Audited ADGI commit: `ddbde53d431d286bde807087f8a95aac5f07d8be`
- Artifact: `17972355246` (`adgi-topical-chat-communication-audit`)
- Upstream repository: `alexa/Topical-Chat`
- Pinned upstream revision: `7c939229cbcf6f55f6977b341a5a2f2fe982d53f`
- README SHA-256: `cd760dd69fbd8185ec4c7a2edc0fb90a10e315cf3cdbf27ee6bce4a6c5e17487`
- DATALICENSE SHA-256: `a08ff57744857367fb51f27a06c9877818a102692db72fbe06aaadec4d76e5f3`
- Audit script tests passed before download and scan.

The workflow downloaded only `README.md`, `DATALICENSE`, and the five files under `conversations/`. It intentionally did not download or process `reading_sets/`, Washington Post article text, Wikipedia extracts, or Reddit-derived reading material. No conversation text, participant IDs, or matched PII strings were exported.

## Corpus structure

| Split | Conversations | Utterances | Whitespace words |
|---|---:|---:|---:|
| Train | 8,628 | 188,378 | 3,687,360 |
| Validation frequent | 539 | 11,681 | 231,502 |
| Validation rare | 539 | 11,692 | 229,224 |
| Test frequent | 539 | 11,760 | 230,067 |
| Test rare | 539 | 11,770 | 229,647 |
| **Total** | **10,784** | **235,281** | **4,607,800** |

All five split conversation and utterance counts match the published README exactly. The corpus has 24,278,686 message characters. Median conversation length is 21 turns; p90 is 23 turns. Maximum conversation length is 53 turns in train and 51 in test_rare.

The two speaker roles are reasonably balanced:
- `agent_1`: 121,429 utterances
- `agent_2`: 113,852 utterances

The dataset is human-human dialogue between paired crowd workers, with no fixed assistant/user role. It is knowledge-grounded across eight broad topics, so it is useful for turn-taking and topic transitions but is not identical to unconstrained daily chat.

## Quality, split and privacy checks

- Malformed conversations: 0
- Malformed turns: 0
- Non-text messages: 0
- Conversation IDs repeated across splits: 0
- Exact duplicate conversation-content hashes across all splits: 0
- Email-shaped matches: 0
- US-SSN-shaped matches: 0
- US-phone-shaped matches: 1

The duplicate check hashes ordered agent/message content and does not export source IDs or raw text. It is exact-duplicate detection only; it does not detect paraphrase or near-duplicate content.

The one phone-shaped regex match is not confirmed personal information and may be a false positive. Regex scans do not comprehensively detect names, addresses, contextual identifiers or indirect identification. A bounded human review of the flagged record is still required before training eligibility can be considered.

## License and attribution review

The pinned repository contains `DATALICENSE`, which identifies the Community Data License Agreement — Sharing 1.0 (CDLA Sharing 1.0). The agreement grants rights to use data computationally and publish data subject to conditions. If received data or Enhanced Data are published, the agreement requires preserving provider attribution and publishing under the unmodified agreement; it also states that the agreement imposes no obligations or restrictions on publication of Results. These clauses are recorded for legal review, not interpreted here as a definitive determination about ADGI model weights, derivative data, or model distribution.

The README says conversations are between paired Amazon Mechanical Turk workers and distinguishes conversation files from knowledge reading sets. The audit's narrow inclusion of conversation message text avoids ingesting separate reading-set material. Nevertheless, participant privacy, upstream data-provider authority, CDLA conditions, and the legal treatment of model weights must be reviewed before use.

## Suitability decision

**Topical-Chat is a strong communication-focused candidate for dialogue SFT and supplementary dialogue-text training. It is not, by itself, enough evidence of sufficient data for 12-layer from-scratch pretraining.**

Strengths:
1. Human-human open-domain conversation rather than synthetic or model-generated dialogue.
2. No fixed speaker roles, supporting natural turn-taking.
3. 235K utterances and 4.61M whitespace words across 10.8K conversations.
4. Existing train/validation/test partitions with zero conversation-ID overlap.
5. Exact duplicate check found zero duplicate conversation contents.
6. No email- or SSN-shaped matches and only one phone-shaped match in the bounded scan.

Limitations:
1. Conversations are knowledge-grounded and were collected from crowd workers; they do not represent the full distribution of everyday human conversation.
2. At 4.61M words, the corpus is a useful dialogue source but modest in scale.
3. The speakers are anonymous agent labels; the audit does not independently establish participant consent scope beyond the repository's data release terms.
4. CDLA Sharing 1.0 and trained-model distribution implications need legal review.

Recommended handling:
- Use only `conversations/train.json` for training if approved.
- Keep both validation partitions and both test partitions frozen and excluded from training and tokenizer fitting.
- Preserve conversation boundaries and the original order of turns.
- Retain sentiment and quality ratings as metadata for analysis; do not automatically expose them as model input.
- Do not include `reading_sets/` or the external article/Wikipedia/Reddit source text in this corpus path.
- Complete manual review of the single phone-pattern match and rights review before approval.

## Gate status

- `training_eligibility: NOT_APPROVED`
- `training_status: NOT_TRAINED`
- No pretraining or dialogue SFT was launched.
