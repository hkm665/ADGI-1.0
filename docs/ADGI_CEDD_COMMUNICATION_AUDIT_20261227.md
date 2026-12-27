# CEDD English dialogue corpus audit — 2026-12-27

## Execution evidence

- Repository: `hkm665/ADGI-1.0`
- Branch: `adgi/12-layer-attention-diagnostics-20261226`
- Successful audit run: `52097851041`
- Audited commit: `4b975efb16bbbef3940f05927f9332319362b1b6`
- Artifact: `17971108427` (`adgi-cedd-communication-audit`)
- Dataset: `OpenLLM-France/Claire-Dialogue-English-CC-BY-SA`
- Pinned revision: `3704bf27bb314a8f89f3c476246f0bc8a0e79922`
- Dataset card declaration: CC BY-SA 4.0
- Source README SHA-256: `d3e8e2e3cacbb80f1c42797bfde68c10aedf98d7ff322a6d8bf47533c47a7773`
- Metadata SHA-256: `ce9c400f069c988378ca9a0b99d0a47d4395f4b50a1ca7cea7458aa72f91c52b`

The workflow downloaded the pinned source files and completed a metadata-only audit. No conversation text or speaker names were exported.

## Corrected cloud rerun (2026-12-27)

- Corrected workflow run: `52098365677` — completed successfully.
- Audited commit: `2ff2c36ea9dc188b91da183c81f5f04cc22ca234`.
- Artifact: `17972076647` (`adgi-cedd-communication-audit`).
- Unit tests passed before downloading/scanning the pinned files.
- `all_file_structure_counts_match_published_metadata: true`: all 12 files' conversation and turn counts match `EN/metadata.csv`.
- Aggregate totals remain 466,391 conversations, 6,399,027 turns and 110,983,279 whitespace-separated words. Metadata declares 111,471,508 words; delta is -488,229.
- The report now distinguishes structural agreement from the word-count methodology delta. Speaker labels are summarized only as counts; the audit exports no raw speaker labels or conversation text.
- For the Chit-Chat subset, pinned file and metadata both report 4,018 conversations and 133,688 turns; the unresolved difference is against the upstream BYU original and CEDD source-table documentation, not between the pinned file and its metadata.

## Corpus structure

| Metric | Observed |
|---|---:|
| Conversations | 466,391 |
| Speech turns | 6,399,027 |
| Whitespace-separated words (recounted) | 110,983,279 |
| Dataset metadata word count | 111,471,508 |
| Recount minus metadata | -488,229 (-0.44%) |
| Character count | 622,929,826 |

All 12 source files' conversation counts and turn counts match the published metadata exactly. The whitespace-word recount differs by about 0.44%; the audit uses Python whitespace splitting, while the publisher's word-count convention is not documented in enough detail to assume equivalence. Treat 110.98M as an independently recounted whitespace estimate, not a corrected official token count.

## Source mix: important imbalance

| Source | Conversations | Turns | Whitespace-word estimate | Privacy pattern matches (email / phone / SSN) |
|---|---:|---:|---:|---:|
| Europarl | 5,102 | 214,337 | 55,506,437 | 2 / 1 / 0 |
| AirDialogue (train + test) | 361,822 | 4,598,842 | 36,886,579 | 1 / 1 / 0 |
| MulDoGO | 63,408 | 892,388 | 9,874,274 | 7,752 / 3,154 / 93 |
| Chit-Chat (open-domain) | 4,018 | 133,688 | 2,316,203 | 2 / 0 / 0 |
| MultiWOZ 2.2 | 10,437 | 143,044 | 1,881,355 | 0 / 11 / 0 |
| ReDial | 11,348 | 139,554 | 1,471,836 | 0 / 0 / 0 |
| ABCD | 10,042 | 137,713 | 1,499,597 | 2,798 / 198 / 0 |
| AMI + ICSI meetings | 214 | 133,461 | 1,546,998 | 0 / 0 / 0 |

Europarl and AirDialogue alone account for about 83.25% of the corpus's whitespace-word volume. MulDoGO adds another 8.9%. The open-domain Chit-Chat source contributes only about 2.1% of the words. Therefore, the headline 111M words must not be described as 111M words of everyday open-domain conversation.

Conversation lengths differ substantially by source:
- Chit-Chat: median 16 turns, 90th percentile 78 turns.
- ReDial: median 12 turns, 90th percentile 17 turns.
- AirDialogue: median 12 turns, 90th percentile 16 turns.
- MulDoGO: median 14 turns, 90th percentile 19 turns.
- AMI/ICSI meetings: hundreds of turns per meeting; these are long meeting transcripts, not ordinary chat sessions.
- Europarl: formal parliamentary proceedings, not casual dialogue.

## Source documentation reconciliation

The pinned corpus text and `EN/metadata.csv` agree on the Chit-Chat file's structural counts: 4,018 conversations and 133,688 turns. The dataset-card source table currently displays Chit-Chat as approximately 2.3M words, 7.1K turns and 258K conversations. Those turn/conversation figures do not agree with the pinned file and metadata. The 2.3M-word scale is broadly consistent, but the structural figures require clarification from the dataset maintainer; do not use the card's Chit-Chat turn/conversation figures for mixture planning.

This is a source-documentation inconsistency, not evidence that the pinned file is malformed. The corpus-wide audit should therefore distinguish (a) file-to-metadata structural agreement, which passes, from (b) metadata-to-dataset-card source-table agreement, which has at least this unresolved discrepancy. The dataset card's overall corpus totals are also not a substitute for per-source reconciliation.

## Chit-Chat upstream lineage check

The BYU-PCCL upstream Chit-Chat repository reports 7,168 conversations and 258,145 utterances. The CEDD pinned `DialogStudio_ODD_chitchat-dataset/train.txt` contains 4,018 conversations and 133,688 turns, as confirmed by both the file scan and `EN/metadata.csv`. Thus the packaged CEDD source contains only about 56% of the upstream conversation count and 52% of the upstream utterance count. The CEDD card's Chit-Chat row appears to place the 7.1K and 258K values under the opposite structural columns from the upstream repository's own definitions. The 2.3M-word scale is broadly consistent with the CEDD file's 2.316M whitespace words, but the reason for the reduced conversation/utterance coverage is not documented in the audit evidence.

**Action:** ask the CEDD/DialogStudio maintainers to clarify the extraction/filtering lineage and correct the Chit-Chat table columns. Until clarified, treat the 4,018/133,688 counts as the actual pinned CEDD subset, not as the full original Chit-Chat corpus. Do not silently replace the CEDD file with the upstream original; that would create a new source revision and require a separate rights, privacy, duplicate and split audit.

## Quality and privacy signals

Across all source files:
- 0 malformed turn lines.
- 0 replacement characters.
- 0 disallowed control characters.
- 10,555 email-shaped matches.
- 3,365 US-phone-shaped matches.
- 93 US-SSN-shaped matches.
- 86,217 special annotation tags such as noise, laughter, disfluency and gap markers.
- 0 explicit `[PII]` tags observed in the downloaded files.

Most direct-identifier pattern matches are concentrated in two sources:
- ABCD: 2,798 email-shaped and 198 phone-shaped matches.
- MulDoGO: 7,752 email-shaped, 3,154 phone-shaped and 93 SSN-shaped matches.

These are regex counts, not confirmed personal information; false positives are possible. Nevertheless, the concentration is strong enough to require source-specific review and filtering. No raw matched text or named speaker labels were included in the report. Names, addresses, contextual identifiers and speaker identity disclosures are not comprehensively detected. The absence of `[PII]` tags is not evidence that records are free of personal information.

## Source-level license declarations (dataset-card inventory)

The pinned CEDD dataset card lists the following source-level declarations and conditions. This is an inventory of what the CEDD publisher reports, not independent verification of each upstream license file.

| Source family | License / condition reported by CEDD | ADGI review status |
|---|---|---|
| Europarl | No copyright restrictions stated; contact `phi@jhu.edu` if using in research | Contact condition must be checked and recorded |
| AMI | CC BY 4.0 | Verify upstream attribution requirements and source version |
| ICSI | CC BY 4.0 | Verify upstream attribution requirements and source version |
| ReDial | CC BY 4.0 | Verify upstream attribution requirements and source version |
| ABCD | MIT | Verify upstream license file and privacy flags before inclusion |
| AirDialogue | Apache License 2.0 | Verify upstream license and notices |
| MultiWOZ 2.2 | Apache License 2.0 | Verify exact upstream release and notices |
| MulDoGO2 | CDLA Permissive License | Verify exact CDLA text, source release and privacy flags |
| Chit-Chat | MIT | Verify upstream license and resolve the source-count discrepancy above |

The aggregate CEDD subset is published as CC BY-SA 4.0, and its card says original source conditions (including citations and contact-before-use conditions) remain applicable. Do not assume that the aggregate badge erases those source-level obligations or that all licenses are automatically compatible for ADGI's intended use. Record the exact upstream license texts, attribution notices, source revisions and any required contact/permission evidence before a source is approved.

## Suitability decision

**CEDD is a high-value dialogue-text candidate, but the complete aggregate should not be used as one unweighted training pool.**

It provides 6.4M speech turns and roughly 111M whitespace-word volume, but most words come from parliamentary and task-oriented dialogue, not open-domain daily conversation. The open-domain Chit-Chat component is only about 2.32M words. OASST1 contributes a separate 3.15M eligible English assistant-target whitespace words across 3,660 trees.

Recommended use, subject to rights and privacy gates:
1. Treat OASST1 as the leading human-authored assistant-response SFT candidate.
2. Treat CEDD source families as separate strata, not one undifferentiated corpus.
3. Prioritize open-domain Chit-Chat, ReDial, and selected meeting/assistance dialogue for conversational behavior; use AirDialogue, MultiWOZ, ABCD and MulDoGO as task-oriented supplementary data after source-specific privacy review.
4. Keep Europarl as a formal-speech/language supplement, not the dominant dialogue style.
5. Exclude or quarantine records flagged by email/phone/SSN pattern scans until reviewed. Do not automatically discard entire source families based only on regex counts.
6. Preserve source attribution, source-level license conditions and conversation boundaries.

The aggregate dataset is declared CC BY-SA 4.0, but its README says every source retains its original license and conditions, including attribution/contact requirements. This requires legal review of share-alike implications and model-training use. A dataset-card declaration is not legal approval.

## Remaining blockers

1. Complete the corrected rerun that separately checks conversation/turn counts and word-count methodology and verifies the anonymized speaker-label summary.
2. Manually review a bounded, redacted sample of flagged ABCD and MulDoGO records.
3. Verify per-source license terms, required citations/contact steps, and CC BY-SA obligations.
4. Create deterministic conversation-level train/validation/test splits, preserving provided source tests and preventing conversation leakage.
5. Run exact duplicate/near-duplicate checks across source families.
6. Measure exact ADGI tokenizer token counts on training-only content.
7. Decide a source-balanced mixture; do not allow Europarl/AirDialogue volume to dominate merely because they are large.

## Gate status

- `training_eligibility: NOT_APPROVED`
- `training_status: NOT_TRAINED`
- No formal pretraining or dialogue SFT was launched.
