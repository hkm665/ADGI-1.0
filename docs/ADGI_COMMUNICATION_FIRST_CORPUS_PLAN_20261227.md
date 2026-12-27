# ADGI communication-first corpus plan — 2026-12-27

## Decision and scope

The first model milestone is **usable natural-language communication**, not broad encyclopedic coverage or specialist knowledge. The corpus plan therefore prioritizes dialogue behavior and conversational continuity. It does not require a large general-knowledge collection as a first-stage objective.

This is a change in corpus priority, not permission to ignore language foundations, privacy, provenance, or rights. A small dialogue-only dataset is not automatically sufficient to pretrain a 12-layer model from scratch. The acquisition and evaluation plan must distinguish:

1. **Language foundation**: enough clean, continuous English text for the model to learn ordinary vocabulary, syntax, and coherent text generation.
2. **Communication behavior**: human-authored dialogue teaching question understanding, relevant answers, multi-turn context, clarification, follow-up, explanation, refusal, and conversational turn-taking.
3. **Evaluation**: held-out conversations and independently authored prompts, never mixed into training.

The first milestone should be English-only, consistent with the current user-approved evaluation scope. Chinese and multilingual expansion are deferred.

## Corpus priorities

| Priority | Corpus / source | Intended use | Current disposition | Reason / restrictions |
|---|---|---|---|---|
| P1 | OpenAssistant OASST1 | Primary dialogue-structure and response-behavior candidate; preserve message-tree relationships and select English branches | **Audited candidate; not approved** | Dataset card declares Apache-2.0 and reports 84.4K train rows; it is a message-tree dataset with language and role metadata. Verify exact pinned revision, upstream contributor/license scope, English-only usable rows, deleted/spam flags, tree integrity, and personal-data exposure before acquisition. |
| P2 | Amazon Alexa Topical-Chat | Human-human open-domain, knowledge-grounded multi-turn conversation; useful for natural topic transitions and conversational turn-taking | **Candidate for bounded cloud audit; not approved** | 10,784 conversations and 235,281 utterances across train/validation/test. Conversation text is distinct from the accompanying reading sets; audit only `conversations/*.json`, not article/Wikipedia/Reddit reading-set material. Dataset uses CDLA Sharing 1.0; preserve provider attribution if republishing data/Enhanced Data. Training/weights interpretation requires legal review. |
| P3 | Claire English Dialogue Dataset (CEDD), CC-BY-SA subset | Large conversational-text candidate for dialogue-oriented language-model pretraining and supplementary dialogue SFT | **Audited candidate; source-level blockers remain** | 466,391 conversations, 6,399,027 turns and about 111M whitespace words. Strongly weighted toward Europarl and AirDialogue; only ~2.32M words in its Chit-Chat subset. The Chit-Chat source table has unresolved count/column discrepancies versus the pinned file and BYU upstream; the pinned CEDD subset itself has 4,018 conversations and 133,688 turns. Overall CC BY-SA 4.0; original source attribution/contact/license conditions remain applicable. |
| P4 | Databricks Dolly 15k | Supplementary instruction-response behavior only | **Candidate for bounded audit, not approved** | About 15K human-authored instruction/response examples; CC BY-SA 3.0. Useful for task-following variety, but mostly single-turn and not a substitute for natural multi-turn dialogue. Review attribution and share-alike obligations and source categories. |
| P5 | Existing ADGI/OASST pilot material | Pipeline and behavior smoke tests only | **Development-only** | Do not treat prior pilot rows as a production training corpus without renewed provenance, privacy, split, and quality review. |
| Hold | LMSYS Chatbot Arena Conversations (33K) | Possible evaluation/research reference; not default training source | **Hold from training** | User prompts are stated as CC-BY-4.0 but model outputs as CC-BY-NC-4.0. Contains model-generated responses, unsafe examples retained, and user-conversation data. Do not combine prompt/output records under one blanket license. |
| Hold | LMSYS-Chat-1M | Possible distribution research only | **Hold from training** | Real-world conversations collected from 210K unique IP addresses; require careful review of dataset license agreement, collection consent/terms, privacy and model-output rights. No assumption of training permission. |
| Deprioritized | PleIAs Common Corpus broad source mixture | Not a first-line communication dataset | **Do not expand this audit for the first milestone** | Its mixed source families (patents, legal, academic, news, books, web, etc.) create substantial source-rights, privacy and quality review burden, while not directly optimizing conversational behavior. Keep existing audit as a bounded reference; do not start training from it. |

## What “communication ability” means for ADGI

The first communication acceptance suite should measure observable behavior, not style imitation alone:

- Understand the user's actual question and answer the requested point.
- Stay on topic; avoid irrelevant digressions and fabricated details.
- Maintain entity, task, and constraint consistency across multiple turns.
- Correctly use prior turns instead of asking users to repeat known information.
- Ask a concise clarification when a necessary detail is missing.
- Produce complete, grammatical, readable English responses.
- Handle “I don't know” and uncertainty without inventing facts.
- Follow simple multi-step instructions and preserve requested output formats.
- Avoid repetitive loops, premature termination, and malformed turn endings.

A conversational tone is desirable, but tone scoring must not replace semantic relevance, factuality, context retention, or turn completion.

## Data preparation and split rules

For OASST1, preserve the original message IDs, parent IDs, message-tree IDs, role, language, review labels, deletion/spam indicators, and source revision. Reconstruct conversations by tree relationships rather than concatenating rows in dataset order.

For all candidate sources:

- Pin an immutable upstream revision and record the exact file hashes.
- Filter English by both metadata and text-level language checks; quarantine uncertain/mixed-language samples.
- Preserve complete conversational branches; do not create examples with missing user prompts or orphan assistant continuations.
- Remove or quarantine deleted, spam, malformed, and policy-inappropriate records according to documented rules.
- Run bounded PII detection and manual review. Preview redaction is not full-document clearance.
- Group by conversation/tree/source lineage before train/validation/test splitting. No branch, parent/child message, exact duplicate, or near-duplicate family may cross splits.
- Keep validation/test prompts and responses out of tokenizer fitting and training.
- Record all transformations and compute a frozen corpus fingerprint before any formal run.

## Training-stage separation

Do not conflate the two learning objectives:

- **From-scratch language-model pretraining** learns general English continuation from continuous text. Dialogue messages can contribute, but an 84K-row dialogue dataset alone is not evidence of adequate token volume or coverage for stable language modeling.
- **Dialogue supervised fine-tuning** teaches the model how to respond in conversation. It should use correctly reconstructed multi-turn examples and a separate held-out dialogue evaluation set.

The current 12-layer, 512-dimensional baseline remains the target architecture. No third-party pretrained weights are to be used. First establish the corpus token volume and quality, then determine whether the available from-scratch training budget is sufficient; do not hide a data shortfall by shrinking the model to the engineering smoke profile.

## Gate before any formal training

A candidate is eligible for the next acquisition/audit step only after:

1. Exact revision and license files are pinned and archived.
2. The upstream license scope and contributor/data-source terms are reviewed.
3. English row/message counts, conversation-tree counts, token counts, and length distributions are measured.
4. Deleted/spam/quality filtering is quantified.
5. PII and manual-review findings are documented.
6. Train/validation/test grouping and leakage checks pass.
7. A human reviewer explicitly approves model-training use for the exact frozen corpus fingerprint.

A dataset card's license badge is not itself legal approval. Until the above steps are complete, manifests must remain `training_eligibility: NOT_APPROVED` and `training_status: NOT_TRAINED`.

## Immediate next action

Do not start formal pretraining yet. The next work is to reconcile rights, privacy and data-volume evidence across the three audited candidates, then compute exact ADGI tokenizer tokens and freeze train/validation/test splits. Current dialogue candidates provide useful behavior data, but their word counts are not evidence that a 12-layer model has enough from-scratch language-modeling data.

1. Review the OASST1 111 email-shaped / 40 phone-shaped matches (English subset: 46 / 31) and the Topical-Chat single phone-shaped match; no raw strings are in reports.
2. Complete source-level rights review for OASST1 Apache-2.0, Topical-Chat CDLA Sharing 1.0, and each CEDD sub-source plus aggregate CC BY-SA 4.0.
3. Decide whether ADGI's intended distribution requires commercial-use-compatible data only; do not silently mix NC-restricted datasets.
4. Measure exact ADGI tokenizer tokens on training-only material, keeping held-out validation/test out of tokenizer fitting.
5. Establish a source-balanced training mix and conversation-level leakage checks, then obtain explicit corpus approval before any training.

## Implementation status in Get Hope

The communication-first strategy is recorded on branch `adgi/12-layer-attention-diagnostics-20261226`. The existing OASST1 preparation path was inspected before adding a separate audit, so the existing dialogue trainer was not duplicated or changed.

- `scripts/audit_oasst1_communication_corpus.py` performs a metadata-only scan of the pinned ready-tree archive. It reports message roles/languages, eligible assistant targets by language, tree counts, quality-flag counts, approximate text volume, and email/US-SSN/US-phone pattern counts. It never writes conversation text or matched PII strings to the report.
- `tests/test_oasst1_communication_corpus_audit.py` covers eligible-tree counting, PII count-only behavior, and exclusion of deleted responses.
- `.github/workflows/oasst1-communication-corpus-audit.yml` downloads the pinned archive, verifies its recorded SHA-256, runs the tests, and uploads only the metadata report.

Commits: plan `64c6a6820bbfbfc210e45a664ee7e2918cff1e22`; audit script `408247b6712be9915e4c61d3bc2ebe1e2d97d1b5`; tests `04d3bddd0f32d70053924e1d967d2a2efc2ab93b`; workflow `76e216852fcd64816f5d4b013c2a02031cad53fa`.

**Execution status:** successful cloud audit run `52097427987`, artifact `17971157254`, on pinned revision `a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb`. The scan covered 88,838 messages in 10,364 trees. It found 41,305 English messages, 24,076 eligible English assistant targets across 3,660 trees, and 3,147,972 whitespace-separated English assistant-target words. Across all languages it counted 111 email-shaped and 40 US-phone-shaped matches; the English subset had 46 and 31 respectively. These are pattern counts, not confirmed personal data. No raw matched text was exported. `training_eligibility` remains `NOT_APPROVED`; this is not full privacy clearance.

## Topical-Chat audit result (2026-12-27)

Cloud workflow run `52098654821` succeeded on pinned upstream commit `7c939229cbcf6f55f6977b341a5a2f2fe982d53f`; artifact `17972355246`. It scanned only the five `conversations/*.json` files plus README and DATALICENSE, not reading sets.

- 10,784 conversations, 235,281 utterances, 4,607,800 whitespace-separated words.
- All five split conversation/utterance counts match the README exactly.
- Train: 8,628 conversations / 188,378 utterances / 3,687,360 words.
- Validation: 1,078 conversations / 23,373 utterances / 460,726 words.
- Test: 1,078 conversations / 23,530 utterances / 459,714 words.
- Median 21 turns per conversation; p90 23.
- 0 malformed conversations/turns, 0 cross-split conversation-ID overlap, 0 exact duplicate conversation-content hashes.
- Privacy regex counts: 0 email, 0 US SSN, 1 US-phone-shaped match. This is not complete privacy clearance.
- License file: CDLA Sharing 1.0; attribution and redistribution obligations and the legal treatment of trained model weights still require review.

**Decision:** Topical-Chat is a strong candidate for communication-focused dialogue SFT and supplementary dialogue text. It is only 4.61M whitespace words and knowledge-grounded; it cannot be treated as sufficient from-scratch pretraining data. `training_eligibility` remains `NOT_APPROVED`. Full details: `docs/ADGI_TOPICAL_CHAT_COMMUNICATION_AUDIT_20261227.md`.

## CEDD candidate review (2026-12-27)

The pinned candidate is `OpenLLM-France/Claire-Dialogue-English-CC-BY-SA`, revision `3704bf27bb314a8f89f3c476246f0bc8a0e79922`. The dataset card reports 466,391 conversations, 6,399,027 speech turns and approximately 111M words. Its source mix is not evenly distributed: Europarl is about 56M words and AirDialogue about 37M; MulDoGO about 10M; Chit-Chat about 2.37M; AMI/ICSI meeting data about 1.52M combined; ReDial and ABCD about 1.5M each; MultiWOZ about 1.9M. The open-domain Chit-Chat component is only a small portion, while parliamentary and task-oriented dialogue dominate the volume.

The subset is declared CC BY-SA 4.0 and removes sources with NC restrictions, but the card explicitly preserves source-level attribution and other conditions. The source README must be pinned and hashed along with every text file. This does not constitute legal approval. See the dataset card and source breakdown at https://huggingface.co/datasets/OpenLLM-France/Claire-Dialogue-English-CC-BY-SA and its metadata at https://huggingface.co/datasets/OpenLLM-France/Claire-Dialogue-English-CC-BY-SA/blob/main/EN/metadata.csv.

## CEDD audit result (2026-12-27)

The corrected pinned CEDD source files completed a cloud audit on run `52098365677` (artifact `17972076647`). The audit covered all 12 text files at revision `3704bf27bb314a8f89f3c476246f0bc8a0e79922` and hashed the source README and metadata file.

- 466,391 conversations and 6,399,027 turns; every file's conversation and turn counts match the pinned metadata exactly; the corrected report explicitly separates these structural checks from word-count methodology.
- Independent whitespace recount: 110,983,279 words; dataset metadata reports 111,471,508. The 488,229-word difference (~0.44%) is treated as a word-count methodology difference, not a record-count mismatch.
- Source distribution is highly skewed: Europarl about 55.5M words; AirDialogue about 36.9M; MulDoGO about 9.87M. Those three account for about 92.1% of the corpus. Open-domain Chit-Chat contributes about 2.32M words (~2.1%).
- Count-only privacy scan found 10,555 email-shaped, 3,365 US-phone-shaped and 93 US-SSN-shaped matches. Most are concentrated in ABCD and MulDoGO. No raw matched strings or speaker names were exported.
- No malformed turn lines, replacement characters or disallowed control characters were observed. The corpus contains about 86K special speech annotations.

**Decision:** CEDD is a strong large-scale dialogue-text candidate, but the aggregate must not be treated as a uniform open-domain chat corpus. Use source-family stratification and weighting; review ABCD/MulDoGO privacy flags; preserve original source license conditions and CC BY-SA obligations. OASST1 remains the primary assistant-response SFT candidate. Both remain `NOT_APPROVED` for training pending rights, privacy, split and tokenizer-token audits. See `docs/ADGI_CEDD_COMMUNICATION_AUDIT_20261227.md` for detailed findings.

## OASST1 audit result (2026-12-27)

The cloud audit completed successfully on run `52097427987` (artifact `17971157254`), using pinned revision `a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb` and source archive SHA-256 `2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7`.

- 10,364 trees; 88,838 messages total.
- 41,305 English messages across 3,660 trees containing at least one eligible English assistant target.
- 24,076 eligible English assistant targets; 19,450,355 target characters and approximately 3,147,972 whitespace-separated words.
- 1,553 deleted messages, 1,334 rejected-review messages, and 263 messages with positive PII labels (categories may overlap).
- English message text contains 46 email-shaped and 31 US-phone-shaped matches; these are pattern counts, not confirmed personal data.
- The source is multilingual; the first ADGI milestone remains English-only.

**Decision:** OASST1 is suitable as a leading dialogue-SFT candidate, subject to rights/privacy review and tree-isolated splits. Its roughly 3.15 million English assistant-target whitespace words are not sufficient as the sole from-scratch language-pretraining corpus for the 12-layer baseline. A larger continuous English corpus must be audited separately. Exact ADGI token counts are still pending. See `docs/ADGI_OASST1_COMMUNICATION_AUDIT_20261227.md` for full evidence and limitations.

The audit reports metadata only; it did not redact source records, inspect all PII, or approve training. `training_eligibility` remains `NOT_APPROVED` and `training_status` remains `NOT_TRAINED`.

## References

- OpenAssistant OASST1 dataset card and files: https://huggingface.co/datasets/OpenAssistant/oasst1
- OASST1 train split viewer (84.4K rows and message-tree fields): https://huggingface.co/datasets/OpenAssistant/oasst1
- OASST1 paper: https://arxiv.org/abs/2304.07327
- Databricks Dolly 15k dataset card and CC BY-SA 3.0 terms: https://huggingface.co/datasets/databricks/databricks-dolly-15k
- Databricks description of Dolly's 15K human-generated instruction/response examples: https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm
- Chatbot Arena Conversations license distinction and collection notes: https://huggingface.co/datasets/lmsys/chatbot_arena_conversations
- LMSYS-Chat-1M dataset card and collection description: https://huggingface.co/datasets/lmsys/lmsys-chat-1m
