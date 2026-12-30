# Native language-model validation corpus selection audit v1

**Status:** source audit only; no external evaluation data has been downloaded, copied into the repository, or approved for training. This document does not change the existing 12-layer checkpoint or its original validation split.

## Decision context

The existing 12-layer OASST1 pilot selected all 4,047 usable conversation trees from the pinned source archive (10,364 total trees were present; 4,047 passed the preparation filters). The 4,047 selected trees were split into 3,642 training documents and 405 validation documents. The validation evaluator's minimum-reference-content rule is 16 non-EOS tokenizer tokens. Under the current split and gate, the observed eligible validation pool is 26 Chinese documents and 369 English documents.

The 26 Chinese examples cannot satisfy the minimum of 50 independent Chinese samples. Do not lower the 16-token rule, duplicate samples, draw from the pilot's training partition, or relabel mixed-language documents to make the count pass.

## Candidate source audit

### 1. CrossWOZ — conditional approval for a separate task-oriented Chinese slice

- Official repository: https://github.com/thu-coai/CrossWOZ
- Pinned repository commit audited: `df82c9fdff91b9b130f2d6b89110d3870ba6260e`
- Repository declares Apache-2.0 and publishes official train/validation/test split counts: 5,012 / 500 / 500 dialogue sessions.
- The test split has 500 sessions and is sufficient in principle to sample 50 distinct sessions.
- Scope is Chinese cross-domain task-oriented dialogue (hotel, restaurant, attraction, metro, taxi), not open-domain daily conversation.
- Intended use for this experiment: an independently reported Chinese task-oriented naturalness/coherence slice only. Use official test sessions; never use training sessions. Construct each prompt from the dialogue history ending at a user turn and seal the corresponding human/system next response as reference. Do not leak goal/state/database annotations into the prompt unless those fields are explicitly part of the model input contract.
- Before ingestion: download only the official test archive, verify its SHA-256, inspect its actual schema, retain the LICENSE and attribution, scan PII, and confirm the official test split is not present in any ADGI training corpus/checkpoint lineage.

**Decision:** preferred first candidate for an independent 50-session Chinese task-oriented evaluation slice, subject to the ingestion checks above. It must not be pooled with open-domain scores.

### 2. HC3-Chinese — conditional candidate for open-domain Chinese QA

- Dataset page: https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese
- Source project: https://github.com/Hello-SimpleAI/chatgpt-comparison-detection
- Pinned source-project commit audited: `1f8c15c28f87e09a5abfd86ee6e15005dc7d2119`
- The dataset card declares CC-BY-SA-4.0, but the source project explicitly says source datasets with stricter terms retain those terms. Its source table is mixed:
  - `open_qa`: WebTextQA & BaikeQA, listed as MIT.
  - `finance`: FinanceZhidao, listed as CC-BY-4.0.
  - `psychology`: listed as CC0.
  - `medicine`: CC-BY-NC-4.0; exclude from this reusable evaluation set.
  - `baike`: no license; exclude.
  - `nlpcc_dbqa` and `law`: unknown; exclude.
- The Hugging Face dataset script leaves its own `_LICENSE` field empty even though the dataset card declares CC-BY-SA-4.0. Treat this as a metadata inconsistency that requires preserving the source-project's per-source rights evidence; do not infer blanket clearance from the dataset card alone.
- If the source-specific records can be tied unambiguously to the cleared categories, use only `human_answers` as sealed references. Never use `chatgpt_answers` as human references. Preserve attribution and any applicable share-alike obligations.
- The `open_qa` slice is the first candidate to inspect for at least 50 Chinese prompts with non-empty human answers. Do not assume the count until the downloaded snapshot is counted and filtered.

**Decision:** not yet approved for ingestion. Proceed only after source-level provenance, license, and content checks are completed. The candidate is for open-domain QA-style generation, not a substitute for multi-turn conversational evaluation.

### 3. Excluded or deferred candidates

- **LCCC:** the dataset card marks MIT, but its source-data, data-producer, personal/sensitive-information and consent fields are largely “Needs More Information”. The data is described as originating from Chinese social media. The repository-level license alone is not enough to establish rights for the underlying text. Exclude pending adequate provenance and privacy evidence.
- **SmolTalk-Chinese:** the card identifies model provenance (including DeepSeek model-generated conversation metadata). It is synthetic/model-generated and therefore unsuitable as an independent human-authored quality holdout. It may be considered for a separately labelled synthetic stress set, never counted toward the human-review minimum.
- **Chinese-Dialogue-180k:** large audio/instruction dataset with an Apache-2.0 card, but the source/task provenance and the very large audio payload require a separate review. It is not a quick text-only validation source.
- **Baidu Baike-derived or other source-unclear collections:** exclude until rights are established at the underlying source level.

## Evaluation design

Keep source/domain strata separate:

1. **OASST1 English:** sample 50 distinct eligible English validation documents from the existing 369-document eligible pool.
2. **CrossWOZ Chinese task-oriented:** sample 50 distinct official test dialogue sessions after schema, privacy, deduplication and reference-length checks.
3. **HC3-Chinese open-domain QA:** if and only if source-specific rights clear, sample 50 distinct Chinese `open_qa` questions with usable human answers. This is an additional open-domain QA slice, not a replacement for CrossWOZ.

Report results by language **and source/domain**. Do not present CrossWOZ task-oriented results and OASST1 open-domain results as a directly comparable language-only score. Human reviewers receive only anonymized prompts and sampled continuations; reference answers remain sealed until initial scoring is locked.

## Mandatory ingestion gates

- Pin immutable source revisions and exact source file paths.
- Record source license, source-level license evidence URL, attribution text, source SHA-256, file SHA-256, extraction script version and output fingerprint.
- Preserve original test split boundaries. Never move a source's train examples into validation.
- Exclude all pilot training document IDs and perform exact normalized-text deduplication against the full pilot corpus. Add near-duplicate screening and quarantine ambiguous matches.
- Remove PII and unusable/empty/too-short references; report every exclusion reason and resulting count by source.
- Require at least 50 distinct eligible prompts per required review stratum. If a source fails the count, the gate remains failed; do not repeat examples or relax the content threshold.
- Store only small manifests, audit reports and reproducible extraction code in Git. Keep raw corpora and generated evaluation artifacts in versioned cloud artifact storage, with checksums and access controls.
- The evaluation corpus must never enter tokenizer fitting, training, fine-tuning, prompt tuning, or remediation data.

## What is not claimed

This audit does not claim any external corpus has been downloaded, ingested, legally approved, or evaluated. It does not establish that the current checkpoint has passed Chinese generation quality. It only identifies a viable, source-separated route to build an independent review set without contaminating the existing pilot.
