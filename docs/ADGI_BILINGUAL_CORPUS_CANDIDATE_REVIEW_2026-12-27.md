# Bilingual Corpus Candidate Review — 2026-12-27

## Decision

This is a discovery shortlist, not a training approval. None of these sources is approved for ADGI formal training yet. The key distinction is between broad natural-language pretraining (CPT) and dialogue supervised fine-tuning (SFT): dialogue-only datasets cannot replace a broad text corpus.

## Candidates

| Candidate | Intended role | Publicly stated scale/coverage | Rights and unresolved risks | Current decision |
|---|---|---|---|---|
| HuggingFaceFW/FineWeb-2 (cmn_Hani) | Chinese broad-text CPT | Dataset card reports 543,543,038,750 words, 636,058,984 documents, 2.42 TB for Mandarin Chinese | ODC-By 1.0; use is also subject to CommonCrawl Terms of Use. Requires source/rights review, privacy review beyond the published filters, and exact sampled-shard provenance. The card cautions that language filtering is not equally validated for every language. | Priority CPT candidate; NOT_APPROVED |
| HuggingFaceFW/FineWeb (English) | English broad-text CPT | Dataset card reports over 18.5T tokens (original release ~15T), sourced from 96 CommonCrawl snapshots | ODC-By 1.0; CommonCrawl Terms of Use also apply. The card describes email/public-IP anonymization, but not comprehensive privacy removal. | Priority CPT candidate; NOT_APPROVED |
| PleIAs/Common Corpus | Rights-traceable multilingual CPT candidate | Current card reports 2.27T tokens and 33 languages above 1B tokens; it says the third version is expanding Chinese, Japanese, Arabic, Korean and Hindi coverage. Per-document source/license fields are available. | The current card does not give a clear Chinese token total; its Chinese expansion is described as ongoing. Must inspect the exact revision, language counts, source URLs, and each document's license. Filter to a rights-approved license allowlist rather than treating the aggregate label as blanket permission. | High-priority rights-transparent candidate; Chinese volume unverified; NOT_APPROVED |
| GEM/CrossWOZ | Chinese dialogue SFT / evaluation candidate | 6K dialogue sessions and 102K utterances; Chinese multi-domain task-oriented dialogue | Dataset card labels Apache-2.0 and says annotators consented for research use; the same card also reports open/commercial-use rights. Resolve this consent/rights wording against the original source terms and inspect content before use. It is task-oriented, not broad conversational coverage. | SFT/eval candidate only; NOT_APPROVED |
| OpenCSG/SmolTalk-Chinese | Chinese dialogue SFT candidate | Hugging Face card shows about 11K training rows | Although the repository metadata shows Apache-2.0, its README describes an OpenCSG Community License and states additional permission requirements for commercial use. The discrepancy must be resolved against the exact data release and use case. It is model-generated/curated conversational data and needs provenance/quality review. | Hold pending rights clarification; NOT_APPROVED |

## Practical direction

1. For broad language learning, prioritize a bounded, reproducible sample from English FineWeb and Mandarin FineWeb-2, but only after documenting ODC-By attribution and CommonCrawl terms, source hashes, and privacy review. Do not download multi-terabyte full corpora for the initial 8-layer baseline.
2. In parallel, inspect PleIAs Common Corpus at a pinned revision. It may offer better per-document provenance and license filtering, but do not assume Chinese scale until the current data files and metadata confirm it.
3. Keep dialogue SFT separate. CrossWOZ can contribute Chinese task-oriented examples after rights/consent review; it cannot provide the general chat breadth needed alone. SmolTalk-Chinese remains on hold until its Apache-2.0 metadata and Community License wording are reconciled.
4. Build a small rights-cleared bilingual development corpus and a separate sealed test corpus. Do not mix benchmark test conversations into training.
5. Run exact ADGI-tokenizer counts, language balance, source/URL deduplication, PII scanning, quality sampling, and conversation-tree leakage checks on the final prepared artifacts. Preserve per-document source and rights metadata.

## Source references

- FineWeb-2 dataset card: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2
- FineWeb-2 README/licensing and language caveats: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/blob/main/README.md
- FineWeb dataset card and CommonCrawl processing/privacy description: https://huggingface.co/datasets/HuggingFaceFW/fineweb
- PleIAs Common Corpus dataset card and per-document metadata/provenance description: https://huggingface.co/datasets/PleIAs/common_corpus
- GEM/CrossWOZ dataset card: https://huggingface.co/datasets/GEM/CrossWOZ
- OpenCSG SmolTalk-Chinese dataset card: https://huggingface.co/datasets/opencsg/smoltalk-chinese
- OpenCSG SmolTalk-Chinese README/license text: https://huggingface.co/datasets/opencsg/smoltalk-chinese/blob/main/README.md

## Training gate

All candidates remain NOT_APPROVED and NOT_TRAINED until rights, privacy, quality, deduplication, language-balance, and exact-artifact checks are completed and explicitly approved. This document does not authorize acquisition or training.
