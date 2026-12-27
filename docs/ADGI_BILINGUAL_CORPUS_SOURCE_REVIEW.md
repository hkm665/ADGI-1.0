# ADGI English-first pretraining corpus source review

**Review date:** 2026-12-26  
**Purpose:** identify candidate source families for a from-scratch English general-language baseline.  
**Decision status:** research shortlist only. No source in this document is approved for model training. Approval must be recorded against the exact acquired corpus fingerprint using the repository's `adgi-corpus-rights-approval-v1` manifest.

## Current engineering gate

The formal `adgi_12l`, `adgi_48l`, and experimental non-smoke profiles now require both:

- `--require-provenance`
- `--require-rights-approval --approved-corpus-manifest <reviewed-manifest.json>`

The training loader's corpus fingerprint must equal the fingerprint checked during rights preflight. A mismatch or incomplete provenance fails closed. A dataset card's license label is not, by itself, per-document proof of permission.

## Candidate source review

| Source family | Language fit | Published licensing / terms evidence | Current decision |
|---|---|---|---|
| FineWeb2 | Multilingual; dataset card describes 1,000+ languages and identifies Chinese among its evaluation languages. English is directed to the original FineWeb dataset. | FineWeb2 card states ODC-By 1.0 and separately notes CommonCrawl Terms of Use. | Deferred for a later Chinese expansion; not part of the first baseline. Need inspect exact Chinese subset/version, source-level metadata, opt-outs/PII handling, CommonCrawl terms, attribution obligations, and the actual acquired records before approval. |
| Original FineWeb / FineWeb-Edu | English. FineWeb2's card directs English users to original FineWeb. | FineWeb2 card describes the original FineWeb relationship; exact source-card terms and per-record provenance must be checked at acquisition. | **First candidate for the English-only first baseline.** Do not assume FineWeb2's stated license automatically governs every separate dataset variant. |
| Chinese and English Wikipedia dumps (not selected for first baseline) | Strong encyclopedic/reference coverage, not sufficient as the sole general-language corpus. | Wikimedia states most text is CC BY-SA, with some GFDL material; Creative Commons documents the move to CC BY-SA 4.0 for new edits while older edits remain under BY-SA 3.0. | **Supplementary candidate only.** Need version-aware license tracking, attribution/share-alike review, and treatment of GFDL/other exceptions. |
| Common Corpus (PleIAs) | The current Hugging Face dataset metadata lists both `zh` and `en`; the card also describes a third expanded release with Chinese and other Asian-language collections. Exact Chinese volume in the selected snapshot still needs measurement. | The upstream card describes the contents as uncopyrighted or freely licensed and exposes a per-document `license` field plus source identifiers/URLs for most records. Do not treat a hosting-repository/package license badge as a blanket license for every underlying text. | **Candidate for a later multilingual expansion; excluded from the first English-only baseline.** Pin the exact dataset revision/config, measure English records for the first baseline, inspect per-record license values and original sources, and verify the technical report before approval. The public repository is multi-terabyte, so stream/filter a small sample rather than downloading it wholesale. |
| Oasis-Corpus | Dataset card reports large Chinese and English CommonCrawl-derived text collections. | The inspected card did not establish sufficiently clear per-record training-rights evidence for this review. | **Hold.** Do not ingest until exact source, license, opt-out, and training-use evidence can be verified. |

## Published language-distribution reference (background only; not used for first-run sampling)

The Common Corpus ICLR 2026 technical report publishes the following language counts for the report's evaluated corpus snapshot:

| Language | Documents | Words | Tokens |
|---|---:|---:|---:|
| English | 154,175,907 | 634,794,970,595 | 968,757,721,747 |
| Chinese | 1,426,017 | 329,649,628 | 2,238,230,225 |

The ratio is background information only. The first ADGI baseline will sample and evaluate English only; no Chinese balancing decision is needed for this experiment. The table is from the report snapshot and does **not** establish the distribution of the current Hugging Face `main` revision.

Source: Common Corpus, ICLR 2026 technical report, Table 5 language distribution.

## Bounded Common Corpus sample audit

The first English-only cloud sample audit completed on 2026-12-27. Its findings and limitations are recorded in [ADGI_ENGLISH_CORPUS_SAMPLE_AUDIT_20261227.md](ADGI_ENGLISH_CORPUS_SAMPLE_AUDIT_20261227.md). The sampler now maps dataset display labels such as `English` to `en`; the sample is still review-only and not approved for training.



The public Hugging Face dataset page currently reports approximately 4.49 TB and 69,907 dataset rows. These are hosting/viewer-level figures, not a verified count of Chinese or English source documents. The dataset card lists `zh` and `en` among its language metadata and describes the expanded third release, but the usable language distribution must be measured from a pinned snapshot.

The repository now includes `scripts/audit_common_corpus_sample.py`. It:

- resolves the requested dataset revision to a full immutable commit SHA;
- enumerates parquet files and selects a deterministic bounded spread across the file list;
- streams records without requesting a full local dataset download;
- collects a deterministic reservoir sample of English records by default (other languages require an explicit CLI override) with per-record license, identifier, collection, creator, date, token count, content hash, and short text preview;
- writes a sample JSONL and a manifest recording the pinned revision, selected files, scan cap, language counts, and missing license/source metadata;
- marks the result `NOT_APPROVED` and `NOT_TRAINED` unconditionally.

Run in the Get Hope environment after installing the optional audit dependencies:

```bash
python -m pip install 'datasets>=3.0' 'huggingface_hub>=0.25' 'langid>=1.1.6,<2'
python scripts/audit_common_corpus_sample.py \
  --output-dir artifacts/corpus_review/common_corpus \
  --revision main \
  --max-files 4 \
  --per-language 100 \
  --max-records 20000 \\
  --languages en
```

This is a sample discovery tool, not a legal approval or representative census. Review the output's exact pinned revision and source records before deciding whether to acquire a larger frozen corpus. Never pass the sample JSONL directly to formal pretraining.

## Required acquisition record

For every acquired document, preserve at minimum:

- stable document ID and exact text bytes;
- source dataset, version/snapshot, subset/language, original document path or URL;
- source archive/file hash and document-content SHA-256;
- explicit license status and license reference;
- collection timestamp, language identification, and quality metadata;
- source grouping/split-family identity to prevent near-duplicate leakage across train/validation;
- PII/opt-out processing record where applicable.

Do not normalize away the original source identity. Any filtering, deduplication, language balancing, or quality selection must be reproducible and reflected in the final corpus fingerprint.

## Minimum acceptance sequence

1. Acquire a small, legally reviewed English sample from the selected candidate; do not download or train on a large corpus before the source review.
2. Inspect representative English documents manually for encoding, boilerplate, spam, duplication, unsafe personal data, and language-label errors.
3. Quantify document counts, bytes/tokens, English language validity, domains, document lengths, duplicates, and quality exclusions.
4. Ensure split-family and near-duplicate groups cannot cross train/validation/test.
5. Produce a frozen corpus snapshot and manifest; compute the exact corpus fingerprint.
6. Obtain explicit human approval for model training, including jurisdiction, permitted use, reviewer, evidence references, and per-document approvals.
7. Run the formal 12-layer baseline only against that frozen, approved fingerprint. Preserve the corpus snapshot, tokenizer, training config, logs, and checkpoint identity.

## Sources inspected

- FineWeb2 dataset card: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2
- FineWeb2 repository and pipeline: https://github.com/huggingface/fineweb-2
- Wikimedia reuse FAQ: https://meta.wikimedia.org/wiki/Ask_a_question/FAQ/en
- Creative Commons announcement on Wikipedia's CC 4.0 transition: https://creativecommons.org/2023/06/29/wikipedia-moves-to-cc-4-0-licenses/
- Oasis-Corpus dataset card (held pending clearer rights evidence): https://huggingface.co/datasets/Oasis-Team/Oasis-Corpus
- Common Corpus upstream dataset card and language/license metadata: https://huggingface.co/datasets/PleIAs/common_corpus
- Common Corpus ICLR 2026 technical report (Table 5 language distribution and source provenance): https://openreview.net/attachment?id=0wSlFpMsGb&name=pdf
- Common Corpus source discussion documenting the language metadata field: https://huggingface.co/datasets/PleIAs/common_corpus/discussions/2

**Important:** this is a source shortlist, not legal advice and not a training authorization. No model training should start from these names alone.

## Second bounded English scan: source/token concentration (2026-12-27)

The follow-up scan completed successfully in [GitHub Actions run 52089782820](https://github.com/hkm665/ADGI-1.0/actions/runs/52089782820). It scanned at most 50,000 records across 8 deterministically selected Parquet files at pinned revision `41a168bb09f9f77ab1161c1ad2dd6c82b0172d0b`.

Within this bounded scan, 13,217 non-empty records were labelled English, spanning 65 collection labels, with 68,484,632 known tokens. The five largest collections account for 74.37% of these tokens; the top three account for 55.85%. This confirms that document-count weighting is unsuitable as the sole mixture control. Full source/token figures and limitations are in [ADGI_COMMON_CORPUS_ENGLISH_SCAN_DISTRIBUTION_20261227.md](ADGI_COMMON_CORPUS_ENGLISH_SCAN_DISTRIBUTION_20261227.md).

This remains a selected-file scan window, not a representative full-corpus census. English metadata labels are not proof of monolingual text. The results support source-stratified auditing and token budgeting only; they do not approve any collection, settle license questions, or authorize training.

CI for the updated audit script and tests passed on commit `d9929ce7a1b3e116673d4cd25d8b3ed463b4ff9e` (runs `52089782820` and `52089782821` respectively).

## Source-stratified English-label review (2026-12-27)

The audit workflow now takes an additional reservoir quota of up to 5 records per collection, alongside the global per-language sample. The resulting review contained 302 unique text hashes across 65 collection labels. Manual spot checks found that `language=en` is not a sufficient text-level language gate: some inspected records were mixed-language, non-English fragments, OCR/table text, legal boilerplate, or patent claims. Details and examples are documented in [ADGI_COMMON_CORPUS_ENGLISH_STRATIFIED_REVIEW_20261227.md](ADGI_COMMON_CORPUS_ENGLISH_STRATIFIED_REVIEW_20261227.md).

Decision: require independent text-level language identification, confidence handling, and source-specific quality classification before proposing token budgets. This is qualitative spot checking only; it does not establish a corpus-wide error rate or training eligibility. Common Corpus remains NOT_APPROVED and NOT_TRAINED.

## Completed text-level language-ID and per-source review (2026-12-27)

The source-stratified artifact was extended with language identification on each selected 1,200-character preview and a per-collection result summary. In 302 reviewed rows, the detector returned English for 278, non-English for 20, and too-short for 4. Notable source-level review flags included Eurlex (2/5 detected English), TEDEUTenders (1/3), German-PD (3/5), German-Science-Pile (3/5), French-PD-diverse (3/5), and French-Science-Pile (4/6). These tiny stratified samples are triage signals only, not estimates of source-wide English precision. Raw langid scores are uncalibrated; OCR and mixed-language content require manual review.

Both updated cloud workflows passed: [English corpus audit run 52093795726](https://github.com/hkm665/ADGI-1.0/actions/runs/52093795726) and [dialogue metric regression run 52093795724](https://github.com/hkm665/ADGI-1.0/actions/runs/52093795724). The resulting audit artifact was downloaded and its per-source totals reconciled against the aggregate. Common Corpus remains NOT_APPROVED and NOT_TRAINED.

## Review-only text-quality triage (2026-12-27)

The bounded sample artifact [run 52094003879](https://github.com/hkm665/ADGI-1.0/actions/runs/52094003879) adds conservative preview-level text-quality flags. Of 302 selected rows, 4 had Unicode replacement characters and 4 were under 80 characters; none crossed the current low-alphabetic-density, high-numeric-density, or excess-control-character thresholds. These simple 1,200-character preview heuristics are review signals only, not quality certification or automatic exclusion. OCR, boilerplate, duplication, code/table contamination, and semantic usefulness still require dedicated review.
