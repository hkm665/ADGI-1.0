# ADGI Common Corpus privacy export verification — 2026-12-27

## Result

**The bounded review-sample export now applies the privacy triage and preview redaction in the actual collection path.** This verifies the exported previews for this run only; it is not full-document or corpus-wide PII clearance.

## Reproducibility

- Repository branch: `adgi/12-layer-attention-diagnostics-20261226`
- Commit: `e57331e87016fe1f5fed28263d0fe997227614a6`
- English corpus audit workflow run: [52095219325](https://github.com/hkm665/ADGI-1.0/actions/runs/52095219325)
- Dialogue evaluation regression workflow run: [52095219321](https://github.com/hkm665/ADGI-1.0/actions/runs/52095219321)
- Audit artifact ID: `17970436386`
- Dataset: `PleIAs/common_corpus`
- Pinned dataset revision: `41a168bb09f9f77ab1161c1ad2dd6c82b0172d0b`
- Bounded scan: 8 selected Parquet files, up to 50,000 records
- Exported review rows: 302
- Sample SHA-256: `f00b2f1a4ebdcc8813cf49744103e0b183e19ddd4911eff7c4a0c28f94546767`

## Verified export behavior

- All 302 exported rows contain `privacy_triage`.
- All 302 rows report `preview_redacted=true`.
- The manifest contains `sample_summary.selected_duplicate_privacy_triage`.
- Pre-redaction pattern counts in the selected previews: 18 email matches, 0 US SSN-pattern matches, and 3 US phone-pattern matches.
- An independent post-export scan of all 302 `text_preview` fields using the exact email, US SSN, and US phone regexes from the exporter found 0 residual matches. A deliberately broader exploratory phone-number regex did match three unredacted 10-digit strings, but inspection showed these were a DOI suffix and docket/reference identifiers, not phone-formatted values; they are documented as false positives, not redaction failures. A regression test now verifies that a formatted phone number is redacted while these numeric identifiers remain unchanged.
- The workflow's bounded audit unit tests, sample streaming, and artifact upload steps all completed successfully.
- The regression workflow for the same commit also completed successfully.

The integration test added in this commit calls the real `collect_language_sample()` export path and asserts that an email is redacted before export, the row-level triage marker is set, and the aggregate summary count is correct.


## Source families requiring manual privacy review

The manifest's pre-redaction counts identify seven sampled source families with at least one matching row:

| Collection | Rows with a match | Email matches | US phone matches |
|---|---:|---:|---:|
| arXiv | 4 | 12 | 0 |
| Open-Science-Pile | 1 | 3 | 0 |
| Marianne-Europe | 1 | 1 | 0 |
| OpenAlex | 1 | 1 | 0 |
| WTO | 1 | 1 | 0 |
| SEC | 1 | 0 | 1 |
| reg_docs | 1 | 0 | 2 |

These source-level counts are based only on the selected 302 previews. They are prioritization signals, not estimates of prevalence across those collections. The affected source families should receive manual, source-aware review before any larger acquisition. A regex match can be a public institutional contact or other non-sensitive string; it is not by itself a finding that the record is impermissible. Conversely, no detected pattern does not establish that a record is free of personal data.

## Limits and remaining risks

- Only the first 1,200 characters of each selected record are inspected.
- The patterns cover email, US SSN-shaped strings, and US phone-shaped strings only. Names, postal addresses, contextual identifiers, indirect identifiers, and other personal data are not covered.
- Phone-pattern matches can be false positives and remain review-only.
- Redaction applies to exported review previews; it does not modify source records or clear the full documents.
- Duplicate detection is limited to the selected sample previews, not the full dataset.
- A zero residual regex count means only that the same bounded regex families found no matches in the exported previews; it is not a general privacy guarantee.

## Training decision

The artifact explicitly retains:

- `training_eligibility: NOT_APPROVED`
- `training_status: NOT_TRAINED`

No training authorization is implied. Common Corpus remains a research candidate pending source-family rights review, provenance verification, quality filtering, broader privacy review, deduplication, and an approved frozen corpus fingerprint.
