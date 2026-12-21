# v6 ASCII normalization fast-path: real-corpus paired pilot

Status: executable runbook; no external corpus is included or automatically acquired.

## Purpose

Run the exact same baseline-versus-ASCII-fastpath paired ablation against an owner-approved UTF-8 JSONL corpus. The benchmark reuses the same immutable source for all six preparations, alternates run order, independently replays every output, and requires exact train/validation/test shard hashes within every pair.

This is a runtime ablation only. It does not evaluate tokenizer compression, model quality, or end-to-end training throughput.

## Corpus admission

Before running, the data owner must approve the actual text's license and intended processing. Record dataset/release, source URL, retrieval date, license applying to the text itself, language/domain coverage, acquisition transformations, and the frozen source SHA-256. Do not infer text rights from a dataset wrapper or archive license.

Prefer a source with document-level provenance and explicit rights metadata. Preserve the full source family before grouping; do not randomly sample rows before the group graph is constructed. If the source is multilingual, report language and source strata separately outside this single aggregate runtime score.

## Privacy and execution boundary

- Keep the source corpus, generated shards, manifests, provenance sidecars, and report in an access-controlled local or approved private environment.
- Do not commit the corpus, raw documents, canonical URLs, provenance IDs, generated shards, or the full report to GitHub.
- The benchmark JSON report contains corpus hash/size/counts, timings, shard hashes, and run metadata, but no raw text or source path. Treat even hashes and shard fingerprints as controlled research metadata if the source is sensitive.
- Do not run this on GitHub-hosted CI with private data. Do not paste private text or identity-bearing metadata into issues or PR comments.
- Use an immutable copy of the complete corpus for the whole run. The script reads the input file; it writes only beneath the separate output directory.

## Input format

UTF-8 JSONL, one JSON object per line. Each record must include:
- document_id: unique, non-empty string;
- text: string.

Optional provenance fields accepted by the corpus preparation pipeline:
- source_document_id;
- document_family_id;
- canonical_url.

Do not fabricate provenance when the upstream source does not supply it. The intake helper validates UTF-8 JSONL shape and required fields; the preparation parser additionally validates duplicate IDs and provenance types.

## Run

From a clean checkout of the benchmark branch, with project dependencies installed:

```bash
export CORPUS=/secure/private/adgi-pilot/corpus.jsonl
export OUT=/secure/private/adgi-pilot/v6-ascii-paired-output
sha256sum "$CORPUS"
wc -c "$CORPUS"
python experiments/adgi_model_output/benchmark_native_corpus_normalization_paired.py \
  --corpus "$CORPUS" \
  --repeats 3 \
  --output-dir "$OUT"
```

The output directory must not exist before the run and must be separate from the source corpus. The benchmark performs three alternating baseline/optimized pairs, six full preparations, and six independent source-to-shard replay verifications. It can take substantial time and disk space; ensure sufficient capacity before starting.

The resulting report is:
$OUT/normalization_paired_ablation_report.json

## Hard acceptance gates

A technically valid run requires all of the following:

1. All six preparations complete successfully.
2. All six independent source-to-shard replays pass.
3. The baseline and optimized train, validation, and test shard SHA-256 values match within each of the three pairs.
4. Every run uses the same source SHA-256 and source byte count.
5. The generated document counts and split counts are identical between each baseline/optimized pair.
6. No source records are omitted, duplicated, or manually moved to improve the result.

Any mismatch is a hard failure. Do not interpret timings from a failed run.

## Report and interpretation

Report separately:
- corpus SHA-256, source bytes, document count, and UTF-8 text bytes;
- language/domain/source-family composition from the approved source manifest;
- baseline and optimized medians plus all three paired ratios;
- Pass 1 ingest/grouping, Pass 2 shard/provenance writing, and component assignment/digest timings;
- exact shard-hash equality and independent replay status.

A speedup on one real corpus is evidence only for that corpus and execution environment. It does not establish a universal speedup, production capacity, or end-to-end training improvement. Compare ASCII-heavy, CJK-heavy, and mixed-script corpora separately when approved sources are available. Do not pool unrelated corpora into a single headline ratio.

## Current status

The paired benchmark previously passed two 100k synthetic runs with approximately 19% preparation-time reduction and exact paired shard equality. Those synthetic results are not real-corpus evidence. The repository's current curated Chinese language-grounding examples are task datasets, not an admitted natural-web corpus, and must not be relabeled as real-world text.

The next evidence gate is an owner-approved external corpus snapshot. Until that exists, real-corpus performance remains untested and no production adoption decision is justified.
