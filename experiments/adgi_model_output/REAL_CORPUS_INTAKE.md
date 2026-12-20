# Real-corpus intake and licensing protocol

Status: source-selection policy; no corpus has yet been downloaded or admitted.

## Objective

Create a reproducible multilingual evaluation corpus for comparing (a) the number
of native ADGI information-code units and (b) the number of units produced by
one explicitly versioned conventional tokenizer. Keep this separate from the
compact-storage benchmark and from model-quality evaluation.

## Admission rules

A corpus shard may enter the formal evaluation set only when its manifest
records:

- exact dataset name, release, source URL and retrieval timestamp;
- language and script identifiers, plus the upstream language-ID metadata;
- the license/rights statement that applies to the actual text, not merely the
  archive, packaging, annotations or dataset wrapper;
- source collection and document provenance fields where supplied;
- exact source shard names, byte sizes and SHA-256 digests;
- extraction/decoding version, filters, deduplication policy and normalization;
- document count, total original UTF-8 bytes and language distribution.

Do not commit large source corpora to Git. Keep immutable source manifests and
reproducible acquisition instructions in the repository; store licensed data
in a controlled data location and record its checksums.

## Candidate assessment

### 1. Wikimedia translation corpus via OPUS

OPUS currently lists the Wikimedia translation corpus at release v20260327
under CC-BY-SA 4.0, with 357 languages and 79 million sentence fragments.
This is a useful multilingual pilot candidate because the content release
identifies a concrete license and language inventory. However, it is translated
Wikipedia article content, not a representative sample of naturally authored
monolingual web text. Treat it as a parallel/translation-domain pilot and
preserve attribution and share-alike obligations. It must not be the only
general-language evaluation corpus.

Source: https://opus.nlpl.eu/datasets/wikimedia

### 2. HPLT v3.0

HPLT v3.0 reports 198 languages and large monolingual web-crawl collections.
The HPLT terms state that HPLT does not own the underlying text and that the
packaging is made available under CC0. CC0 on the packaging must not be
misread as a blanket license for every underlying web document. Use only if
the selected source records carry sufficient rights/provenance for the intended
use, or for a separately governed research-only experiment after legal review.
Do not redistribute the underlying text merely because the package is CC0.

Sources:
- https://data.hplt-project.org/three/
- https://hplt-project.org/datasets/v3.0

### 3. Common Corpus

Common Corpus describes document-level provenance and license metadata and
states that its collections are drawn from public-domain or permissively
licensed sources. This is a promising source for a formal training/evaluation
pipeline, but every selected record must still be filtered by its actual
document-level license and usage conditions. Do not treat the dataset-level
Apache-2.0 packaging license as the license of every source document.

Sources:
- https://huggingface.co/datasets/PleIAs/common_corpus
- https://www.modelscope.cn/datasets/AI-ModelScope/common_corpus/summary

## Recommended first pilot

1. Start with a small, auditable Wikimedia pilot for English, Chinese and Dutch
   where available, keeping each language separate and labeling the domain as
   translated encyclopedia content.
2. In parallel, inspect Common Corpus metadata and select a small source-
   filtered subset whose individual records have explicit public-domain,
   CC0 or otherwise approved permissive terms.
3. Treat HPLT as a high-coverage candidate, not an automatically rights-cleared
   corpus; inspect its source/provenance metadata before any admission.
4. Keep source collections separate in all reports. Never pool them into one
   opaque score.

## Split and leakage rules

- Split by normalized document identity and source provenance, not by random
  sentences.
- Exact duplicates and known near-duplicates must not cross calibration,
  validation and test.
- The lexical codebook and compact-symbol frequency mapping must be built from
  training/calibration documents only.
- The held-out evaluation text must never influence dictionary admission,
  codebook construction, frequency mapping or hyperparameter selection.
- Pin one codebook digest and one tokenizer name/version/revision for each run.

## Required measurements

For every language and source collection, report separately:

1. Native ADGI code units per document and total.
2. Conventional tokenizer units per same original document.
3. Ratio of the two sequence lengths.
4. Original UTF-8 bytes and complete serialized ADGI storage bytes, including
   headers and codebook metadata.
5. OOV/raw-Unicode fallback rate and dictionary coverage.
6. Source-level document counts, character counts and language-ID quality.

Do not infer storage compression from fewer model sequence units, or infer model
compute savings from shorter serialized files.

## Non-goals

This intake protocol does not assert that ADGI already compresses real language,
that the selected corpora are representative of all language use, or that the
model preserves semantic quality after encoding. Those are separate empirical
gates.
