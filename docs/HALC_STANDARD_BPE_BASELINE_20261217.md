# HALC tokenizer baseline: standard 32k BPE

**Status:** implementation and measurement harness added; benchmark result pending execution.  
**Scope:** compare standard byte-level BPE implementations on the checked-in Chinese holdout corpus before building any HALC L2-L4 vocabulary.

## Review disposition of the seven-point audit

| Finding | Disposition | Correction |
|---|---|---|
| Missing same-size standard BPE control | ACCEPT | Add Hugging Face ByteLevel BPE and SentencePiece BPE at requested 32k vocabulary. |
| L1-L4 may duplicate BPE | ACCEPT | Treat character/word/multiword merges as tokenizer baseline, not a HALC novelty claim. HALC must beat same-size BPE or be dropped. |
| Corpus size is the real bottleneck | ACCEPT WITH CORRECTION | Current repository manifests do not substantiate a 1.45M-token neural-pretraining corpus. The MTC manifest explicitly says it is a target plan, with 74 authored scenarios, 32 source catalog entries and zero verified evaluation records. The alpha66 file has 3,943 training and 980 holdout text records, but is a narrow construction/slot-grounding corpus, not general Chinese pretraining data. |
| L6 semantic-equivalence circularity | ACCEPT | Remove L6 from tokenizer experiment. Semantic equivalence requires a separately specified annotation/oracle strategy and is not solved by tokenization. |
| Compute budget absent | ACCEPT | Do not run four 35M-model × 710M-token training experiments. First run tokenizer-only BPE baseline. No model training is authorized by this protocol. |
| Negative-result handling / split projects | ACCEPT WITH MODIFICATION | Split tokenizer research from typed semantic/DSL research. L5/L6 are not automatically DSL; they require a separate semantic representation proposal and should not be coupled to tokenizer success. |
| Semantic-cost DP is vague | ACCEPT | For tokenizer segmentation, use deterministic minimum-token segmentation only after the vocabulary is fixed. Semantic risk is excluded from the tokenizer objective; semantics belongs to a separately evaluated layer. |

## Important correction to the corpus arithmetic

A tokenizer that represents the same text with one-third as many tokens changes a 1.45M-token count to approximately 0.483M tokens, not 4.35M. It does not create three times more source information. More text can fit in a fixed storage budget only if the underlying corpus is available and the byte-level storage representation is actually smaller.

The Chinchilla 20:1 ratio is a compute-optimal scaling observation, not a hard parameter-count ceiling for a small domain corpus. It should not be used to infer that a tokenizer change turns an inadequate corpus into a sufficient pretraining dataset.

## Existing repository evidence

The alpha.89 candidate already contains:
- adgi/native_tokenizer.py: a byte-level BPE implementation with a 260-token byte base and merge vocabulary;
- scripts/benchmark_native_tokenizers.py: a synthetic benchmark comparing ADGI byte-BPE with SentencePiece **Unigram**, not standard BPE;
- docs/ADGI_TOKENIZER_BENCHMARK_BASELINE_20261217.md: a synthetic-only baseline at 512/1024 vocabulary;
- examples/language_grounding_zh/alpha66_5000_leakfree_dataset.json: 3,943 training and 980 holdout records;
- knowledge/foundation/ADGI_MTC_3M_DATASET_MANIFEST.json: a 3M-record target plan, not an existing corpus; its current inventory reports 74 authored scenarios, 32 source catalog entries and zero verified evaluation records.

Therefore the previous benchmark does not answer the 32k standard-BPE question. The new runner uses the alpha66 training partition only for tokenizer training and the holdout partition only for measurement.

## Experiment

Run:
\`\`\`bash
python -m pip install tokenizers sentencepiece
python scripts/run_halc_bpe_baseline.py \
  --dataset examples/language_grounding_zh/alpha66_5000_leakfree_dataset.json \
  --vocab-sizes 2048 32000 --repeats 3 \
  --output artifacts/halc_bpe_baseline.json
\`\`\`

Controls:
1. ADGI fixed UTF-8 byte tokenizer (260 IDs, one token per byte).
2. Hugging Face Rust ByteLevel BPE (requested 32k).
3. SentencePiece BPE with byte fallback (requested 32k).

Both BPE models train only on the training partition. All three are measured on the same held-out texts. The report includes actual vocabulary size, UTF-8 bytes, Unicode and CJK character counts, tokens, bytes/token, tokens/CJK-character, latency and exact round-trip.

A result with actual_vocab_size below 32000 is explicitly marked as not reaching the target vocabulary; it is not presented as a matched-32k comparison. A narrow 4k/980 construction corpus cannot stand in for the missing general-language pretraining corpus.

## HALC implementation result at matched 2,048 vocabulary

The HALC literal n-gram prototype was run on the same alpha66 train/holdout split and same requested/actual vocabulary size as the BPE baselines.

| Backend | Actual vocab | Holdout tokens | Tokens/CJK char | Train/mining seconds | Median encode seconds |
|---|---:|---:|---:|---:|---:|
| HALC literal n-gram dictionary | 2,048 | 7,927 | 0.82137 | 0.2410 | 0.00922 |
| ADGI native ByteBPE | 2,048 | 6,076 | 0.62957 | 14.5261 | 0.02734 |
| Hugging Face ByteLevel BPE | 2,048 | 5,861 | 0.60729 | 0.1495 | 0.00646 |
| SentencePiece BPE | 2,048 | 5,943 | 0.61579 | 0.02934 | 0.00217 |

All round trips passed. HALC used 30.46% more tokens than ADGI native ByteBPE, 35.25% more than Hugging Face ByteLevel BPE, and 33.38% more than SentencePiece BPE. Its 133,533-byte dictionary metadata is larger than the complete 118,044-byte training text partition.

**Decision:** reject the current HALC L2-L4 literal n-gram tokenizer as a replacement for standard BPE on this diagnostic corpus. The result does not prove all possible multi-granular encodings are inferior, but it does show that the current candidate-mining/DP approach has no demonstrated advantage. Do not spend further engineering effort optimizing its n-gram vocabulary unless a materially different algorithm and a measurable reason are proposed. Parameterized templates and semantic alignment remain a separate research track.

Workflow for the integrated HALC test and benchmark: [run #50077897331](https://github.com/hkm665/ADGI-1.0/actions/runs/50077897331). The HALC focused tests and compile check passed; the benchmark completed and uploaded artifact "halc-bpe-baseline". This run used code head bc8797c9355df9011223fe4035190a62d9993381; later changes to this report are documentation-only.

## Decision gates

- **Gate A — corpus availability:** obtain a provenance-qualified, deduplicated and split-safe general Chinese/multilingual corpus. Do not label the 3M target manifest as collected data.
- **Gate B — standard baseline:** measure a full 32k BPE on that corpus, with the tokenizer trained only on train data and evaluated on held-out families.
- **Gate C — HALC L1-L4:** only implement a separate multi-granular tokenizer if it demonstrates a reproducible gain over same-size standard BPE in held-out tokens/byte and end-task quality, after counting vocabulary/embedding overhead.
- **Gate D — semantic representation:** move parameterized templates and cross-language semantic sharing to a separate typed semantic/DSL research track. Do not count those as tokenizer wins.
- **Negative result:** if standard BPE matches or beats the proposed L1-L4 vocabulary, drop custom L2-L4 merge logic. Retain the fixed byte fallback and exact reversible mapping. Continue semantic templates only as a separate project if they show independent task value.

## Non-claims

This experiment does not demonstrate:
- HALC superiority;
- 1.45M verified pretraining tokens;
- a trained ADGI model;
- reduced model FLOPs;
- semantic equivalence or cross-lingual reasoning;
- production tokenizer readiness.


## Measured result (2026-12-17)

The baseline runner completed successfully on workflow run [#50076734056](https://github.com/hkm665/ADGI-1.0/actions/runs/50076734056). Detailed results, corpus counts, vocabulary saturation, caveats and next gates are recorded in [HALC_STANDARD_BPE_BASELINE_RESULTS_20261217.md](HALC_STANDARD_BPE_BASELINE_RESULTS_20261217.md).

At matched 2,048 vocabulary:
- ADGI native ByteBPE: 6,076 holdout tokens;
- Hugging Face ByteLevel BPE: 5,861 holdout tokens;
- SentencePiece BPE: 5,943 holdout tokens.

All round trips were exact. The requested 32k vocabulary was not reached: actual vocabularies were 2,351 (ByteLevel BPE) and 16,974 (SentencePiece BPE). This demonstrates that the checked-in 4k/980 construction corpus is too small/narrow for a 32k baseline, not that 32k BPE is intrinsically unsuitable.

The measured source is not general-language pretraining data. The 1.45M-token claim remains unverified against the repository's current corpus manifests.


## V1.4 implementation update: dedup audit and four-way tokenizer runner

The research branch now adds a provenance-aware corpus audit:

- scripts/audit_tokenizer_corpus.py
- tests/test_tokenizer_corpus_dedup_audit.py

Input is UTF-8 JSONL with required id, text, source_url, license, license_status, permitted_uses, source_family, and split (train, validation, or test) fields. license_status must be approved and permitted_uses must explicitly contain tokenizer_training; this checks recorded metadata, not legal validity. The audit performs deterministic NFC/line-ending normalization, exact SHA-256 deduplication, SimHash/LSH near-duplicate candidate generation followed by character-shingle Jaccard confirmation, and source-family / cross-split leakage checks. It refuses to write a deduplicated output if leakage is detected.

Example:

~~~bash
python scripts/audit_tokenizer_corpus.py \
  --input data/provenance_qualified_corpus.jsonl \
  --report artifacts/tokenizer_corpus_dedup_audit.json \
  --deduplicated-jsonl artifacts/tokenizer_corpus_deduplicated.jsonl
~~~

Near-duplicate candidate generation is heuristic, not exhaustive. Source-family isolation remains the primary leakage control; ambiguous clusters require review. The audit caps candidate pairs at 1,000,000 by default and fails closed if exceeded; exact duplicate copies are skipped in candidate generation because their clusters are already known.

The baseline runner now includes:
- Unicode codepoint vocabulary + fixed UTF-8 byte fallback;
- ADGI-owned literal word/phrase dictionary + byte fallback (requested 30.5K; actual size must be reported);
- Hugging Face ByteLevel BPE at requested 30.5K, 32K and 44K sizes;
- existing 2,048 matched-size diagnostic controls.

CI runs focused tests and a tokenizer saturation diagnostic on alpha66. This diagnostic dataset is synthetic and narrow; it is not the qualifying corpus needed for the real four-way comparison. A 32K/44K target not reached by actual vocabulary size is reported as saturation, never as a successful full-size baseline.

The V1.4 roadmap addendum is in docs/ADGI_LANGUAGE_COMPRESSION_AND_SEMANTIC_ROADMAP_V1_0.md. No production tokenizer, model, checkpoint, or training path is modified.


For a reviewed corpus, the benchmark runner also accepts the deduplicated JSONL output directly. It re-runs the duplicate/family-leakage audit before fitting any tokenizer and requires an explicit operator signoff flag:

~~~bash
python scripts/run_halc_bpe_baseline.py \
  --dataset artifacts/tokenizer_corpus_deduplicated.jsonl \
  --provenance-approved \
  --evaluation-split test \
  --vocab-sizes 30500 32000 44000 \
  --self-vocab-size 30500 \
  --repeats 3 \
  --output artifacts/real_corpus_four_way_baseline.json
~~~

The signoff flag records that a human has externally reviewed source and license evidence; it does not itself prove legal eligibility. The runner rejects JSONL with duplicate clusters or source-family leakage and uses only the train partition to build vocabularies. The selected validation/test partition is measurement-only.


## Fixed phrase admission boundary (V1.4 follow-up)

HALC n-gram mining is a candidate generator, not a production admission authority. The implementation now rejects obvious variable-bearing candidates (numeric/date-like values, common Chinese/English conditional and comparison markers, placeholders and sentence/slot punctuation). Mined DictionaryEntry values are marked admission_status=candidate. The default HALCTokenizer rejects candidate/rejected entries; only the isolated diagnostic runner uses allow_unreviewed=True. Explicitly approved entries carry entry_class=fixed_lexical and variable_policy=none. The artifact schema is now v2. This is only a conservative lexical screen: it cannot reliably identify arbitrary Chinese proper names or determine semantic invariance from strings alone. Every production phrase entry therefore still requires reviewed domain-lexicon approval.

The three-way boundary is:
- L1 fixed lexical expression: may receive a dedicated phrase token after approval.
- L2 parameterized rule/template: remains a typed DSL/AST with explicit slots and operators; never collapse an instantiated rule sentence into one phrase token.
- L3 free/runtime values: preserve as typed values or lossless text spans with the existing token/character/byte fallback.

Example: “经理审批” may be L1; “如果金额超过1000元则需要经理审批” is not a single L1 entry. Its rule structure belongs to L2 and 1000 belongs to L3. Likewise, an employee/date instance sentence must not become one dictionary item.

Pre-segmentation does not itself align fixed-length training-window truncation to sentence boundaries. That requires explicit sentence segmentation, a sentence-boundary marker, and boundary-aware sequence packing. Phrase-token savings and sentence-boundary retention must be measured separately.
