# OCIR Phase 0: pure-byte versus BPE baseline protocol

**Status:** implementation committed; real-corpus training has not yet been dispatched.
**Branch:** `chatgpt/open-compositional-representation-research-20261231`
**Purpose:** establish a reproducible B1 byte-level baseline before any fixed or dynamic patch architecture is introduced.

## 1. Source corpus and isolation

- Training source: pinned OASST1 pilot `documents.jsonl`, GitHub Actions artifact ID `17852282624`.
- The source pilot contains 4,047 prepared conversation-tree documents. The existing deterministic split uses validation fraction 0.1 and seed 17; the prior corpus audit recorded 3,642 train and 405 validation documents.
- BPE tokenizer fitting is restricted to the training partition and a deterministic 200,000 UTF-8-byte sample. The pure-byte tokenizer has no fitted vocabulary.
- Both variants must report the exact same corpus fingerprint, train/validation document counts, raw train bytes and raw validation bytes.
- The OASST1 pilot is an internal first-pass corpus, not an independent broad-domain benchmark. Existing language-stratified validation is English-heavy and the Chinese slice is small; no general bilingual claim is permitted.

## 2. Variants

- `bpe-4096`: existing Byte-BPE tokenizer, 4,096 vocabulary.
- `byte`: fixed UTF-8 byte IDs, 256 byte values plus PAD/BOS/EOS/UNK (260 classes).
- Optional follow-up: `bpe-2048` as an intermediate compression control.

Every variant starts from an independent random initialization. No pretrained weights or checkpoint continuation are allowed.

## 3. First-pass controls

- Same source documents and deterministic train/validation split.
- Same full traversal of the raw training partition for each epoch.
- Same 12-layer, d_model=128, 4-head / 2-KV-head, d_ff=352 model profile.
- Same optimizer, learning rate, warmup, batch size, seed and token context length (default 256).
- Same tokenizer-fit byte sample and seed for BPE variants.

**Important fairness limitation:** equal token context length is not equal raw-byte context. A 256-byte context and a 256-BPE-token context cover different amounts of text. Byte segmentation also creates more training blocks and optimizer steps. This first pass therefore matches raw corpus exposure and model/optimizer settings, but is explicitly **not FLOP-matched, not optimizer-step-matched, and not equal-context**. These differences are measured and reported rather than hidden.

## 4. Required measurements

For each variant:

- Raw train and validation UTF-8 byte counts; document counts and corpus fingerprint.
- Target token count, optimizer steps, blocks, bytes per target token.
- Training wall time including tokenizer fitting/setup, raw bytes/sec, peak RSS.
- Total model parameter count and tokenizer vocabulary size.
- Mean/median/p95 UTF-8 bytes covered by each 256-token training and validation block.
- Validation NLL normalized as bits per UTF-8 byte (BPB), overall and by source-document language; terminal EOS loss is excluded from content BPB.
- Training loss by epoch, strictly labelled as optimization diagnostics rather than semantic ability.
- Checkpoint, config, source run ID, commit SHA and JSON report retained as a cloud artifact.

The current runner does not claim FLOPs. A subsequent compute-matched phase must profile actual forward/backward FLOPs or use a reproducible measured-compute proxy before making efficiency claims.

## 5. Generation audit

`scripts/evaluate_native_pretrain_generation.py` now restores either BPE or ByteTokenizer from checkpoint metadata. For generated continuations it:

- reconstructs the underlying raw bytes;
- decodes with strict UTF-8;
- preserves raw hex, byte length and invalid-sequence location;
- distinguishes a trailing incomplete code point from an interior invalid sequence;
- emits byte-level repetition metrics alongside tokenizer-token metrics;
- uses an explicit invalid-output marker instead of silently replacing malformed bytes.

Generation token budgets are not yet byte-matched across BPE and byte variants. Human blind review and generation-length-normalized comparison must therefore remain separate from BPB and must not be treated as an equal-context generation test.

## 6. Execution

- Runner: `scripts/run_byte_bpe_baseline.py`
- Manual cloud workflow: `.github/workflows/native-byte-bpe-baseline.yml`
- Default variants: `bpe-4096,byte`
- Default budget: one full epoch on the pinned pilot corpus.
- Artifact name: `adgi-byte-bpe-baseline-{run_id}`

This workflow is intentionally manual because a 12-layer byte model may create substantially more blocks and compute than the BPE run. Do not launch multiple variants concurrently on the same runner.

## 7. Interpretation gates

1. If the corpus fingerprints or raw-byte exposure differ, reject the comparison.
2. Report BPB by language; do not let aggregate English-heavy BPB hide Chinese regression.
3. Lower BPB is better predictive coding on this held-out partition, but does not by itself prove readable generation or instruction-following.
4. A smaller byte vocabulary or embedding table is not an overall efficiency win unless the increased sequence/optimizer cost is included.
5. No B2 fixed patches until the B1 comparison has reproducible logs and artifacts. No B3 dynamic patches until B2 isolates the value of local composition.
6. No production switch, merge or deployment without separate authorization.

## 8. Current implementation status

- ByteTokenizer fresh-training CLI, metadata restore and strict byte audit are implemented.
- Byte-aware generation evaluator and BPE/byte BPB evaluator are implemented.
- Cloud contract tests cover both tokenizer restore paths and byte-normalized evaluation.
- Real-corpus workflow has been authored but not yet dispatched; therefore there are no BPE-vs-byte language-model results yet.
