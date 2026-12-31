# ADGI native text pretraining

This is the text-data path for the existing native decoder-only Transformer. New runs train a deterministic UTF-8 byte-level BPE tokenizer from the training partition only and store its merge table in the checkpoint. Legacy byte-token checkpoints remain loadable. This does not claim general language understanding or production-scale pretraining.

## Input corpus

- A UTF-8 `.txt` or `.md` file is one document.
- A `.jsonl` file contains one JSON object per line, each with a non-empty string `text`; optional `id` values must be unique.
- A directory is traversed recursively in stable path order and accepts these extensions.
- At least two unique split groups are required. The loader preserves original document text, including meaningful leading/trailing whitespace and indentation; whitespace-only documents are rejected. Split grouping is separately normalized: exact normalized text duplicates and documents carrying the same complete cognitive-context bundle are assigned to the same partition. This prevents those direct overlaps crossing train/validation, but near-duplicate, partial-context and source-lineage leakage still require corpus-level deduplication.
- Only use text you have the right to process. The manifest stores a corpus fingerprint and counts, not raw source text.

## Run

Generic pretraining defaults to `--language-sampling none`, preserving the corpus's natural proportions. Pass `--language-sampling token_balanced` only when both Chinese and English target blocks exist; the example below explicitly opts into that bilingual mode. The default native pretraining depth is 12 Transformer layers. Smaller layer counts are reserved for isolated pipeline diagnostics; they are not the natural-language bootstrap acceptance baseline. The 16-layer profile is a comparison arm, while 48 layers remain a later expansion direction. The actual CLI bootstrap defaults are `d_model=128`, `layers=12`, `heads=4`, `kv_heads=2`, and `d_ff=352` (with `batch_size=8` and `max_seq_len=768`). These are the pretraining command defaults, not the `NativeTransformerConfig` library-constructor defaults (`d_model=256`, `n_heads=8`, `n_kv_heads=4`, `d_ff=704`). Tests or callers that instantiate the config directly must set the intended profile explicitly; do not assume the library defaults describe the CLI training baseline.

```bash
python -m adgi.native_pretrain \
  --data ./corpus \
  --output ./artifacts/adgi-native.pt \
  --epochs 3 \
  --batch-size 8 \
  --layers 12 \
  --max-seq-len 256 \
  --language-sampling token_balanced \
  --tokenizer-vocab-size "$TOKENIZER_VOCAB_SIZE" \
  --tokenizer-sample-bytes "$TOKENIZER_SAMPLE_BYTES" \
  --device cpu
```

Use `--resume ./artifacts/adgi-native.pt` to continue from an epoch-boundary checkpoint. Resume restores model and optimizer state, the saved Python/PyTorch runtime RNG state, and the stateful training DataLoader's shuffle-generator state. Mid-epoch snapshots and restarts are deliberately rejected. Same-environment epoch-boundary replay is covered by tests; bitwise identity across different hardware, drivers, or execution profiles is not guaranteed.

## Tokenizer corpus sampling

New tokenizer samples are selected across source documents by byte-proportional quotas, with deterministic UTF-8-safe spans. The sample builder does not allocate equal quotas to fixed language buckets. This is intended to preserve the source training partition's byte distribution rather than impose an artificial language mix. Corpus reports must still compare the realized sample against the full training partition by Unicode script, coarse language proxy, document length and source family; proportional byte sampling alone does not certify representativeness.

## Tokenizer capacity must be explicit

New training runs have no silent vocabulary-size or tokenizer-sample-size defaults. Pass `--tokenizer-vocab-size` and `--tokenizer-sample-bytes` explicitly after reviewing the corpus coverage report. Set `--tokenizer-sample-bytes 0` to use the entire training partition; a positive value requests a deterministic byte-proportional sample. The historical 512-token CLI default and 200,000-byte sample are not accepted as implicit settings or capability baselines. A 512-vocabulary run may be retained only as a legacy diagnostic control. Do not infer that 8K, 32K, 64K, or any other fixed size is sufficient before measuring the actual corpus and model-cost trade-offs. Resume runs reuse the tokenizer saved in the checkpoint and do not relearn it.

## Data semantics

Documents are split before tokenizer training using a deterministic seed. The BPE vocabulary is learned only from training documents (and training context text when enabled); validation documents never contribute merges. The checkpoint stores the tokenizer identity, vocabulary size and ordered merge table. Each document receives BOS/EOS tokens. Token blocks overlap by one token so the next-token transition at a block boundary is not dropped. Variable-length final blocks are right-padded; padded positions are excluded from both attention keys and the loss. Training and validation use separate document sets.

## Current limitations

- Byte-level UTF-8 remains the lossless base alphabet; BPE merges frequent byte sequences to reduce Chinese sequence length. Tokenizer training is sample-bounded and deterministic.
- The small end-to-end test proves that data reaches the model and updates weights; it does not establish useful language capability.
- There is no distributed training, mixed precision, or packed cross-document sequence training. The loader groups exact normalized duplicate text and complete shared-context bundles into the same split, but does not remove duplicate documents or perform corpus-wide near-duplicate detection. The pretraining CLI defaults to `--language-sampling none`, preserving the corpus distribution. Bilingual runs must explicitly pass `--language-sampling token_balanced`; that mode requires both Chinese and English target blocks. Monolingual corpora should keep `none`. Language labels are assigned from each target block's dominant CJK/Latin content; a block with no recognizable letters (for example, a short UTF-8 boundary fragment) falls back to its source document's dominant language. This is block-majority classification, not per-token language identification, so heavily mixed blocks remain an approximation. Chinese and English block weights are scaled inversely to their respective total next-token target counts so their expected target-token mass is equal; `other` keeps unit weight and therefore retains its natural token-mass proportion. Sampling is with replacement for a fixed number of block draws, so an epoch is not a guarantee that every source block is visited. The corpus manifest records the source block/token distribution, and each training epoch records realized sampled blocks, unique sampled blocks, and target tokens by language. The sampler uses the checkpointed DataLoader generator and its weighting contract is included in the resume fingerprint. RNG and shuffle-generator state are checkpointed at epoch boundaries; cross-platform bitwise replay is not promised.
- Evaluate on a held-out, human-authored language benchmark before making any claim about comprehension.


## Held-out generation evaluation

Run the generation evaluator against the same source corpus and the exact split settings used for training:

```bash
python scripts/evaluate_native_pretrain_generation.py \
  --checkpoint ./artifacts/adgi-native.pt \
  --data ./corpus \
  --output ./artifacts/native-generation-review.json \
  --samples 12 --validation-fraction 0.1 --seed 17 \
  --min-expected-continuation-tokens 32
```

The evaluator fails closed unless the source corpus fingerprint, split seed, and validation fraction match the checkpoint manifest. It selects only held-out documents with at least the requested reference continuation length and enforces minimum Chinese/English sample counts. By default, invalid UTF-8, forbidden PAD/BOS/UNK emissions, or empty greedy/sampled continuations fail the command after the complete review artifact has been written. Use `--allow-invalid-outputs` only for diagnostic collection when you explicitly want a successful exit despite those machine-validity failures. Repetition metrics are reported but have no invented pass threshold. The generated JSON is not an automatic capability score; inspect every prompt, reference, greedy continuation and sampled continuation before accepting language quality.

## Cognitive-context training

JSONL records may optionally contain a `context` array. Each item requires `channel`, `text`, and `source_ref`; `trust` defaults to `untrusted`. Allowed channels are `task`, `constraint`, `memory`, `evidence`, `expert_result`, and `review`. Trust is preserved as a label and is not upgraded by ingestion.

Enable this path with `--use-cognitive-context --max-context-tokens 256`. The context prefix is encoded through the existing `encode_cognitive_context` function and the existing model context-type embeddings. Context tokens are not language-model targets. Variable-length context prefixes are padded separately, and `context_attention_mask` prevents padded prefix positions from being used as attention keys. The model's configured sequence limit includes both text tokens and the context budget.

The corpus fingerprint includes context channel, text, source reference, and trust label. Resuming a checkpoint against changed text or context is rejected by the existing corpus identity check. The manifest records channel counts and corpus fingerprint, not source content. Complete shared-context bundles are also grouped during train/validation splitting so identical supplied context does not cross the split.

This is supervised conditioning on supplied context, not a proof of memory retrieval, factual verification, or independent reasoning. A `verified` label remains provenance metadata; ingestion does not verify its source.


## Semantic instruction fine-tuning

After text pretraining, use the grouped semantic-frame dataset and SFT trainer described in [NATIVE_SEMANTIC_SFT.md](NATIVE_SEMANTIC_SFT.md). The SFT command can load a pretrained checkpoint and its exact tokenizer with `--pretrained`. It masks prompt tokens and optimizes only semantic-frame completion tokens. Training and validation scenario groups are disjoint.
