# ADGI native text pretraining

This is the first end-to-end text-data path for the existing native decoder-only Transformer. It deliberately keeps the current ByteTokenizer and model architecture; it does not claim general language understanding or production-scale pretraining.

## Input corpus

- A UTF-8 `.txt` or `.md` file is one document.
- A `.jsonl` file contains one JSON object per line, each with a non-empty string `text`; optional `id` values must be unique.
- A directory is traversed recursively in stable path order and accepts these extensions.
- At least two documents are required so the train/validation split is document-level and leakage-resistant.
- Only use text you have the right to process. The manifest stores a corpus fingerprint and counts, not raw source text.

## Run

```bash
python -m adgi.native_pretrain \
  --data ./corpus \
  --output ./artifacts/adgi-native.pt \
  --epochs 3 \
  --batch-size 8 \
  --max-seq-len 256 \
  --device cpu
```

Use `--resume ./artifacts/adgi-native.pt` to continue from an epoch-boundary checkpoint. Resume restores model and optimizer state. It is not a bitwise-exact replay guarantee: data-loader shuffle/RNG state is not yet checkpointed.

## Data semantics

Documents are split before tokenization using a deterministic seed. Each document receives BOS/EOS tokens. Token blocks overlap by one token so the next-token transition at a block boundary is not dropped. Variable-length final blocks are right-padded; padded positions are excluded from both attention keys and the loss. Training and validation use separate document sets.

## Current limitations

- Byte-level UTF-8 tokenization is a correctness-first baseline, not an efficient Chinese vocabulary.
- The small end-to-end test proves that data reaches the model and updates weights; it does not establish useful language capability.
- There is no distributed training, mixed precision, packed cross-document sequence training, corpus deduplication, or exact RNG-state resume yet.
- Evaluate on a held-out, human-authored language benchmark before making any claim about comprehension.
