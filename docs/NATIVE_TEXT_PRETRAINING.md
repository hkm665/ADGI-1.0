# ADGI native text pretraining

This is the text-data path for the native decoder-only Transformer. The current bootstrap depth is 12 layers by default; explicit depth overrides remain available for diagnostics and controlled comparisons. New runs train a deterministic UTF-8 byte-level BPE tokenizer from the training partition only and store its merge table in the checkpoint. Legacy byte-token checkpoints remain loadable. This does not claim general language understanding or production-scale pretraining.

## Input corpus

- A UTF-8 `.txt` or `.md` file is one document.
- A `.jsonl` file contains one JSON object per line, each with a non-empty string `text`; optional `id` values must be unique.
- A directory is traversed recursively in stable path order and accepts these extensions.
- At least two independent split groups are required. Exact normalized text duplicates and documents sharing cognitive-context source references are kept in the same partition. Knowledge-candidate splits also keep shared source references together. Near-duplicate semantic leakage and broader source-lineage relationships still require corpus-level deduplication.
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

Use `--resume ./artifacts/adgi-native.pt` to continue from an epoch-boundary checkpoint. Resume restores model/optimizer state, runtime RNG state, and the stateful training DataLoader's CPU generator state after a completed epoch. Exact mid-epoch replay is deliberately unsupported. If `max_steps` interrupts an epoch, the current checkpoint may be stale; do not treat that partial epoch as committed.

## Data semantics

Documents are split before tokenizer training using a deterministic seed. Exact normalized text and shared context source references are grouped to prevent direct lineage leakage. The BPE vocabulary is learned only from training documents (and training context text when enabled); validation documents never contribute merges. The checkpoint stores the tokenizer identity, vocabulary size and ordered merge table. Each document receives BOS/EOS tokens. Token blocks overlap by one token so the next-token transition at a block boundary is not dropped. Variable-length final blocks are right-padded; padded positions are excluded from both attention keys and the loss. Training and validation use separate document sets.

## Current limitations

- Byte-level UTF-8 remains the lossless base alphabet; BPE merges frequent byte sequences to reduce Chinese sequence length. Tokenizer training is sample-bounded and deterministic.
- The small end-to-end test proves that data reaches the model and updates weights; it does not establish useful language capability.
- There is no distributed training, mixed precision, or packed cross-document sequence training in this bootstrap path. Near-duplicate semantic deduplication and exact mid-epoch resume are not implemented; the supported resume boundary is the end of a completed epoch.
- Evaluate on a held-out, human-authored language benchmark before making any claim about comprehension.


## Cognitive-context training

JSONL records may optionally contain a `context` array. Each item requires `channel`, `text`, and `source_ref`; `trust` defaults to `untrusted`. Allowed channels are `task`, `constraint`, `memory`, `evidence`, `expert_result`, and `review`. Trust is preserved as a label and is not upgraded by ingestion.

Enable this path with `--use-cognitive-context --max-context-tokens 256`. The context prefix is encoded through the existing `encode_cognitive_context` function and the existing model context-type embeddings. Context tokens are not language-model targets. Variable-length context prefixes are padded separately, and `context_attention_mask` prevents padded prefix positions from being used as attention keys. The model's configured sequence limit includes both text tokens and the context budget.

The corpus fingerprint includes context channel, text, source reference, and trust label. Resuming a checkpoint against changed text or context is rejected by the existing corpus identity check. The manifest records channel counts and corpus fingerprint, not source content.

This is supervised conditioning on supplied context, not a proof of memory retrieval, factual verification, or independent reasoning. A `verified` label remains provenance metadata; ingestion does not verify its source.


## Semantic instruction fine-tuning

After text pretraining, use the grouped semantic-frame dataset and SFT trainer described in [NATIVE_SEMANTIC_SFT.md](NATIVE_SEMANTIC_SFT.md). The SFT command can load a pretrained checkpoint and its exact tokenizer with `--pretrained`. It masks prompt tokens and optimizes only semantic-frame completion tokens. Training and validation scenario groups are disjoint.
