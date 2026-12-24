# Dialogue SFT base-checkpoint handoff

The dialogue SFT entry point now requires an explicit initialization regime.

## Random initialization

Use this only for controlled cold-start diagnostics. The resulting report records
`initialization: random_from_scratch`; its loss curve is not evidence that a
pretrained language model has been acquired.

```bash
python scripts/train_native_dialogue_sft.py \
  --initialization random_from_scratch \
  --train-jsonl train.jsonl \
  --validation-jsonl validation.jsonl \
  --output sft.pt \
  --report report.json
```

## Inherit a frozen base checkpoint

```bash
python scripts/train_native_dialogue_sft.py \
  --initialization base_checkpoint \
  --base-checkpoint approved-base.pt \
  --train-jsonl train.jsonl \
  --validation-jsonl validation.jsonl \
  --output sft.pt \
  --report report.json
```

Base initialization is fail-closed. The loader requires an ADGI checkpoint
schema, a valid frozen architecture/tokenizer fingerprint, consistent model
and tokenizer vocabulary sizes, and exact saved tokenizer metadata. It uses
restricted `weights_only` deserialization. The original optimizer state is
not restored; SFT creates a fresh optimizer.

The inherited model configuration and tokenizer are reused exactly. CLI
architecture overrides are accepted only when they match the checkpoint.
The SFT checkpoint preserves the base fingerprint while recording the new
SFT corpus lineage separately. The report records the parent checkpoint
SHA-256 and the initialization regime.

A successful load or falling validation loss is only engineering evidence.
Generated held-out multi-turn responses still require independent quality
review before any conversational capability claim.
