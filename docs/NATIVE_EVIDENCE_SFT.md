# Native evidence-conditioned answer SFT

This stage trains ADGI's own decoder-only Transformer to produce natural-language answers from an explicit evidence context prefix. It is distinct from retrieval ranking, semantic-frame SFT, and ordinary next-token pretraining.

## JSONL contract

Each row requires:
- unique `id` and scenario-family `group_id`;
- `question`, ISO-8601 timezone-aware `as_of`, `evidence` array (empty is allowed), and reviewed `target_answer`;
- a `review` object with `training_authorized=true`, approved license, expert review, passed independent verification, and non-empty reviewer/license/verification references;
- every evidence record has a source reference, domain, verification status, and separately approved license reference.

The loader rejects missing approval, unknown evidence fields, duplicate evidence IDs, invalid timestamps, and contradicted evidence. Candidate/unverified evidence remains visibly candidate in the context prefix. Training authorization is a data-governance gate; it does not turn evidence into truth.

## Leakage-resistant split

The split groups together scenario family IDs, normalized duplicate questions, evidence record IDs and identical evidence content hashes. A shared document or repeated question cannot appear on both sides under different declared family names. At least two independent components are required.

## Training semantics

- The question/instruction and target answer form the causal text sequence.
- Only target answer tokens contribute to loss; prompt tokens are masked.
- Evidence is encoded separately through ADGI's existing evidence cognitive-context channel and supplied as `context_input_ids`, `context_type_ids`, and `context_attention_mask`. An explicit untrusted no-evidence sentinel is used when the evidence list is empty; it is not treated as a factual source.
- Evidence context tokens are not language-model targets.
- The total of text prompt, answer target, and evidence context must fit the checkpoint's sequence window; the loader refuses silent truncation.
- The intended training entrypoint requires a pretrained Native checkpoint and preserves its tokenizer. Random-initialized training is not offered as a capability path.

A falling SFT loss is not evidence of answer quality. Use a held-out, human-reviewed set and the same checkpoint in parameter-only, evidence-conditioned, no-evidence, and conflicting-evidence arms. Report exact checkpoint/data/tokenizer digests, raw generations, independent claim extraction, unsupported claims, abstention and conflict metrics. Synthetic smoke examples prove only pipeline mechanics.

## Training entrypoint

The guarded CLI is:

```bash
python scripts/train_native_evidence_sft.py \\
  --data ./reviewed-evidence-answers.jsonl \\
  --pretrained ./artifacts/adgi-native-pretrained.pt \\
  --output ./artifacts/adgi-evidence-answer-sft.pt \\
  --epochs 3 --batch-size 4
```

The command requires an existing Native checkpoint, restores its exact tokenizer, binds the output metadata to the source checkpoint SHA-256 and dataset SHA-256, keeps the source checkpoint unchanged, and trains with the existing AdamW/checkpoint lifecycle. It also evaluates the disjoint validation partition. The CLI smoke test performs a real optimizer step on a tiny test checkpoint; it is not a quality result.

## Current boundary

This module establishes a guarded evidence-conditioned answer SFT dataset and optimizer path. It does not create a large licensed corpus, automatically verify sources, prove model improvement, or replace independent human adjudication.
