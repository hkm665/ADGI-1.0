# ADGI native text pretraining

This is the text-data path for the existing native decoder-only Transformer. New runs train a deterministic UTF-8 byte-level BPE tokenizer from the training partition only and store its merge table in the checkpoint. Legacy byte-token checkpoints remain loadable. This does not claim general language understanding or production-scale pretraining.

## Input corpus

- A UTF-8 `.txt` or `.md` file is one document.
- A `.jsonl` file contains one JSON object per line, each with a non-empty string `text`; optional `id` values must be unique.
- A directory is traversed recursively in stable path order and accepts these extensions.
- At least two unique normalized-content groups are required. Exact duplicates and case/whitespace-only variants are assigned to the same partition. This prevents a direct duplicate crossing train/validation, but near-duplicate and source-lineage leakage still require corpus-level deduplication.
- Only use text you have the right to process. The manifest stores a corpus fingerprint and counts, not raw source text.

## Run profiles

The CLI defaults to `--profile smoke` (4 layers, reduced dimensions). This default exists for short engineering checks only; it is not the ADGI 48-layer baseline and must never be reported as a canonical pretraining run.

For the canonical architecture, select the profile explicitly:

```bash
python -m adgi.native_pretrain \
  --data ./approved-corpus.jsonl \
  --output ./artifacts/adgi-48l.pt \
  --profile adgi_48l \
  --epochs 3 \
  --batch-size 8 \
  --device cuda \
  --require-provenance \\
  --require-rights-approval \\
  --approved-corpus-manifest ./corpus-rights-approval.json
```

This is a command template, not a claim that the supplied corpus or GPU capacity has been approved or benchmarked. Validate the actual corpus, sequence length, batch size, memory headroom, and hardware before starting a long run. The profile fixes the 48-layer architecture; sequence length defaults to 4096 unless explicitly overridden.

A deliberately small CPU smoke check must say so explicitly in its run record:

```bash
python -m adgi.native_pretrain --data ./smoke-corpus.jsonl --output ./artifacts/smoke.pt --profile smoke --device cpu
```

`--require-provenance` checks that each document has a non-unknown `license_status` and a non-empty `license_ref`. It is a metadata-completeness check, **not** a legal rights decision. For a strict training run, also pass `--require-rights-approval --approved-corpus-manifest ./corpus-rights-approval.json`. The manifest must use schema `adgi-corpus-rights-approval-v1` and explicitly record `approval_status: approved`, `training_rights_approved: true`, the exact loaded `corpus_fingerprint`, `approved_by`, `approval_ref`, timezone-qualified `approved_at`, non-empty `jurisdictions`, and `permitted_uses` containing `model_training`. The approval digest and corpus fingerprint are embedded in the training corpus manifest/checkpoint identity. License labels such as `cc_by` or `cc_by_nc` are never interpreted by code as permission; the named reviewer is responsible for a documented rights decision covering the actual terms and intended use. The gate is an auditable workflow control, not a substitute for legal review or independent verification of the reviewer.


Use `--resume ./artifacts/adgi-native.pt` to continue from an epoch-boundary checkpoint. A checkpoint with runtime state restores model and optimizer state plus Python, Torch CPU, and (when present) CUDA RNG streams. Legacy checkpoints without runtime RNG state remain loadable in permissive local-resume mode, but they do not provide RNG-exact continuation. The CLI performs corpus/provenance, tokenizer, and resume-identity checks before it seeds the process RNG or builds the model.

For durable, lease-fenced checkpoint storage and session-based resume, supply `--checkpoint-store`, `--session-id`, and `--lease-owner`. The first run creates a store-backed session; a later run with the same store and session resumes its committed head. Store resume is strict: it requires checkpoint RNG state, matching execution profile, and the saved epoch-boundary data-source state to validate against the current source. A changed corpus or incompatible sampler/runtime identity is rejected rather than silently continued. The store commits completed epochs; it does not promise mid-epoch replay.

## Data semantics

Documents are split before tokenizer training using a deterministic seed. The BPE vocabulary is learned only from training documents (and training context text when enabled); validation documents never contribute merges. The checkpoint stores the tokenizer identity, vocabulary size and ordered merge table. Each document receives BOS/EOS tokens. Token blocks overlap by one token so the next-token transition at a block boundary is not dropped. Variable-length final blocks are right-padded; padded positions are excluded from both attention keys and the loss. Training and validation use separate document sets.

## Current limitations

- Byte-level UTF-8 remains the lossless base alphabet; BPE merges frequent byte sequences to reduce Chinese sequence length. Tokenizer training is sample-bounded and deterministic.
- The small end-to-end test proves that data reaches the model and updates weights; it does not establish useful language capability.
- The current stateful loader supports epoch-boundary snapshots only. It rejects mid-epoch restore; it does not claim exact replay of in-flight workers or prefetched batches.
- There is no distributed training, mixed precision, or packed cross-document sequence training. Duplicate grouping is limited to the documented normalized-content rules; near-duplicate and source-lineage deduplication remain corpus-level responsibilities.
- RNG restoration is conditional on checkpoint contents in permissive local resume. Durable store resume requires RNG state and a compatible execution profile. This is not a cross-hardware bitwise-reproducibility guarantee.
- Evaluate on a held-out, human-authored language benchmark before making any claim about comprehension.

## Cognitive-context training

JSONL records may optionally contain a `context` array. Each item requires `channel`, `text`, and `source_ref`; `trust` defaults to `untrusted`. Allowed channels are `task`, `constraint`, `memory`, `evidence`, `expert_result`, and `review`. Trust is preserved as a label and is not upgraded by ingestion.

Enable this path with `--use-cognitive-context --max-context-tokens 256`. The context prefix is encoded through the existing `encode_cognitive_context` function and the existing model context-type embeddings. Context tokens are not language-model targets. Variable-length context prefixes are padded separately, and `context_attention_mask` prevents padded prefix positions from being used as attention keys. The model's configured sequence limit includes both text tokens and the context budget.

The corpus fingerprint includes context channel, text, source reference, and trust label. Resuming a checkpoint against changed text or context is rejected by the existing corpus identity check. The manifest records channel counts and corpus fingerprint, not source content.

This is supervised conditioning on supplied context, not a proof of memory retrieval, factual verification, or independent reasoning. A `verified` label remains provenance metadata; ingestion does not verify its source.

## Semantic instruction fine-tuning

After text pretraining, use the grouped semantic-frame dataset and SFT trainer described in [NATIVE_SEMANTIC_SFT.md](NATIVE_SEMANTIC_SFT.md). The SFT command can load a pretrained checkpoint and its exact tokenizer with `--pretrained`. It masks prompt tokens and optimizes only semantic-frame completion tokens. Training and validation scenario groups are disjoint.

## Base-corpus readiness gate

Before a canonical 48-layer run, audit the exact corpus with
`scripts/audit_base_pretraining_corpus.py`. The audit tokenizes only the
training partition with the same deterministic ADGI Byte-BPE sample policy,
then reports actual train/validation token counts, the 48-layer parameter
count, tokens per parameter, required-language token shares, distinct source
families, and content domains. It fails closed when any configured floor is
missed. The default screening target is 20 training tokens per parameter
(about 710 million tokens for the current ~35.5M-parameter 48-layer profile).
This is a compute-scaling heuristic, not a universal minimum or proof of
capability; held-out loss and generated text must still be evaluated.

The audit is deliberately separate from legal review. A passing scale report
does not approve a source. The native pretraining CLI must still receive and
validate the exact reviewer-supplied, per-document rights manifest. No source
is made training-eligible by its public availability or a license label alone.

The canonical workflow defaults to a registered self-hosted GPU runner
(labels: `self-hosted, linux, x64, gpu`). The GitHub-hosted CPU option is
only an engineering fallback. A 48-layer run is not considered a useful
base-pretraining run merely because a short CPU job completes.


## Tokenizer sample coverage

The native pretraining tokenizer is trained only from the training partition, but
its sample must represent that partition rather than the first files encountered.
The current sampler uses deterministic round-robin selection across language,
domain and source-ID buckets, then takes a stable byte-bounded window from each
selected document. Its default budget is 1 MB (configurable with
`--tokenizer-sample-bytes`). The exact sample budget and policy are included in
the corpus audit report. This bounded tokenizer-training sample is not a
substitute for exposing the model to the complete approved corpus during causal
pretraining.
