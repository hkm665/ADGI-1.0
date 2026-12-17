# Single-document fit and held-out transfer diagnostic

## Purpose

This is a controlled diagnostic for the existing 48-layer model and long-context causal chunk trainer. It asks whether the current training path can optimize a known training stream and whether improvement transfers to a separate held-out stream.

This is NOT a requirement that pretraining samples be 600 KiB, and it is not a substitute for multi-document pretraining, corpus-scale evaluation or the separate long-context conversation-runtime acceptance test.

## Data contract

- Training and held-out documents may have different, ordinary corpus-appropriate lengths. There is no fixed 614,400-byte requirement.
- Choose samples based on the training objective, quality, domain and token budget. Record UTF-8 byte counts and actual token counts produced by the frozen tokenizer. Token count, not raw byte count, governs model sequence/chunk sizing.
- Use distinct source documents with immutable SHA-256 values. Held-out data must not be used for gradient updates, tokenizer fitting, tuning, early stopping or prompt selection.
- Use a frozen, provenance-qualified tokenizer artifact. Never fit or modify the tokenizer on these evaluation documents.
- --expected-bytes is an optional input-integrity assertion for controlled fixtures. It is not a canonical training size and should normally be omitted.
- Record source hashes and sizes, not document contents.

## Model and training contract

- Canonical diagnostic profile: existing 48-layer ADGI base model, not 80 layers.
- Default active chunk size: 4,096 tokens. Change it only with an explicit experiment rationale and record the selected value.
- Process each document's token stream in order. Chunk boundaries preserve the global next-token shift; every target must be scored exactly once.
- Carry request-local memory from each chunk to the next. Reset memory between documents; never leak training state into held-out evaluation.
- Use LongContextCausalTrainer.backward_document with windowed TBPTT. Default gradient horizon is four chunks: recurrent values carry forward through the stream, while gradient history is bounded to adjacent four-chunk windows. The optimizer updates after each complete training-document pass.
- Only the training document receives gradients. Held-out evaluation runs without gradients before training and after each epoch.
- Report actual token counts, chunk count, memory state shape/number of floats, memory writes, backward windows, base/trainer parameter counts, hardware, software versions and elapsed time.

## Required measurements

For both train and held-out documents, before training and after every epoch:
- next-token loss in nats/token;
- perplexity;
- bits per source byte (supplementary when comparing tokenizers, with tokenizer identity recorded);
- target token count and exactly-once coverage;
- chunk count and memory update count.

Also record optimizer settings, seed, model config, tokenizer SHA, document SHA values, software revision and elapsed wall time.

## Interpretation rules

- Falling train loss proves optimization on this sample, not reusable knowledge.
- Low train loss with unchanged/high held-out loss indicates memorization or domain mismatch; it does not by itself prove the architecture is defective.
- Held-out improvement over its own initial baseline is useful transfer evidence, but one held-out document cannot establish broad generalization.
- Compare nats/token only under the same tokenizer. Report bits/source byte as supplementary normalization; it does not erase domain or corpus differences.
- Do not use loss < 1 as a universal architecture gate. Natural-language byte-level entropy can remain above 1 nat/token even for a capable model.
- If train loss does not fall, first verify gradient flow, target coverage, optimizer updates, train/eval mode, token IDs, loss normalization, and memory reset/continuity. Only then treat it as architecture evidence.
- This diagnostic is not a 600 KiB runtime test. Runtime acceptance separately verifies large conversation input preservation, tokenization, bounded-window processing through the canonical 48 layers, cross-window memory and evidence reconstruction. A runtime context limit does not impose a same-sized pretraining-sample requirement.

## Reproduction

Use ordinary representative samples appropriate to the corpus and training budget:

    python scripts/run_single_document_fit_transfer.py \
      --train-document /data/train-sample.txt \
      --heldout-document /data/heldout-sample.txt \
      --tokenizer-artifact /data/frozen-tokenizer.json \
      --profile adgi_48l --chunk-size 4096 \
      --epochs 10 --gradient-horizon-chunks 4 \
      --device cpu --output artifacts/single-document-fit-transfer.json

Start with profile smoke and tiny test fixtures to verify the harness. Smoke results are code-path evidence only, not architecture or model-quality evidence. A 48-layer CPU run may take substantially longer than one or two hours; measure wall time instead of promising a duration.

## Relationship to actual pretraining

This one-document diagnostic isolates fit and first-order transfer. Real pretraining must use a diverse, deduplicated and provenance-audited corpus with leakage-safe train/validation/test splits. Samples should be constructed using the actual tokenizer and bounded token sequence lengths; use length bucketing and boundary-safe packing where appropriate. Preserve document/segment boundaries and prevent next-token targets from crossing unrelated sample boundaries. Evaluate held-out loss, bits per byte, domain coverage, memorization and downstream capabilities over a broad suite. Corpus volume is measured in effective unique tokens and quality-qualified documents, not a byte-size quota per sample.
