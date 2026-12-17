# Single-document fit and held-out transfer experiment

## Question

Before changing Transformer depth, width, recurrence or MoE, measure two distinct
outcomes:

1. Can the current causal chunk trainer optimize one complete, ordered long document
   while carrying bounded memory across chunk boundaries?
2. Does any improvement transfer to a different same-size document that is never
   used for gradient updates?

Do not collapse these into one pass/fail number.

## Data contract

- Training document: exactly 614,400 valid UTF-8 bytes; record immutable SHA-256.
- Held-out document: exactly 614,400 valid UTF-8 bytes, different SHA-256, same broad
  domain and comparable difficulty. It is never used for training, tokenizer fitting,
  tuning, early stopping or prompt selection.
- Use an already frozen, provenance-qualified tokenizer artifact. Do not fit or modify
  the tokenizer on either document.
- Record actual token counts, tokenizer artifact SHA, chunk count and bytes/token.
  A byte tokenizer yields about 600K ordinary tokens; BPE may yield substantially
  fewer. Never assume one byte equals one token.
- Record source hashes, not document contents.

## Model and training contract

- Canonical candidate: existing 48-layer ADGI profile, not 80 layers.
- Active chunk size: 4,096 tokens.
- Process the full token stream in order. Chunk boundaries preserve the global
  next-token shift; every target must be scored exactly once.
- Carry request-local memory from each chunk to the next. Reset memory between
  documents; never leak training state into held-out evaluation.
- Use LongContextCausalTrainer.backward_document with windowed TBPTT. Default
  gradient horizon is one chunk: recurrent values carry forward, gradient history
  is bounded, and one optimizer update occurs after each complete document pass.
- Report parameter count, memory state shape/number of floats, memory writes, chunk
  count, backward windows, hardware/device, CPU thread count and elapsed time.

## Required measurements

For both train and held-out documents, before training and after every epoch:
- next-token loss in nats/token;
- perplexity;
- bits per source byte (cross-tokenizer comparison metric);
- target token count and exactly-once coverage;
- chunk count and memory update count.

Record optimizer settings, seed, model config, tokenizer SHA, document SHA values,
software revision and elapsed wall time.

## Interpretation rules

- Falling train loss proves optimization on this sample, not reusable knowledge.
- Low train loss with unchanged/high held-out loss indicates memorization or domain
  mismatch; it does not prove the architecture is defective.
- Held-out improvement over its own initial baseline is useful transfer evidence,
  but one held-out document is too small to establish generalization.
- Compare nats/token only under the same tokenizer. Always report bits/source byte:
  tokenization changes the numerical loss scale.
- Do not use loss < 1 as a universal architecture gate. Natural-language byte-level
  entropy can remain above 1 nat/token even for a capable model.
- If train loss does not fall, first verify gradient flow, target coverage, learning
  rate, optimizer updates, train/eval mode, token IDs, loss normalization, and memory
  reset/continuity. Only then treat it as architecture evidence.
- This is a diagnostic/falsification experiment, not a replacement for multi-document
  pretraining, held-out domain suites or the separate 600 KiB runtime acceptance.

## Reproduction

    python scripts/run_single_document_fit_transfer.py \
      --train-document /data/train-600k.txt \
      --heldout-document /data/heldout-600k.txt \
      --tokenizer-artifact /data/frozen-tokenizer.json \
      --profile adgi_48l --chunk-size 4096 \
      --epochs 10 --gradient-horizon-chunks 4 \
      --device cpu --output artifacts/single-document-fit-transfer.json

Start with profile smoke and tiny test fixtures to verify the harness. Smoke results
are not architecture evidence. A 48-layer CPU run may take substantially longer
than one or two hours; measure wall time instead of promising a duration.


## Existing pretraining-path audit (important distinction)

The current native text path has two different behaviors:
- `TokenBlockDataset` splits each document into overlapping token blocks with a one-token overlap. A document shorter than the configured maximum sequence length produces a shorter effective sample; it is not automatically concatenated with another document into one causal stream.
- Optional `PackedTokenBlockDataset` greedily places independent segments in one physical row, but assigns distinct segment IDs, resets position IDs and masks the first target of each segment. This prevents cross-document attention/next-token leakage. It improves padding utilization; it does not train a persistent memory state across documents or make multiple short documents one continuous semantic stream.

Therefore, the claim that current training never learns long-range cross-chunk continuity is plausible for the ordinary native-pretraining path, but it must be stated precisely: the code does preserve next-token overlap for blocks of a long document; it does not, by itself, prove learned recurrent memory transfer across 150 chunks. The new experiment explicitly exercises the separate LongContextCausalTrainer path to test that capability.


The harness accepts --expected-bytes for the smoke profile only, allowing tiny
fixtures to verify the code path. Canonical 48-layer runs reject any value other
than 614,400 bytes. The default truncated gradient horizon is four chunks: this
allows a bounded amount of cross-chunk gradient credit while retaining the
request-local recurrent memory across the entire document. It is not full BPTT
through all 150 chunks.
