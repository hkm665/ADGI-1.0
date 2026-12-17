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
  gradient horizon is four chunks: recurrent values carry forward across the full
  document, gradient history is bounded to adjacent four-chunk windows, and one
  optimizer update occurs after each complete document pass.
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


## Six-account causal audit before architectural changes

The following distinctions are mandatory when interpreting the proposed performance diagnosis:

1. **Corpus quantity and diversity.** 20 tokens/parameter (about 700M tokens for 35M parameters) is a useful compute-optimal scaling heuristic, not a hard minimum below which learning is impossible. Raw bytes are not tokens. At 3–4 bytes/token, 2 GB raw text is roughly 0.5–0.67B tokens before filtering/deduplication; actual tokenizer measurement is required. The current repository's MTC manifest is a 3M-record target, not a 3M collected corpus. It reports 74 authored scenarios, 32 source catalog entries and zero verified evaluation records. The 83.6 KB claim is not yet reconciled to a complete native-pretraining manifest, so do not call it the total training corpus without evidence.
2. **Effective sample length and continuity.** A 1.3 KB sample is shorter than a 4,096-token block under byte tokenization, but short samples can still teach local patterns. Native TokenBlockDataset keeps documents separate; optional packing combines independent segments only for padding efficiency and masks cross-segment prediction. Long documents are split into overlapping blocks. This path does not prove that learned memory is carried across chunks. The new experiment targets that separate gap.
3. **Parameter capacity.** 35M parameters are a substantial scale limitation relative to 124M GPT-2 small, but the ratio does not imply a categorical ceiling of grammar-only behavior. Data quality, diversity, optimization, tokenizer, objective, architecture and compute jointly determine what can be learned.
4. **Memory representation.** A count of 16,384 floating-point values cannot be compared directly with raw token count as if each float stores one token. Measure memory writes, retention horizon, retrieval recall/precision, evidence fidelity and cross-chunk transfer. Report actual memory tensor shapes and scalar counts.
5. **Engineering efficiency.** Low MFU or excessive kernel launches reduce tokens/second and therefore the amount of learning achievable under a fixed wall-clock/compute budget. They do not, by themselves, lower quality when token exposure and optimization are held constant. Require profiler evidence before accepting an MFU or kernel-launch claim.
6. **Tokenizer efficiency.** Byte-level tokenization guarantees reversible UTF-8 coverage but increases sequence length. The committed synthetic tokenizer baseline measured 2.337 bytes/token for ADGI byte-BPE at vocabulary 512 and 1.958 bytes/token for SentencePiece Unigram; those are synthetic-corpus results, not production guarantees. Benchmark the frozen production tokenizer by domain, exact offsets, bytes/token, throughput and downstream quality.

The right order is: verify corpus manifest and effective unique tokens; verify sample packing and cross-chunk training semantics; run the controlled fit/transfer diagnostic; then tune model scale, memory design and kernel efficiency. Do not treat 2 GB, 700M tokens, 3–4 bytes/token or MFU 20–30% as universal acceptance numbers without a measured target workload.


The default memory capacity is 64 slots, matching the current long-context runtime
benchmark default. For the canonical d_model=256 profile this is 16,384 scalar
latent values in a [batch, 64, 256] latent state; the report records the actual
shape and count. Base-model parameters and trainer-total parameters are reported
separately so auxiliary memory parameters are not misreported as Transformer size.
