# ADGI Native Transformer — executable architecture baseline

## Status and truth boundary

This change introduces an executable, randomly initialized decoder-only Transformer
architecture and numerical smoke tests. It is **not pretrained, not trained, and not
evidence of useful Chinese understanding**. No checkpoint or language-quality claim
is made. It gives ADGI an owned neural architecture instead of treating an external
chat API as its language engine.

## Implemented

- Deterministic UTF-8 byte tokenizer (reserved PAD/BOS/EOS/UNK); lossless but
  inefficient bootstrap tokenizer, not the final learned subword tokenizer.
- Multi-layer decoder-only Transformer.
- Grouped-query self-attention (GQA), causal masking and PyTorch SDPA.
- Rotary position embeddings (RoPE).
- Pre-norm residual blocks and RMSNorm.
- SwiGLU feed-forward network.
- Optional tied token embedding/output projection.
- Shifted next-token cross entropy, autograd and greedy generation.

## Tensor contract

For batch B, sequence T, model width D, query heads H, KV heads Hkv,
head width Dh=D/H and FFN width F:

1. Token IDs -> embedding X[B,T,D].
2. Q/K/V projections -> [B,H,T,Dh], [B,Hkv,T,Dh], [B,Hkv,T,Dh].
3. Apply RoPE to Q/K; repeat K/V across query-head groups.
4. Causal scaled dot-product attention; position t cannot observe positions >t.
5. X = X + GQA(RMSNorm(X)).
6. X = X + SwiGLU(RMSNorm(X)).
7. Final RMSNorm and vocabulary projection -> logits[B,T,V].
8. Shifted next-token cross entropy; labels -100 are ignored.

## Run

Install PyTorch, then run:

    python -m unittest tests.test_native_transformer -v

Tests cover tensor shapes, causal non-leakage, finite loss, gradient flow, bounded
plain and context-conditioned generation, combined context/text window limits, and Chinese UTF-8 round-trip. They do not validate convergence or language
skill.

## Mandatory gates before calling this an LLM

1. Compare attention/loss against independent references; test padding masks, mixed
   precision, deterministic seeds and checkpoint round-trip.
2. Build a learned, versioned subword tokenizer; report vocabulary coverage.
3. Build streaming/sharded corpus ingestion, deduplication, data provenance/licensing,
   train/validation/test isolation, optimizer schedule, gradient clipping, AMP,
   accumulation, checkpoint/resume and metrics.
4. Add parameter/FLOP/memory estimation and scale experiments. Select size only after
   accelerator memory and data volume are measured.
5. Add ADGI task/constraint/evidence/uncertainty objectives after base LM numerical
   stability; expose each loss separately for ablation.
6. Evaluate on human-reviewed held-out Chinese tasks with contamination controls,
   calibration, abstention and multi-turn tests.

Do not add attention heads or rename Transformer parts merely to look ADGI-specific.
ADGI differentiation must be demonstrated by measurable cognitive training objectives,
memory interfaces and task/evidence representations. Dense/MoE decisions require
ablation evidence.
