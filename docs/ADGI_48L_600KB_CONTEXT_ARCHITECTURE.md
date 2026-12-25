# ADGI canonical 48-layer base model and 600 KiB context

> **Status: superseded historical proposal (2026-12-25).** The 48-layer canonical base and 600 KiB acceptance target below are not the current natural-language bootstrap specification. The active bootstrap baseline is 12 Transformer layers; 16 layers are a comparison profile and 48 layers remain a later expansion direction. 600 KiB is only a rough context-capacity reference, not a pretraining-corpus target or minimum. Preserve this document as historical design evidence, not as the current training contract.


**Historical status:** superseded 48-layer architecture proposal with an executable profile contract. It is not the current natural-language bootstrap baseline. This document does not claim that a 600 KiB full-scale optimizer run has passed.

## Architecture decision

- Historical proposal in this document: **48 Transformer blocks**; not the current canonical base.
- 80-layer profile: optional research comparison only; not the default and not a release acceptance target.
- Generic small configurations remain available for fast unit tests and development.
- The 48-layer profile uses the existing Native Transformer implementation: pre-normalized residual blocks, RoPE, grouped-query attention and SwiGLU by default. MoE remains opt-in.
- The 48-layer profile is created by `NativeTransformerConfig.adgi_48l_profile()`.

## Context contract

600 KiB means a supported UTF-8 request payload of at least 614,400 bytes, not a 614,400-token dense attention window.

The request path must:
1. Preserve and verify the complete original byte payload.
2. Tokenize the complete reconstructed source according to the selected tokenizer.
3. Split tokens into contiguous, non-overlapping chunks without omission or duplication.
4. Run every valid token chunk through the same complete 48-layer Transformer stack.
5. Fuse chunk representations using the selected full-context mechanism.
6. Keep exact source spans available for evidence recovery; latent compression is not lossless.

The active per-pass sequence window is bounded by `max_seq_len`; the canonical profile starts with 4,096 positions per chunk and a one-million-position RoPE capacity. This is not permission to truncate the source.

## Memory and compute controls

The 600 KiB workload must use:
- activation/gradient checkpointing across Transformer layers;
- streaming TBPTT with a bounded gradient horizon;
- bounded chunk batch size;
- optimizer zeroing and stepping at documented document/window boundaries;
- explicit host and accelerator memory telemetry;
- checkpoint save, fresh-process reconstruction, exact trainer/optimizer restoration and identity validation.

Chunking only bounds the active attention window. It does not eliminate the cost of processing every token through all 48 layers. If the hardware cannot complete the requested workload, fail explicitly and report the resource boundary; never silently skip chunks or layers.

## Required acceptance evidence

A 48-layer unit contract must prove:
- exactly 48 real Transformer blocks are instantiated;
- forward loss is finite;
- backward produces finite, non-zero gradients in every one of the 48 blocks.

The full 600 KiB acceptance is a separate gate and must additionally report:
- exact source bytes and digest;
- tokenizer identity and actual token count;
- chunk count and exactly-once token coverage;
- all-layer gradient coverage;
- optimizer steps and learning-rate schedule;
- peak RAM/VRAM, throughput and wall time;
- checkpoint round-trip in fresh objects/process;
- held-out long-range dependency and exact-detail evaluation.

Passing the small 48-layer unit test does not imply passing the 600 KiB resource gate.

## Release rule

The alpha.89 candidate referenced here used the 48-layer profile as its proposed base. That historical decision is superseded by the 12-layer natural-language bootstrap baseline. Do not promote the 80-layer experiment to the default. The 600 KiB context reference is not a pretraining-corpus target or minimum.
