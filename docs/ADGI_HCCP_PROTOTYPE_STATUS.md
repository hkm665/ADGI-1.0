# ADGI HCCP Prototype Status

HCCP research RFC: docs/ADGI_HIERARCHICAL_COGNITIVE_COMPRESSION_PRETRAINING.md.

## HCCP-0 reference module

Added FixedBlockSequenceCompressor as an opt-in, standalone pre-Transformer compressor. It supports:
- fixed contiguous compression ratios;
- partial final blocks and attention masks;
- exact ratio-1 identity;
- source-token-to-slot mapping and per-slot valid-token counts;
- optional half-open source byte-span aggregation;
- variance-preserving block-identity initialization;
- zeroed padding-only slots and gradient paths from valid source positions.

This is a correctness-first component only. It is not yet wired into ADGINativeTransformer.forward, the generic pretraining CLI, or the LCSI typed-record trainer. No training or quality claim is made.

## Next integration gate

HCCP-1 must connect this module to the native model using a teacher/control and compressed student path, with completion + reconstruction + aligned teacher-distillation objectives. The training construction must cover partial blocks exactly as encountered during autoregressive generation. Until then, the current full-resolution path remains the default and the reference.
