# ADGI boundary-safe document packing

## Purpose

The default document loader keeps documents in separate examples and pads each
batch. `--pack-documents` adds an opt-in length-efficiency path. It packs
independent document windows into one fixed-width row without making them one
causal sequence.

## Boundary contract

For every packed row the loader emits:

- `input_ids`: token IDs, padded to `max_seq_len`;
- `labels`: next-token labels, with the first token of every segment set to
  `-100` so no target is predicted from the previous segment;
- `attention_mask`: one for real tokens and zero for padding;
- `segment_ids`: a non-negative segment identity, or `-1` for padding;
- `position_ids`: positions reset to zero at each segment boundary.

The model receives explicit segment spans and groups equal-length segments into
micro-batches. It runs causal SDPA independently per segment group, rather than
materializing a dense block-diagonal T×T attention mask. Thus cross-document
attention pairs are not computed. `segment_ids` remain as an auditable boundary
map; `segment_offsets` are CPU metadata used to gather each contiguous span.
Padding queries are excluded from all segment spans. Position IDs reset per
segment, preserving the same RoPE coordinates as an independent example.

Long documents are split into windows with a one-token overlap. The first token
of each subsequent window is masked as a target; all other next-token targets
are counted exactly once. The overlap supplies the previous-token context for
the next window without duplicate target accounting.

## Explicit limitations

- Packing is opt-in; existing non-packed training remains unchanged.
- The initial implementation does not combine packing with cognitive-context
  prefix injection. The loader rejects that combination rather than silently
  dropping or misrouting context.
- Segment IDs cannot be used with KV cache or generation. They are training
  metadata for uncached packed batches only.
- The packer does not yet implement near-duplicate detection, deterministic
  mid-epoch sampler resume, or semantic quality improvements.
- Packing efficiency is measured as non-padding packed input tokens divided by
  allocated row capacity. Overlap tokens are included because they consume real
  compute; target coverage is measured separately by the masked labels.

## Acceptance tests

1. Packed attention logits for each segment match the same segment run alone.
2. Changing tokens in one segment does not change logits in another segment.
3. Every segment starts at position zero and its first label is ignored.
4. The number of active next-token targets equals the sum of
   `encoded_document_tokens - 1` across source documents.
5. The native training loop accepts and trains on the packed batch contract.
6. KV-cache use with segment IDs is rejected explicitly.
7. Segment-local attention matches standalone segment logits while computing
   only within-segment attention blocks.

A successful unit test establishes boundary isolation and training-path
compatibility; it does not establish improved held-out language capability.
