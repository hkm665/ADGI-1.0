# ADGI Fixed-Width Codec V1 — Prototype Contract

## Scope

This prototype maps original Unicode text spans directly to ADGI code strings.
It does not convert text to conventional tokenizer IDs. Each registered source
span maps to a unique one- or two-character ASCII code. Unregistered text is
preserved verbatim as UTF-8 fallback data.

The ASCII restriction is only a first implementation constraint so physical
payload bytes are measurable. It is not a decision that the final ADGI alphabet
must be ASCII.

## Container

All integer fields are unsigned and big-endian.

### File header

| Field | Size | Meaning |
|---|---:|---|
| magic | 4 bytes | ASCII `ADGI` |
| format_version | 1 byte | Currently 1 |
| dictionary_version_length | 2 bytes | UTF-8 byte length |
| segment_count | 4 bytes | Number of following segments |
| original_length | 8 bytes | Original UTF-8 byte length |
| original_sha256 | 32 bytes | SHA-256 of original UTF-8 bytes |
| dictionary_version | variable | UTF-8 version label |

### Segment header

| Field | Size | Meaning |
|---|---:|---|
| kind | 1 byte | 1 = ADGI codes; 2 = raw UTF-8 fallback |
| width | 1 byte | 1 or 2 for code segments; 0 for raw |
| unit_count | 4 bytes | Number of ADGI units; zero for raw |
| payload_length | 4 bytes | Number of following payload bytes |

For a code segment, payload length must equal width multiplied by unit count.
The payload contains adjacent fixed-width codes with no per-unit separators.
For a raw segment, payload is the exact UTF-8 byte span.

Consecutive segments of the same kind and code width are coalesced. The
decoder reads each segment by its explicit payload length and then slices code
payload at the declared fixed width. No prefix test or per-code delimiter is
used.

## Deterministic matching

At each source-text position, the encoder selects the longest registered
source span beginning at that position. If no registered span begins there,
the encoder preserves the maximal run up to the next registered match as raw
UTF-8 fallback. This is a deterministic prototype policy, not a claim that
longest-match is universally the best linguistic segmentation strategy.

## Reversibility and validation

The decoder rejects unsupported format versions, dictionary-version mismatch,
invalid widths, inconsistent payload dimensions, unknown codes, invalid UTF-8,
truncated segments, trailing bytes, original-length mismatch, and checksum
mismatch.

Dictionary codes must be unique and contain exactly one or two printable,
non-space ASCII characters. A code is not allowed to map to multiple source
strings.

## Versioning

The stream carries a dictionary version label. The caller supplies the
matching dictionary. Existing code-to-source mappings must never be reassigned
in later dictionary versions. New mappings are append-only.

## Explicit limitations

- The prototype does not yet embed the dictionary in the stream.
- It does not yet implement a trained or optimized code allocator.
- It does not claim that ASCII payloads always beat UTF-8 source text.
- The header and segment metadata are included in measured stream size.
- Model-native embedding and sequence-length benefits are outside this codec.
- The simple longest-match policy needs corpus-level evaluation and may later
  be replaced by a cost-aware segmentation optimizer while preserving the
  same container and reversibility guarantees.
