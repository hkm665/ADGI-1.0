# Disk-backed causal token blocks

The native pretraining CLI accepts \`--token-cache-dir PATH\` for the standard
(unpacked, non-cognitive-context) causal-LM data path. It creates separate
content-addressed train and validation caches.

Each cache contains:
- \`tokens.i32\`: concatenated little-endian int32 token IDs;
- \`offsets.u64\`: little-endian uint64 (offset, length) pairs;
- \`manifest.json\`: corpus/tokenizer/sequence contract, dimensions, and SHA-256
  checksums.

The dataset memory-maps the two binary files with PyTorch and materializes only
the requested block as a batch tensor. A cache hit verifies the contract, file
sizes, and full-file checksums before use. A changed corpus fingerprint, tokenizer,
or sequence length creates a different cache. Incomplete temporary directories
are not treated as valid caches.

This is a bounded improvement, not yet a full large-corpus streaming solution:
source documents, rights checks, corpus fingerprints, and duplicate/split
structures are still built in memory. Cognitive-context and packed-token paths
continue to use their existing in-memory datasets; combining those modes with
\`--token-cache-dir\` fails closed rather than silently ignoring the option.
Do not infer 4GB feasibility from this change alone.
