# BAPL marginal serialized-cost protocol (2026-12-31)

## Frozen comparison objective

For a fixed set of training documents and a candidate phrase dictionary (D), compare:

`total_cost(D) = token_stream_bytes(D) + canonical_metadata_bytes(D)`

This is a deterministic research comparison format, not a claim about a future checkpoint container. If the deployed storage format changes, measure and report it separately.

### Token stream serialization

- Encode each document with the candidate `BoundaryAwarePhraseTokenizer` using its actual longest-match encoder.
- Exclude BOS/EOS and padding; compare text payload only.
- Serialize each token ID as an unsigned 64-bit integer occupying exactly eight bytes in the comparison stream. Reject negative IDs and IDs greater than or equal to 2^64.
- The stream byte cost is exactly eight times the number of encoded token IDs over all documents.
- This captures actual phrase IDs, including their exact ID count, and correctly handles phrases containing already-selected phrases or overlapping longest-match alternatives.

### Canonical metadata serialization

- Use the exact `tokenizer.to_metadata()` object.
- Serialize with Python JSON `sort_keys=True, separators=(",", ":")`, `ensure_ascii=False`, then UTF-8 encode the resulting string.
- Include all current fields: tokenizer/schema/segmentation identifiers, vocabulary size, phrase hex entries, parent fingerprint, lineage fingerprints, and content fingerprint.
- Metadata cost is the exact resulting UTF-8 byte length, not a phrase-byte estimate or fixed allowance.

### Greedy marginal decision

At each round, let (D) be the current ordered phrase list. Compute current cost once. For each repeated candidate (p), construct the candidate dictionary (D' = D mathbin{+!!+} [p]), then compute the full corpus token-stream and canonical metadata cost under (D'). Select the candidate with the greatest strictly positive reduction:

`gain(p) = total_cost(D) - total_cost(D')`

Tie-break by phrase bytes in ascending lexicographic order. If no candidate has positive gain, stop. After selection, replace its non-overlapping occurrences in the mining sequences and repeat. The final phrase IDs therefore follow greedy selection order and remain append-only.

The existing deterministic `max_mining_work` budget also accounts for the additional document-byte/token work used during exact cost evaluation. Exceeding the budget fails closed rather than silently skipping candidates.

## Tests required

- Fixed-width uint64 stream sizing and rejection of out-of-range IDs.
- Exact metadata byte count and exact token stream count for multi-byte Unicode.
- Counterexample where the previous `nonoverlap * (len(phrase)-1) - (len(phrase)+8)` heuristic is positive but actual total serialized cost does not improve.
- Multi-round candidate scoring where later phrases can contain previously selected phrase entries; scoring must use actual full-document longest-match encoding, not byte-length arithmetic.
- Determinism and exact round-trip behavior remain required.

## Scope and limitations

This protocol currently defines the initial training-snapshot comparison used by `train()`. Extension-time scoring with pre-existing parent dictionaries/lineage must be checked against the complete resulting snapshot before claiming the same objective for `extend()`. The objective is corpus-plus-metadata cost, not model quality, inference speed, or full checkpoint size. It must not be used to claim BAPL superiority without a held-out comparison against Byte-BPE at matched constraints.

No OASST1 fitting, held-out comparison, model training, sampler modification, or model-weight update is authorized by this protocol. Production eligibility remains `NOT_APPROVED`.
