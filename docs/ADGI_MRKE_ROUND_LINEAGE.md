# ADGI Multi-Round Knowledge Extraction (MRKE) integration

## Round identity

Each round is pinned by schema `adgi-mrke-round-v1`, round ID/index/objective, source corpus ID and digest, policy version, and (for later rounds) the exact parent round ID, prior extraction reference, prior ledger digest and parent checkpoint SHA-256.

A later round is not an ordinary resume. The pretraining CLI requires an explicit `--round-manifest`, cognitive-context mode, a parent checkpoint, and explicit `--allow-multi-round-transition`. The checkpoint loader verifies that the child advances exactly one round, references the checkpoint's round ID, matches its exact file digest, and consumes the parent's output ledger digest. These checks occur before model or optimizer mutation.

## Source and evidence binding

JSONL records may declare `source_corpus_id`. Round source fingerprinting binds document IDs, exact source text digests, source identity and typed evidence references. Every round document must have:
- one consistent source-corpus ID;
- a candidate-trust task context matching the exact round ID/index/objective;
- at least one untrusted evidence context with a source reference.

For later rounds, the prior ledger must be candidate-trust memory, reference the declared extraction artifact, and carry a digest recomputed from its entries. A copied digest string alone is not accepted.

## Extraction ledger and stopping policy

`adgi.multi_round_extraction` supplies typed extraction rounds, evidence-status and ledger-state constraints, canonical ledger digests, cache identity, round conditioning context, and a policy for deciding whether to deepen, stop or request review. Transfer measurement is required by default; missing measurement does not count as success.

## Boundaries

This integration pins training lineage and source/evidence identity. It does not claim that a later round has extracted useful knowledge, that a checkpoint has improved semantic quality, or that a training version is production-approved. Each round still needs held-out evaluation and immutable package registration before any separately authorized promotion.
