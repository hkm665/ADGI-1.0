# HCCP-1 — Conservative Semantic Context Pruning

## Objective

Prepare a 600 KiB request context for downstream Transformer computation by
removing only demonstrably redundant or explicitly superseded material. This
stage is not abstractive summarization and must not invent facts.

## First-pass operations

1. Normalize Unicode and whitespace for comparison.
2. Collapse exact duplicate text only when it belongs to the same non-empty claim scope and record kind. Without a claim key, identical wording is not enough to prove identity.
3. Apply correction/supersession only when a later record explicitly names the
   earlier record ID and retains the same non-empty claim key; reject cycles.
4. Keep record kinds distinct during deduplication (a correction is not a fact).
5. Preserve every source record in a lineage manifest, including duplicate and
   superseded records.
6. Optional token-budget selection requires the real tokenizer's counter.
   Facts, constraints, decisions, corrections, instructions, prohibitions,
   permissions, open questions, user preferences, goals, temporal constraints,
   and unclassified records are protected. If
   protected evidence cannot fit, fail closed rather than silently deleting it.

## Explicit non-goals

- Do not infer correction merely from recency or contradictory wording.
- Do not merge two semantically similar but non-identical statements.
- Do not summarize or paraphrase source evidence in this first implementation.
- Do not claim a token reduction percentage without measuring the actual
  tokenizer on a representative corpus.
- Do not confuse byte offsets with token positions. Source spans must be
  supplied by the ingestion/tokenizer provenance layer.

## Record contract

Required: `id`, `text`.
Optional: `kind`, `claim_key`, `supersedes`, `importance`, `protected`,
`source`, and additional provenance metadata.

## Acceptance

- Exact duplicates collapse deterministically.
- Unmarked contradictions remain side-by-side.
- Explicit corrections supersede only named same-claim records.
- Full lineage is retained.
- Budget selection never silently drops protected or unclassified records.
- The module is tested independently before wiring into the 600 KiB model path.

## Integration gate

This module is a candidate preprocessing stage. It must not be inserted into
production model serving until its outputs are compared against a frozen
long-context evaluation set, including correction scope, negation, temporal
updates, repeated-but-distinct evidence, and adversarial false-correction cases.
