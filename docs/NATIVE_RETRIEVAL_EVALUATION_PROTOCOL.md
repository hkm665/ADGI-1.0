# Native Retrieval Evaluation Protocol

> **Status:** evaluation protocol only. Do not claim BM25/dense/hybrid retrieval quality until a sealed held-out query set has been evaluated and the exact corpus, checkpoint and relevance-label fingerprints are recorded.

This protocol compares BM25, Native dense retrieval and hybrid RRF on the same
held-out query set. Relevance labels must be sealed from the providers and must
not be used for training, tuning, or query construction.

## Metrics

For each provider, report macro-averaged Recall@k, Precision@k, MRR, binary
nDCG@k and HitRate@k, plus per-case ranked IDs. The evaluator passes only the
query, domain, knowledge kind, entities, caller-trusted scope and result limit
to a provider. Gold record IDs remain inside the evaluator.

## Required experimental controls

- Freeze the corpus snapshot, provider configuration, model checkpoint SHA,
  tokenizer metadata, ACL callback and evaluation query set before the run.
- Use identical cases and trusted scopes for BM25, dense and hybrid.
- Tune no hyperparameters on sealed-test labels. Use a separate development set.
- Record query-level results, not only aggregate averages; include empty-result
  cases and failures rather than silently dropping them.
- Recheck authorization in each provider. The benchmark does not bypass ACL.
- Report corpus size, relevant-document count, query/domain distribution and
  confidence intervals before making comparative claims.

## Interpretation boundary

This measures retrieval ranking only. It does not measure whether the Native
Transformer understands evidence, follows instructions, cites sources, resolves
contradictions, abstains correctly, or improves final answers. Those require a
separate answer-level benchmark with controlled evidence/no-evidence and
contradictory-evidence arms, scored against independently authored claims.
