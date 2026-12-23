# ADGI 1.0-alpha.67 Release Report

## Research objective

Move from supervised flat-span recognition toward an explicitly testable structural-learning mechanism. This release adds one bounded experiment: induce reusable hierarchical chunks from raw token sequences without receiving span labels or parse trees, then test recombination on heldout sequences.

## Implemented

- `adgi/structural_grammar.py`: deterministic Re-Pair-style repeated-digram induction; binary rules; expansion cache; hierarchical chunk reconstruction; parent-child edge evaluation.
- Training reads only training row `id` and `tokens`. Holdout `gold_spans`/`gold_nodes` are not passed into the induction algorithm.
- Model validation checks binary rule shape, acyclic dependencies, expansion consistency, depth/expansion limits, and SHA-256 fingerprint integrity.
- Unified runtime capability: `unsupervised_repeated_subsequence_structural_discovery`.
- CLI: `structure-discover train` and `structure-discover parse`.
- Integrated workflow: `examples/workflows/alpha67_structural_discovery.json`.

## Controlled benchmark

Dataset: `examples/structural_discovery/alpha67_compositional_benchmark.json`.

- 24 training sequences, containing six reusable opaque-token chunks, each repeated in unique sentinel contexts.
- 26 heldout sequences recombine known chunks into unseen pairings.
- Gold hierarchy is heldout-only and includes parent-child links.
- The tokens are opaque symbols; no Chinese words, POS labels, or semantic categories are supplied.

Results:

| Metric | Result |
|---|---:|
| Induced binary rules | 18 |
| Heldout examples | 26 |
| Span + parent-edge precision | 1.0000 |
| Span + parent-edge recall | 1.0000 |
| Span + parent-edge F1 | 1.0000 |
| Exact hierarchical structure | 1.0000 |
| Zero-rule baseline F1 | 0.0000 |
| Training-order permutations | 20/20 stable |

Dataset SHA-256: `901a661730f92c0347bb70e93f33d5121c98e1707324b7c6b719f82da5c60a9c`.

## Interpretation and limitations

This result demonstrates that a compression-based learner can discover repeated surface chunks from unannotated token sequences and reuse those chunks in novel pairings while reconstructing the benchmark's expected nested spans. The benchmark is deliberately regular and small. It does not test arbitrary grammar induction, new constituent types, unknown lexical items, natural Chinese segmentation, semantic interpretation, discourse, or world grounding. The 100% score must not be presented as Chinese syntax or general intelligence.

The Re-Pair family is an established compression/grammar-induction approach; this release is an engineering application and controlled experiment, not a claim of a new general learning algorithm.

## Verification

The release validation matrix includes an independent case for this benchmark and 20 training-order permutations. Full unit tests, integration matrix, compile check, and clean-extraction retest are recorded in the release artifact after execution.

## Final release verification

- Unit tests: **531 passed, 0 failed**.
- Integrated validation: **36/36 passed, 0 failed**.
- `compileall`: passed for `adgi`, `tests`, and `scripts`.
- Unified runtime workflow: 1 task succeeded; structural evaluation returned F1 1.0 and exact structure 1.0 on the controlled benchmark.
- CLI training and parsing commands: executed successfully.
- Architecture audit: 69 Python modules; 65 statically runtime-reachable; 4 explicitly isolated historical/baseline modules; 0 unclassified unreachable modules; 37 modules define `main()`.
- Registered runtime capabilities: 44.
- Historical isolated modules remain `cognition_cli`, `demo`, `induce`, and `language_world_state`; this release does not claim their cleanup.
- Full suite was rerun from a cleanly extracted release archive before publication.
