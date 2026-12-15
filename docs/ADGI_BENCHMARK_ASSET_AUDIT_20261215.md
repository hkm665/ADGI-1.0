# ADGI Benchmark Asset Audit — 2026-12-15

## Purpose

Inventory existing benchmark assets before adding another benchmark or claiming language/model capability. This is a source-level audit of repository assets, not a model score report. Dataset presence, dataset size, and passing unit tests do not establish learned language competence.

## Existing assets and what they can establish

| Asset | Visible design / provenance | Appropriate use | Not evidence of |
|---|---|---|---|
| `examples/language_grounding_zh/alpha65_5000_dataset.json` | Programmatically generated Chinese construction/span data; 4,000 train + 1,000 holdout in the derived leak-free version; provenance explicitly says NOT human-annotated | Controlled span/construction experiments and pipeline checks | Natural corpus distribution, human agreement, open-domain Chinese understanding |
| `examples/language_grounding_zh/alpha66_5000_leakfree_dataset.json` | Derived split: 3,943 deduplicated train and 980 deduplicated holdout; 57 train duplicates and 20 duplicate/cross-split holdout texts removed; exact-text leakage reported as 0; fixed OOV IDs preserved | Leakage-aware construction transfer and controlled generalization | Independent human-annotated evaluation or real-world language competence |
| `examples/language_grounding_zh/syntax_transfer_benchmark.json` | Authored controlled annotations; six construction families; five examples per family, three train and two fixed holdout | Small, interpretable construction-transfer regression suite | Statistically reliable broad language benchmark |
| `examples/structural_discovery/alpha67_compositional_benchmark.json` | Deterministic synthetic opaque-token benchmark; six reusable chunks; 24 training rows and 26 unseen pairings in holdout | Compositional structure induction and leakage controls | Chinese semantics, lexical knowledge, or arbitrary grammar induction |
| `adgi/semantic_formation.py` + `tests/test_semantic_formation.py` | Small controlled opaque-token-to-fact intersection experiment with ambiguity and unseen-token handling | Transparent grounding/composition baseline | Learned neural semantics or generalization to natural language |
| `adgi/relational_semantics.py` | Three-role controlled induction over opaque tokens and paired event observations | Relational role induction experiments | General multi-role parsing |

## Benchmark tiers

Use separate labels so a result cannot silently move from a smoke test to a capability claim.

1. **T0 — Unit / contract tests:** schema, masking, checkpoint, routing, gradient, and safety invariants.
2. **T1 — Synthetic controlled experiments:** opaque-token grounding, chunk recombination, generated Chinese construction examples. These test a narrow algorithmic hypothesis.
3. **T2 — Authored controlled Chinese holdout:** small fixed construction families with explicit annotations. Useful for regression and targeted transfer.
4. **T3 — Human-annotated naturalistic Chinese evaluation:** independently sourced or collected examples, with annotation guidelines, adjudication, agreement reporting, and sealed holdout. This tier is required for broad Chinese language capability claims.
5. **T4 — Real-model deployment evaluation:** a named trained checkpoint evaluated on T3 and task-level end-to-end flows, with latency/cost, uncertainty, abstention, and failure analysis.

A model or experiment must always report the tier. Passing T0/T1/T2 must never be described as T3/T4 capability.

## Required controls for the next benchmark release

- Freeze dataset bytes and SHA-256 digest; record source, license/permission, generation script, seed, and generation commit.
- Separate train, validation, public regression, and sealed test. Ensure no exact-text or normalized-text overlap; also audit template/skeleton overlap and entity substitution leakage.
- Keep labels inaccessible to training, retrieval indexing, prompt construction, and model selection for the sealed test.
- Include naturalistic multi-turn phenomena: ellipsis, coreference, negation scope, correction scope, temporal updates, multi-intent, ambiguity, missing constraints, and adversarial false premises.
- Label expected answer, required clarification, forbidden completion, unresolved slots, and provenance for each case.
- Report exact-match and field-level metrics, clarification precision/recall, unsupported completion rate, constraint retention, correction recovery, and calibration/abstention separately.
- Require two independent annotators for the evaluation subset and adjudicate disagreements. Report agreement and unresolved label ambiguity.
- Freeze a backend/task-rule baseline independently from the model candidate. Report both frozen-backend compatibility and current end-to-end performance.

## Current capability status

- Existing repository contains meaningful controlled semantic and Chinese construction assets.
- The larger Chinese generated dataset is explicitly not human-annotated.
- The small authored syntax-transfer set is too small to establish broad performance.
- The opaque-token compositional benchmark is not a Chinese-language benchmark.
- No source-level inventory here establishes a trained, generally capable ADGI language model. A real checkpoint, reproducible training run, and T3/T4 evaluation are still required.

## Acceptance rule

Until a T3 human-annotated holdout and T4 real-checkpoint evaluation are complete, report the status as `TRAINING_AND_EVALUATION_INFRASTRUCTURE` or `CONTROLLED_EXPERIMENT_ONLY`, not `CHINESE_LANGUAGE_CAPABILITY_VALIDATED`.
