# ADGI 1.0-alpha.66 Release Report

## Scope

alpha.66 is a consolidated engineering and research milestone built on alpha.65. It improves the reliability of the existing language-learning path, adds explicit nested-span structure learning, adds annotation-data integrity auditing, and re-runs the supplied generated corpus on a deduplicated split.

This is still a bounded research prototype, not a general artificial intelligence system.

## Implemented

1. **Structured-perceptron correction** — gold-path features now use gold previous labels; predicted-path features use predicted previous labels. The prior update reused predicted history for both sides.
2. **Low-margin competitor training** — a gold top-1 path is updated against a legal top-2 competitor when the uncalibrated normalized margin is below the declared threshold. This does not make the margin a probability.
3. **Structural support gate** — high-OOV structural spans and unseen NEG/CONJ markers trigger `unknown`; actor/object identity slots can still vary. This trades some recall for safer rejection.
4. **Nested structure learner** — explicit `parent_id` supervision, strict containment and non-crossing validation, parent-label and relative-position features, nested interval decoding, node F1 and exact-tree evaluation.
5. **Annotation audit** — split IDs/text, exact-text leakage, flat spans, nested trees, label/construction coverage, character OOV, and fixed structural-OOV integrity are audited. Synthetic provenance remains a hard gate.
6. **Leak-free derived corpus** — the original alpha.65 dataset is preserved. A derived dataset removes within-split exact-text duplicates and cross-split exact-text overlap.
7. **Unified runtime integration** — nested training/parsing and annotation audit are registered as runtime capabilities and exported through the public Python API.

## Data integrity finding

The original generated 5,000-row corpus had:

- 15 exact sentence texts appearing in both training and holdout;
- 56 duplicated text groups within splits;
- no fixed structural-OOV probe affected by those cross-split duplicates.

The derived file `examples/language_grounding_zh/alpha66_5000_leakfree_dataset.json` has:

- 3,943 unique training sentences;
- 980 unique holdout sentences;
- zero within-split exact-text duplicates;
- zero cross-split exact-text leakage;
- all 70 fixed OOV IDs preserved across 26 unique skeletons.

The derived corpus remains programmatically generated and is **not human-annotated**. The audit therefore reports `release_readiness=blocked` for real-world language-generalization claims.

## Capacity and feature results

All runs use the same 980-example holdout, one epoch, one deterministic sample per size, and the same 70-example / 26-skeleton fixed OOV set. There are no repeat-based variance estimates.

| Training examples | Holdout span F1 | Exact match | Fixed structural OOV F1 |
|---:|---:|---:|---:|
| 100 | 0.8765 | 0.7071 | 0.7692 |
| 500 | 0.9874 | 0.9694 | 0.9335 |
| 1,000 | 0.9889 | 0.9745 | 0.9195 |
| 2,000 | 0.9945 | 0.9857 | 0.9554 |
| 3,943 | 0.9918 | 0.9827 | 0.9316 |

At 1,000 training examples with identical IDs and holdout:

| Feature profile | Holdout span F1 | Exact match | Fixed structural OOV F1 |
|---|---:|---:|---:|
| 12-feature base | 0.9889 | 0.9745 | 0.9195 |
| 30-feature extended | 0.9932 | 0.9878 | 0.9771 |

The 3,943-example extended-feature run was not completed in this execution and is explicitly recorded as `not_run`. One epoch and one sample per size do not establish convergence, stable learning curves, or a model ceiling.

## Nested parser fixture

The hand-authored toy treebank contains four training and two holdout examples, with six nodes per example and explicit EVENT → PREDICATE → ACTION/OBJECT parent-child structure. On this deliberately regular toy fixture it obtains tree exact match 1.0 and node F1 1.0. This verifies the implementation path only; it is not a representative Chinese treebank or evidence of open-domain recursive syntax understanding.

## Verification

- 512 unit tests passed.
- 35/35 integrated validation cases passed.
- `compileall` passed for `adgi`, `tests`, and `scripts`.
- 68 Python modules; 64 runtime-reachable; 4 explicitly isolated legacy/baseline modules; 0 unclassified unreachable modules.
- 43 registered runtime capabilities.
- 37 modules define a `main()` entry point.
- The nested toy treebank, annotation audit, fixed OOV gates, and clean-split capacity report are included in the package.

## Remaining research frontiers

These are not claimed as completed:

- broad open-domain Chinese segmentation, syntax, semantics, discourse, coreference, tense, modality, quantification and pragmatic inference;
- independent POS annotation or a validated POS induction system;
- a genuinely varied human-annotated nested treebank and an untouched structural final test;
- 3,943-example extended-feature training and multi-seed confidence intervals;
- grounding language hypotheses against independently sourced real-world observations;
- robust causal action learning with adequate controlled contrasts;
- autonomous generation of arbitrary new algorithms beyond bounded candidate families and search grammars;
- safe, measurable self-revision of the complete cognitive architecture.

These require additional evidence and research, not just more runtime wiring.
