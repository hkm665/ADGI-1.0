# ADGI 1.0-alpha.40 Architecture Snapshot

## System layers

### 1. Declarative problem and computation layer

- Safe JSON DSL for bounded state-transition problems.
- Bounded planning, execution and reference-interpreter replay verification.
- Exact-rational relation and representation discovery under declared grammars.

### 2. Discovery and experiment layer

`adgi.autonomous_discovery` implements a multi-round bounded discovery mission:

1. Generate candidate representations from training observations only.
2. Fit candidates and evaluate them against a fixed, immutable holdout partition.
3. Retain every candidate that survives the declared holdout checks.
4. Evaluate survivor predictions over caller-declared admissible probe states.
5. Propose the state with maximum absolute prediction spread.
6. Accept only explicitly supplied external observations, with IDs, source labels and complete states.
7. Add feedback to training data and repeat while preserving the original holdout IDs.
8. Record each round as conditional/unknown claims in the persistent cognitive ledger.

The probe score is a deterministic disagreement heuristic, not probability, expected information gain or a guarantee of experimental usefulness. The runtime does not execute experiments or authenticate data sources.

### 3. Unified workflow runtime

`adgi.runtime` orchestrates finite-state planning, adaptive representation discovery, model competition, context-transfer assessment and closed-loop discovery missions in one declarative workflow. It supports ordered dependencies, per-task failure isolation and cognitive evidence registration.

### 4. Cognitive state and provenance

`adgi.cognition` stores evidence, claims, dependency links, status changes and invalidation events. Computation outputs are not automatically promoted to validated knowledge. Evidence produced within one run shares a provenance group and is not misrepresented as independent corroboration.

## Alpha.40 research boundary

The new closed-loop mission is a real multi-round computational workflow, but candidate representation generation remains limited to the explicit grammar in `adaptive_representation.py`. New observations must be supplied by an external actor. No autonomous sensor access, physical experimentation, source authentication, causal discovery or global truth proof is claimed.

## Validation principles

- Candidate generation and prioritization may inspect training data only.
- Holdout IDs are fixed for the full mission and never promoted to training.
- New external feedback is explicitly marked and appended to training only.
- At least two surviving hypotheses are required before disagreement-based probe selection.
- A proposed probe is not an observation.
- Cognitive claims remain conditional/unknown absent independent assessment.

## Alpha.66 additions

### Explicit nested structure learner

`adgi.nested_structure` is a separate supervised path from the flat character-BIO learner. Its input contract requires nodes with explicit `id`, `parent_id`, `start`, `end`, and `label`. The validator enforces strict parent containment and non-overlapping siblings; crossing spans and parent cycles are rejected. The decoder uses a nested interval forest objective with parent-label and relative-position features. The trainer requires at least one parent-child edge, so flat span data cannot be silently treated as a treebank.

The module is exposed through two static runtime capabilities: `nested_language_structure_training` and `nested_language_structure_parsing`. It is a bounded nested-span learner, not an unrestricted Chinese constituency parser. The included six-example treebank is a hand-authored implementation fixture only.

### Structured-perceptron update correction

The flat BIO learner now computes gold-path and predicted-path feature histories independently during updates. It also applies a low-margin competitor update when the gold path is top-1 but insufficiently separated from the second legal path. Uncalibrated margins remain abstention heuristics, not probabilities. Structural OOV support gates are conservative and may reduce recall on legitimate unseen constructions.

### Annotation and split-integrity audit

`adgi.annotation_audit` is a read-only gate for annotation assets. It checks per-split ID uniqueness, exact-text duplicates within and across splits, flat-span boundary/overlap errors, nested-tree validity, label and construction coverage, character OOV, and fixed structural-OOV probe integrity. It reports provenance status separately from structural integrity: a leak-free synthetic corpus remains blocked for claims about human-language generalization. The audit is registered as `annotation_dataset_audit`.

## Alpha.67 structural discovery boundary

The new `structural_grammar` subsystem implements a deterministic Re-Pair-style
repeated-digram learner over raw token sequences. It does not consume tree or
span annotations during induction. The parser reconstructs nested nodes from
learned binary chunk rules and selects a non-overlapping top-level forest.
This provides a testable path from repeated surface structure to reusable
hierarchical chunks. It is not a general context-free grammar learner, POS
inducer, Chinese parser, or semantic model. The controlled benchmark measures
recombination of six previously learned opaque-token chunks only.
