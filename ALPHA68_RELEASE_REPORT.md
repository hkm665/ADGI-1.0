# ADGI 1.0-alpha.68 Release Report

## Research target

Move beyond repeated surface chunks (alpha.67) toward **positional variable-slot abstraction**: infer invariant anchors and variable positions from raw token windows, then test whether the induced pattern accepts unseen combinations of previously observed slot values.

## Implementation

- Added `adgi/abstract_patterns.py`.
- Training consumes only raw token sequences. Span/tree/label fields are stripped at input validation and never used by induction.
- Enumerates bounded windows and positional wildcard masks; retains patterns with sufficient support, at least one changing slot, and a minimum number of invariant anchors.
- Parses by matching invariant anchors and extracting slot values.
- Adds deterministic tie-breaking, unique-ID and size validation, model fingerprint verification, and bounded pattern count/window/slot complexity.
- Registered `unsupervised_variable_slot_abstraction` in the static capability registry and unified runtime.
- Added `structure-discover abstract` CLI route and public Python API.

## Controlled experiment

Dataset: `examples/structural_discovery/alpha68_variable_slots.json`.

- 12 training sequences, raw tokens only.
- 4 holdout sequences with gold spans used only after induction.
- Two positional slots and three fixed anchors.
- Holdout subject/object pairings are absent from training.
- Target pattern: `the [SLOT] greets [SLOT] today`.

Results:

- Target abstraction induced with support 12.
- Holdout span F1: 1.0.
- Holdout exact match: 1.0.
- No-pattern baseline F1: 0.0.
- 20 training-order permutations: identical score.

This is a deliberately controlled synthetic test of positional slot recombination. It does **not** demonstrate Chinese grammar induction, semantic role learning, open-domain syntax, or arbitrary variable binding. In particular, the learner does not infer that the first slot is an agent and the second is a recipient; it only discovers positions that vary under shared literal anchors.

## Verification

- Added 8 unit tests covering raw-only learning, unseen slot pair transfer, unknown handling, holdout-gold poisoning, model tampering, duplicate IDs, and runtime integration.
- Integrated validation adds a separate case with 20 training-order permutations and an explicit unseen-pair assertion.
- Release counts are recorded after running the full suite and clean extraction verification.

## Final package verification

- Unit tests: 539 passed.
- Integrated validation: 37/37 passed.
- `compileall`: passed.
- Static architecture audit: 70 modules, 66 runtime-reachable, four explicitly isolated historical/legacy modules, zero unclassified unreachable non-entrypoint modules; 37 modules define `main()`.
- Capability registry now includes the variable-slot abstraction task.
- These are engineering acceptance results, separate from the bounded synthetic learning result above.
