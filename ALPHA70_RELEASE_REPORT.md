# ADGI 1.0-alpha.70 release report

## Scope

alpha.70 changes three things about the variable-slot subsystem and nothing else:

1. slots become **predictive** (each carries an empirical fill distribution, so a
   masked position can be restored);
2. scoring becomes **prediction-based** (masked reconstruction against a unigram
   control, instead of only gold-span agreement);
3. slots become **bounded constituents** (one slot may span several tokens).

It does not claim recursion, real-language scale, cross-generator migration, or
semantic equivalence. All corpora are small synthetic benchmarks.

## Changes

1. `induce_abstract_patterns` now records `slot_fill_counts` per slot, computed
   from training windows only. `slot_fill_vocabulary` records how many distinct
   fillers each slot has.
2. `reconstruct_masked` masks one position at a time and asks the pattern library
   to restore it. Metrics: predictable positions, top-1, top-k, MRR, and a
   **unigram control** (`unigram_top1_accuracy`, `lift_over_unigram`). Positions
   covered only by literals carry no predictive mass by construction.
3. `slot_capacity_curve` sweeps `max_slots` and reports, per ceiling: pattern
   count, holdout coverage, holdout span F1, holdout exact, predictive accuracy.
   Truncation becomes visible instead of being reported as "the data was hard".
4. `detect_pattern_conflicts` finds tokens asserted as a fixed anchor by one
   pattern and consumed as a slot filler by another at the same offset. Bindings
   resting on a disputed token are flagged and the decision is downgraded to
   `conditional` with reason `disputed_anchor_binding`. Every decision now carries
   `decision_reason`.
5. New module `component_patterns.py`. Slots may consume 1..`max_slot_width`
   tokens, matched by bounded dynamic programming. Induction is seeded by the flat
   abstraction and then runs a two-hypothesis search: keep the flat decomposition
   if one token per slot already covers the corpus; collapse adjacent slots into a
   single wide component only when the corpus is otherwise unexplainable.
6. `unify_slots` merges slot identities across patterns by fill-set Jaccard
   overlap, and reports over-merge risk (high when everything collapses into one
   slot, medium when a merged group spans patterns with no shared anchor).
7. New benchmarks, one question each: `alpha70_three_variable.json` (ceiling),
   `alpha70_component_slots.json` (variable-length fillers),
   `alpha70_correlation.json` (dependent slots).
8. New CLI: `structure-discover abstract --masked --capacity --unify-threshold`,
   and `structure-discover components --max-slot-width --masked`.
9. New capabilities: `masked_token_reconstruction`,
   `component_slot_pattern_induction`.

## Results

| Test | Result |
|---|---:|
| Unit tests | 572 passed |
| Integrated validation | 41/41 passed |
| Compile checks | passed |
| Training-order permutation fingerprints (flat) | 1 unique / 20 shuffles |
| Training-order permutation fingerprints (component) | 1 unique / 20 shuffles |

### Slot ceiling is now a measurement

`alpha70_three_variable.json`: subject, marker and object all vary.

| `max_slots` | patterns | holdout coverage | holdout span F1 | holdout exact |
|---:|---:|---:|---:|---:|
| 1 | 6 | 0.000 | 0.000 | 0.000 |
| 2 | 8 | **1.000** | 0.857 | **0.000** |
| 3 | 1 | 1.000 | **1.000** | **1.000** |
| 4 | 1 | 1.000 | 1.000 | 1.000 |

The row at 2 is the reason coverage is not an acceptance criterion: the model
covers the entire sentence and still gets every span boundary wrong.

### Variable-length fillers need component slots

`alpha70_component_slots.json`: fillers are `the nara` (2 tokens) and `beko`
(1 token), i.e. the same position occupies a different number of tokens.

| Model | first exactly-reproducing ceiling | span F1 | exact |
|---|---|---:|---:|
| one-token slots | never (none up to 4) | 0.769 | 0.500 |
| component slots | — (2 patterns) | **1.000** | **1.000** |

On equal-length corpora the component model keeps the flat decomposition
(`decomposition: "flat"`), so collapse is used as a repair, not as a default.

### Masked reconstruction: real lift, from narrowing only

| Corpus | holdout top-1 | unigram control | lift |
|---|---:|---:|---:|
| three_variable | 0.500 | 0.167 | +0.333 |
| component_slots | 0.400 | 0.200 | +0.200 |
| correlation | 0.167 | 0.000 | +0.167 |

The lift comes from **candidate-set narrowing**: a slot restricts the answer to
its observed fillers instead of the whole vocabulary. It does not come from
context reasoning.

### The measured limit: marginal, not conditional

`alpha70_correlation.json` makes the marker at position 2 a deterministic
function of the subject at position 1.

| Quantity | Value |
|---|---:|
| marker top-1 | **0.000** |
| marker top-3 | 1.000 |
| conditional ceiling | 1.000 |

The correct filler is always inside the candidate set (top-3 = 1.0) and is never
ranked first (top-1 = 0.0). Ranking is by global frequency because
`slot_fill_counts` is a per-slot **marginal** distribution: no slot is
conditioned on another. This is a representational gap, not a tuning problem, and
it is the concrete next target.

### Slot unification

On the three-slot corpora, slot references have disjoint fill vocabularies, so
`unify_slots` correctly performs no merge at any threshold from 0.1 to 0.9
(3 references, 3 canonical slots). On `alpha70_component_slots` the reference
count changes from 5 to 4 canonical slots as the threshold rises past 0.7. The
over-merge guard reports `high` risk when all references collapse into one slot,
which is what happens on narrow-vocabulary corpora; that is reported, not hidden.

## Explicitly not claimed

- Recursive or arbitrary context-free structure.
- Cross-generator migration (train on one construction mechanism, test on another).
- Real-language scale. Ten thousand synthetic sequences are a throughput test.
- Semantic equivalence or roles.
- That `accepted` means correct: it means "full coverage, no disputed binding, no
  competing decomposition". It is still a structural judgement.

## Known gaps carried into the next release

1. **Conditional statistics.** Slots are conditioned on nothing. Joint fill
   statistics (one slot conditioned on another, or on a literal context) are
   required before masked reconstruction can exceed candidate-set narrowing.
2. **Slot identity across sentences.** `unify_slots` merges by fill overlap only;
   it has no notion of "the same grammatical position in a different surface
   form". On narrow vocabularies it over-merges by construction.
3. **Adjacent-slot ambiguity.** Component slots must be non-adjacent; a run of
   adjacent slots is resolved by collapsing, which is lossy when the positions
   carry independent information.
4. **Data scale.** Every result above is on 6 to 15 training sentences. The
   capacity curve on 15 sentences is a sanity check, not a scaling law. This
   applies to every version from alpha.67 onward, not just to alpha.69.