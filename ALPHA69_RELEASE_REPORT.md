# ADGI 1.0-alpha.69 release report

## Scope

This release repairs the variable-slot abstraction subsystem and its evidence protocol. It does not claim general grammar induction or natural-language understanding.

## Changes

1. Model identity is based on canonical learned patterns and method scope. Training row order and training IDs are excluded from the fingerprint.
2. Candidate ordering is deterministic. A supported general abstraction suppresses compatible narrower patterns; shorter fragments fully explained by a longer learned pattern are pruned.
3. Slot bindings are emitted as first-class spans. Evaluation compares independently specified sentence and slot spans.
4. Parser `status` has three values: `accepted` (full token coverage), `conditional` (partial coverage), and `unknown` (no match).
5. Added a composed two-slot benchmark with three training pairings, one seen holdout pairing, and one unseen combination of observed fillers.
6. Added a 10,000-sequence synthetic stress test and saved its output under `artifacts/alpha69_10k_synthetic_stress.json`.

## Results

| Test | Result |
|---|---:|
| Unit tests | 544 passed |
| Integrated validation | 38/38 passed |
| Compile checks | passed |
| Alpha.68 fixture candidate patterns after pruning | 1 (down from 37) |
| Training-order permutation fingerprints | 1 unique across 20 permutations |
| Composed-slot holdout span F1 / exact | 1.000 / 1.000 |
| Synthetic 10k induction runtime | approximately 1.2 seconds in this execution environment |
| Synthetic 10k induced patterns | 1 |

## What the results do and do not show

- The model can abstract two positional variable slots around fixed anchors in these controlled token sequences.
- It transfers to an unseen pairing of previously observed filler tokens in the composed synthetic benchmark.
- It accepts new filler tokens in a 10k synthetic stress corpus.
- The 10k test is a throughput/stability test, not evidence on 10k real sentences.
- Cross-generator migration is not established.
- Recursive abstraction, arbitrary context-free grammar induction, semantic role equivalence, Chinese open-domain syntax, and real-world grounding are not established.
- The three-way status is a structural coverage gate, not a calibrated probability or truth guarantee.

## Reproduction

```bash
./test_all.sh
python scripts/run_alpha69_structural_stress.py
python -m adgi structure-discover abstract examples/structural_discovery/alpha69_composed_slots.json --output artifacts/alpha69_composed_slots_model.json
```
