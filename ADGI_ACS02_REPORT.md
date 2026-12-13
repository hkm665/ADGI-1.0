# ADGI-ACS 0.2 — release report

Protocol: `adgi.acs.runner.run(default_registration())`
Report artifact: `artifacts/acs02_report.json`
Version: 1.0-alpha.78

## What was built

Seven modules, each with one job, and a runner that can only combine them in one order.

| layer | module | what it decides | can it stop the run |
|---|---|---|---|
| L0 | `h_gate.py` | whether the hypothesis set survives a change of generator | yes — `blocked` |
| L1 | `gaps.py` | which gap this state has, and therefore which signal to consult | yes — `failed_router` |
| L2 | `signals.py` | which unlabelled row to ask for next | yes — `failed` |
| L3 | `protocol.py` | whether a gain clears the pre-registered effect | yes — `failed` / `weak` |
| L4 | `counterfactuals.py` | whether the signal's evidence was actually what produced the gain | yes — cell invalid, or `inconclusive_specificity` |
| L5 | `runner.py` | whether the result repeats on another instance | reported, never assumed |
| L6 | `budget.py` | whether the gain was bought with compute | reported on the same page |

`protocol.Preregistration` is frozen: delta, alpha, correction, seeds and budget are fixed
before any number exists, and `protocol.require` raises `GateBlocked` rather than letting a
dependent experiment proceed on a failed gate.

## The environment

The label is a function of the cell `(frame, subject)`; the hypothesis space is **all sixteen**
labellings of the four cells, not a shortlist chosen after seeing the answer. The true table is
the diagonal `1001`.

The candidate pool is deliberately skewed: 15, 15, 16 and **2** rows in the four cells. The two
rows in `(1,1)` carry the bit that separates the diagonal from its neighbours, and no amount of
querying elsewhere recovers it. This is what makes the choice of query a decision.

Design disclosure: the environment was rebuilt twice before this one. Version 1 had seven named
rules; every strategy hit the ceiling and random matched them exactly. Version 2 had sixteen
tables but sampled the pool uniformly, so the discriminating cell was often absent and every
strategy was capped by the same luck. Only version 3 is registered. The earlier two were run and
are named here because they were run.

## L0 — the gate

Induce on frames `{0,1}`, evaluate on frames `{2,3}`, same structure.

| representation | recognition | prediction gain | invariance | migration | status |
|---|---|---|---|---|---|
| literal frame id | **0.00** | -0.033 | 1.00 | 0.00 (0 rows asserted) | **failed** |
| ordinal position | **1.00** | +0.433 | 1.00 | 0.05 | **passed** |

The literal key asserts nothing on B, so it cannot migrate an error either — that is reported as
"nothing asserted", not as a clean sheet. This reproduces, inside the protocol, what alpha.75 and
alpha.76 found separately: the surface key fails, the positional key survives, and the level is
chosen by evidence rather than by preference.

The gate is what makes the rest of the report admissible: with no passing representation the
runner returns `overall: blocked` and `L2_signals: None`. `tests/test_acs02.py` asserts this by
monkeypatching the gate to fail.

## L1 — the router, measured on its own

Six injected states, three labels, multi-label output:

| case | expected | produced |
|---|---|---|
| cold start, nothing observed | coverage + evidence | coverage + evidence |
| 12 observations, all in one cell, pool in that cell | evidence | evidence |
| one noisy cell leaves two tables fitting equally | disagreement | disagreement |
| four cells, clean, decisive | none | none |
| one observed cell, pool spanning all four | coverage + evidence | coverage + evidence |
| pool of 32 duplicates, nothing new to learn | none (gap type unknown) | none |

Exact match **6/6**, per-label precision and recall 1.0, unknown-gap state left unlabelled.
The thresholds were set on these same six cases, so this is a consistency check, not a
generalisation result; the report field says `exact_match_passes: true` and the caveat lives in
the release note rather than in the number.

## L2 / L3 — the signals

Eight actions, seven seeds, delta pre-registered at 0.02 with a stated rationale.

| strategy | mean gain | delta vs random | CI (95%) | p | after Holm |
|---|---|---|---|---|---|
| E error | 0.4107 | +0.1321 | [-0.032, 0.360] | 0.089 | failed |
| M compression | 0.4107 | +0.1321 | [-0.032, 0.360] | 0.089 | failed |
| I information | 0.4107 | +0.1321 | [-0.032, 0.360] | 0.089 | failed |
| R random | 0.2786 | — | — | — | — |

Point estimate is six times the pre-registered effect and the interval still covers zero. Two
things follow, and both are reported rather than resolved:

* **Policy agreement.** M and I chose identical rows in **7 of 7** seeds; E differed in policy
  in every seed and still landed on the same accuracy. The three orders are three readings of a
  single posterior. Whatever this environment measures, it does not measure three mechanisms.
* **Power.** Observed sd 0.277. At delta = 0.02 a design needs **1505** independent seeds for
  80% power; at n = 7 the smallest detectable effect is 0.293. The registered design could not
  have passed at its own delta, whatever the truth was. That is a protocol error, not a
  mechanism finding, and it is the first thing to fix.

## L4 — counterfactuals and their checks

| manipulation | check | E | M | I |
|---|---|---|---|---|
| target decoupled (labels permuted, both marginals exact) | MI 0.61 → 0.002, marginals preserved | -0.006 | -0.014 | -0.014 |
| structure randomised (surrogate, positive rate exact) | H(y\|cell) 0.39 → 0.997, counts preserved | +0.009 | -0.004 | -0.004 |
| disagreement removed (posterior collapsed, mass 0.9998) | one survivor, spread 0 | 0.000 | 0.000 | 0.000 |

All three checks pass, so all three cells are scored. Each manipulation does what it claims: the
relation is gone, the compressible structure is gone, the competing hypotheses are gone. And each
one collapses **all three** signals, not just its target — non-target collapse rate **0.833**,
against the 0.25 needed to claim specificity.

That is the honest answer to "do the three signals depend on different evidence". In this
environment they do not, because they read the same posterior. Establishing specificity needs an
environment where the posterior is fixed and only one of the three quantities varies; that design
does not exist yet, and the release says `specificity_established: false` instead of relaxing the
threshold.

In the third cell the signals made **zero** queries: abstention, not a fabricated ranking. The
abstention tolerance in `signals.py` exists for exactly this and is what turns a degenerate
posterior into a refusal.

## L6 — cost

At equal actions the signals lead. At equal total cost they do not.

| arm | actions | gain | vs random |
|---|---|---|---|
| E / M / I, equal actions | 8 | 0.4414 | +0.1321 (not significant) |
| E / M / I, cost-matched | 32 | 0.4414 | 0.0000 |
| random, cost-matched | 32 | 0.4414 | — |

Price sensitivity, gain per unit cost:

| query price | best strategy |
|---|---|
| 10 | random (0.00193 vs 5.1e-06) |
| 1000 | random (3.5e-05 vs 4.7e-06) |
| 100000 | M compression (4.7e-07 vs 3.5e-07) |

Two of three prices put random first by two orders of magnitude. The one price that favours a
signal is the one where a query costs a hundred thousand hypothesis evaluations, which is a
statement about the price, not about the mechanism. Any claim that the signals "select better"
has to survive this table, and this one does not.

## L5 — transfer

Run on a second instance of the same family (true table `0110`, scarce cell moved to `(0,0)`):
E +0.006, M +0.042, I +0.042, none passing. This rules out an artefact of the first instance.
It is **not** the independent generator the protocol requires, and it is labelled
`second_instance_same_family` rather than `passed`.

## Verdict

```
overall: failed
L0 h_gate                 passed (layout) / failed (literal)
L1 router exact match     passed on 6 constructed cases
L2 any signal at delta    failed
L4 specificity            not established
L5 independent generator  not run
L6 dual budget            reported
```

`failed` is the correct label and it is produced by the code, not by a summary paragraph. Three
concrete things are now known that were not known before this release:

1. **The gate bites.** A representation failure now stops the experiment instead of being
   averaged into a selection score. This is the property that was missing from the whole ACS
   discussion, and it is now a unit test.
2. **The advantage is compute.** At equal cost the selection orders return exactly what random
   returns. Whatever they are doing, it is not "choosing better per unit of resource".
3. **Specificity is undecided, and the reason is structural.** Three signals over one posterior
   cannot be separated by manipulating that posterior. Any future claim of signal specificity
   needs a design where the posterior is held fixed.

## What has to happen before this can pass

* Re-register with n computed from the observed variance, not 7. At delta = 0.02 that is 1505
  seeds, which is a reason to consider whether 0.02 was ever the right minimum effect.
* Build the specificity environment: posterior fixed, one quantity varying.
* Run L5 on a genuinely independent generator.
* Decide whether E, M and I are three mechanisms or three spellings of one, because the policy
  agreement data currently says the latter.

## Reproduction

```
python3 scripts/run_acs02.py                       # ~16s, writes artifacts/acs02_report.json
python3 -m unittest tests.test_acs02 -q            # 25 tests
python3 -m adgi.system_validation --project-root . # 51 cases
```