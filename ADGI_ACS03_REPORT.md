# ADGI-ACS 0.3 — mechanism identification report

Run: `python3 scripts/run_acs03.py` -> `artifacts/acs03_report.json`
Version: 1.0-alpha.79
State: **MECHANISM_UNRESOLVED**

## Order of work

The review's ordering was adopted literally: audit → identification → statistics → state. No
efficacy number is produced in this release, because the state machine does not allow one to be
cited while the mechanism is unresolved.

## 1. Audit: M and I are one function

`adgi/acs/audit.py` reads `signals.SCORERS` — the functions the runner actually calls — rather
than re-implementing them. 28 mid-run states, 7 seeds, 4 steps each.

| quantity | value |
|---|---|
| states examined | 28 |
| Kendall τ between I and M score vectors | **1.0** (min 1.0, max 1.0) |
| affine fraction | **1.0** of 21 testable states |
| affine slope | **4.355** in every state |
| max affine residual | **4e-16** |
| distinct scores, I | 1.75 of a 48-row pool |
| distinct scores, M | 1.75 |
| cell-ordering agreement | 1.0 |
| identical argmax, I vs M | 1.0 |

The two scores are not "highly correlated". `M = 4.355 · I + b` to floating-point precision on
every state. They are one decision function up to a positive scale.

The reason is visible in the distinct-count column: a 48-row pool contains four cells, every row in
a cell scores identically, and both quantities are functions of the same posterior weight vector
after the same observation. Under this hypothesis family, posterior entropy and
model-plus-residual description length are related by an affine map.

What this does *not* say: it does not say the two definitions are the same in general. It says
they are the same **on this family**, which is the only place they were ever measured, and that a
claim of two mechanisms could never have been supported here.

`E` differs from both (identical argmax 0.643, 3.39 distinct scores) but reached the same accuracy
in every seed — it proposes different rows that carry the same information.

## 2. ACS-ORTH: separation exists, under a frozen state

`Z = (H, P, D, R)`; the posterior is a controlled input, not a learning result. One manipulation
per component, three signals measured before and after.

| manipulation | target | E | M | I |
|---|---|---|---|---|
| feedback relation permuted (`R`) | E | **+0.0641** | 0.0000 | 0.0000 |
| data structure randomised (`D`) | M | 0.0000 | **+0.3281** | 0.0000 |
| prediction spread reweighted (`H/P`) | I | 0.0000 | 0.0000 | **+0.00168** |

Six non-target cells. All six are **exactly zero** — `tost` returns a confidence interval of
`[0.0, 0.0]` against a tolerance of 1e-6, not a p-value above 0.05. Non-target stability is
established by equivalence, as required; a non-significant difference would not have been accepted.

Target response 3/3, equivalence 6/6, `orthogonality_established: true`.

Two limits, stated rather than smoothed:

* the reweighting manipulation keeps the MAP fixed and only moves mass among the others, so E's
  argmax cannot move — that is why its change is exactly zero, and it is a property of the
  manipulation, not a discovery about E;
* a frozen posterior is not a learning process. The next section is what happens when it is not
  frozen.

## 3. 2x2 factorial

Compressibility of `D` crossed with spread of `H` over hypotheses that disagree.

| signal | effect of compressibility | effect of disagreement |
|---|---|---|
| M compression | **+0.1323** | 0.0000 |
| I information | 0.0000 | **+0.9775** |
| E error | 0.0000 | 0.0000 |

Clean separation on the two designed factors, and E correctly flat: in this grid `R` never varies,
and E is a function of `R`.

## 4. Lifting the freeze: the separation disappears

Running the same audit under natural updating returns affine fraction **1.0**, slope **4.355**,
identical argmax 1.0 for I vs M.

So: the three scorers *can* be made to read distinct quantities, and in the deployed process they
do not. Any claim of "three signals" has to say which of these two facts it is talking about. This
release reports both, in this order, and the state machine reads the second one.

## 5. Statistics: delta does not survive its own design

`adgi/acs/design.py`. Unit = seed (every seed runs every strategy), so the paired difference is
the quantity to power on.

| quantity | value |
|---|---|
| paired sd | **0.2918** |
| correlation between the three comparisons | 1.0 by construction |
| Holm at rho=1 | charges α/3 to the first comparison |
| n for 80% power at δ=0.02 | **1878** |
| smallest detectable effect at n=100 | **0.0867** = 4.3 × δ |

The previous 1505 was the unpaired formula at α=0.05; 1878 is the paired/Holm-corrected version.
They land close only because two errors of opposite sign nearly cancel, which is a coincidence and
not a validation.

The consequential number is the last one: at any sample size a person would pay for, this design
cannot see an effect smaller than ~0.087. δ=0.02 was never a decision threshold; it was a number
that made the experiment look cheap. Either δ moves up to something the design can resolve, or the
design changes.

`StoppingRule` refuses interim looks at construction and refuses to record past its registered n.

## 6. State

```
H-Gate                      passed (layout)
Router                      passed
Mechanism identification    failed
=> MECHANISM_UNRESOLVED
later_stages_may_not_be_cited: true
```

The distinction the review asked for is now enforced in `machine.py`:

* `MECHANISM_UNRESOLVED` — we do not know that the scorers compute distinct quantities.
* `NO_DEMONSTRATED_GAIN` — they are identifiable and buy nothing at equal cost (the alpha.78
  result, kept separately on the record).

A run cannot be in both, and neither can be cited as the other.

## 7. What is still missing

* **The deployed M/I pair is still one function.** The honest options are to drop one of them, or
  to give them genuinely different inputs in the live process rather than only under a freeze.
  Re-weighting is not enough; the live process has to be changed.
* **An independent generator.** L5 remains `second_instance_same_family` from alpha.78.
* **δ as a decision.** It has to be set from the cost of acting, not from what the variance allows.
* **The unknown-gap test.** The router's "not one of the three" case is one constructed state; it
  needs an injection harness, not an example.

## Reproduction

```
python3 scripts/run_acs03.py          # ~3s
python3 -m unittest tests.test_acs03 -q
python3 -m adgi.system_validation --project-root .
```