"""ACS 0.4: two processes, one of which is allowed to change the hypothesis space.

The 0.3 result was that M and I are two functions of one statistic. The audit in ``trace``
shows why: M never looks at the data, only at the posterior built from it. Reweighting cannot
fix that, because the input is already the same object. The fix has to be in the process.

So this module builds the smallest environment where the two processes differ *in what they are
allowed to do*, not in how their scores are computed:

* the **structure process** may split a cell of the representation by an unused feature. That
  changes the hypothesis space itself -- a table that was unrepresentable becomes representable,
  and every hypothesis that survives gets a larger space to compete in;
* the **discrimination process** may buy one labelled row. It cannot change the space; it can only
  make the current space more or less likely.

The label is a function of the (frame, subject) cell *except* inside one cell, where it depends on
the parity of an unused field. So the base representation has a hard ceiling: inside that cell the
best it can do is a coin flip, and the ceiling is 0.875. Splitting the cell raises the ceiling to
1.0 -- and, with no new data, dilutes the posterior, because 48 hypotheses now share six
observations instead of 16.

That asymmetry is the point. Structure without evidence is not free, and evidence without
structure hits a ceiling. If the two processes are worth keeping separate, the interaction term
should be positive and larger than either one alone.
"""
from __future__ import annotations

import itertools
import math
import random

from .environment import CELLS, HYPOTHESES

NOISE = 0.0
PARITY_CELL = (1, 1)
BASE_UNITS = tuple((cell, None) for cell in CELLS)


# ---------------------------------------------------------------- representation

def split_unit(units: tuple, cell: tuple) -> tuple:
    """Replace one unit by two, one per parity of the object field."""
    out = []
    for unit_cell, parity in units:
        if unit_cell == cell and parity is None:
            out.append((cell, 0))
            out.append((cell, 1))
        else:
            out.append((unit_cell, parity))
    return tuple(out)


def unit_of(row: dict, units: tuple) -> tuple:
    cell = (row["frame"], row["subject"])
    for unit_cell, parity in units:
        if unit_cell == cell and parity is None:
            return (cell, None)
    return (cell, row["object"] % 2)


def hypothesis_space(units: tuple) -> list[dict]:
    """Every labelling of ``units`` that collapses onto one of the sixteen base tables.

    Collapsing matters: the refined space must *contain* the coarse one, otherwise a structure
    change could win by forbidding the right answer. Growth is therefore strictly a dilution,
    and any gain has to come from evidence that the finer space can now use.
    """
    base_patterns = [format(i, "04b") for i in range(16)]
    space, seen = [], set()
    split_cells = sorted({u[0] for u in units if u[1] is not None})
    for pattern in base_patterns:
        base = {cell: int(bit) for cell, bit in zip(CELLS, pattern)}
        choices = [(cell, [(base[cell], base[cell]), (0, 1), (1, 0)]) for cell in split_cells]
        combos = itertools.product(*[c[1] for c in choices]) if choices else [()]
        for combo in combos:
            table = {}
            for unit_cell, parity in units:
                if parity is None:
                    table[(unit_cell, None)] = base[unit_cell]
            for cell, labels in zip([c[0] for c in choices], combo):
                table[(cell, 0)] = labels[0]
                table[(cell, 1)] = labels[1]
            key = tuple(sorted(table.items(), key=repr))
            if key in seen:
                continue
            seen.add(key)
            space.append(table)
    return space


def make_truth() -> dict:
    """The diagonal, except in one cell where parity decides. Unrepresentable at base."""
    table = {(cell, None): HYPOTHESES["cell_1001"]({"frame": cell[0], "subject": cell[1]})
             for cell in CELLS}
    return table


TRUE_TABLE = make_truth()


def true_label(row: dict) -> int:
    cell = (row["frame"], row["subject"])
    if cell == PARITY_CELL:
        return bool(row["object"] % 2 == 0)
    return TRUE_TABLE[(cell, None)]


# ---------------------------------------------------------------- state

class Rep:
    """A posterior over the hypothesis space induced by ``units``."""

    def __init__(self, units: tuple = BASE_UNITS, observed: list | None = None,
                 temperature: float = 0.35):
        self.units = tuple(units)
        self.observed = list(observed or [])
        self.temperature = temperature
        self.space = hypothesis_space(self.units)
        self._weights = None

    # --- posterior -------------------------------------------------
    def violations(self) -> list[int]:
        out = []
        for table in self.space:
            v = 0
            for row in self.observed:
                if table[unit_of(row, self.units)] != row["y"]:
                    v += 1
            out.append(v)
        return out

    def weights(self) -> list[float]:
        if self._weights is not None:
            return self._weights
        v = self.violations()
        floors = [math.exp(-x / max(self.temperature, 1e-6)) for x in v]
        total = sum(floors) or 1.0
        self._weights = [f / total for f in floors]
        return self._weights

    def predictive(self, row: dict) -> float:
        u = unit_of(row, self.units)
        w = self.weights()
        return sum(wi for wi, table in zip(w, self.space) if table[u] == 1)

    def predict(self, row: dict) -> int:
        return int(self.predictive(row) >= 0.5)

    def copy(self) -> "Rep":
        return Rep(self.units, self.observed, self.temperature)

    def add(self, row: dict) -> None:
        self.observed.append(row)
        self._weights = None

    # --- structure process inputs (raw data, not the posterior) -----
    def residual_entropy(self) -> dict:
        """Entropy of the labels *inside* each unit, from the rows themselves."""
        out = {}
        for unit_cell, parity in self.units:
            if parity is not None:
                continue
            if any(w[0] == unit_cell and w[1] is not None for w in self.units):
                continue
            rows = [r for r in self.observed
                    if (r["frame"], r["subject"]) == unit_cell]
            if len(rows) < 2:
                out[(unit_cell, None)] = 0.0
                continue
            p = sum(r["y"] for r in rows) / len(rows)
            h = 0.0
            for q in (p, 1 - p):
                if q > 0:
                    h -= q * math.log2(q)
            out[(unit_cell, None)] = h
        return out


def accuracy(rep: Rep, rows: list[dict]) -> float:
    if not rows:
        return 0.0
    return sum(rep.predict(r) == true_label(r) for r in rows) / len(rows)


# ---------------------------------------------------------------- data

def corpus(n: int, seed: int, noise: float = NOISE) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        cell = CELLS[rng.randrange(4)]
        row = {"frame": cell[0], "subject": cell[1], "object": rng.randrange(20)}
        row["y"] = int(true_label(row))
        if rng.random() < noise:
            row["y"] = 1 - row["y"]
        rows.append(row)
    rng.shuffle(rows)
    return rows


_TEST_CACHE: dict = {}


def test_set(n: int = 400, seed: int = 9001) -> list[dict]:
    """Uniform over cells and parities, so the unrepresentable half of the special cell shows."""
    key = (n, seed)
    if key in _TEST_CACHE:
        return _TEST_CACHE[key]
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        cell = CELLS[i % 4]
        parity = (i // 4) % 2
        obj = parity * 1 + 2 * rng.randrange(10)
        row = {"frame": cell[0], "subject": cell[1], "object": obj}
        row["y"] = int(true_label(row))
        rows.append(row)
    _TEST_CACHE[key] = rows
    return rows


# ---------------------------------------------------------------- actions

def structure_action(rep: Rep, threshold: float = 0.12) -> tuple | None:
    """Split the unit whose own labels are most mixed. Uses raw rows, never the posterior."""
    residual = rep.residual_entropy()
    if not residual:
        return None
    unit, h = max(residual.items(), key=lambda kv: kv[1])
    if h < threshold:
        return None
    return split_unit(rep.units, unit[0])


def _entropy(w: list[float]) -> float:
    return -sum(x * math.log2(x) for x in w if x > 0)


NOISE_EPS = 0.2


def _after(rep: Rep, row: dict) -> tuple:
    """(P(y=1), expected entropy after seeing y) under a noisy likelihood."""
    w = rep.weights()
    u = unit_of(row, rep.units)
    eps = NOISE_EPS
    likelihoods = [1 - eps if table[u] == 1 else eps for table in rep.space]
    p1 = sum(wi * lk for wi, lk in zip(w, likelihoods)) or 1e-12
    expected = 0.0
    for y, py in ((1, p1), (0, 1 - p1)):
        post = [wi * (lk if y == 1 else 1 - lk) for wi, lk in zip(w, likelihoods)]
        total = sum(post) or 1e-12
        expected += py * _entropy([x / total for x in post])
    return p1, expected


def discrimination_action(rep: Rep, pool: list[dict], pool_index: list[int]) -> tuple | None:
    """Buy the row with the largest expected drop in hypothesis entropy.

    Not the row whose own label is most uncertain: that criterion never looks at a cell the
    current space is confident about, which is exactly where the counterexample lives. Expect-
    ed information gain is computed over the whole posterior, so a row in a cell nobody has
    observed scores high -- seeing it settles several hypotheses at once.
    """
    if not pool_index:
        return None
    h_now = _entropy(rep.weights())
    best, best_gain = None, -1.0
    for idx in pool_index:
        _, expected = _after(rep, pool[idx])
        gain = h_now - expected
        if gain > best_gain + 1e-12:
            best, best_gain = idx, gain
    return best


def targeted_pool(rep: Rep, pool: list[dict], pool_index: list[int]) -> list[int]:
    """After a split, only the rows that fall inside the split units can carry the new bit."""
    split_cells = {u[0] for u in rep.units if u[1] is not None}
    targeted = [i for i in pool_index
                if (pool[i]["frame"], pool[i]["subject"]) in split_cells]
    return targeted or list(pool_index)


# ---------------------------------------------------------------- arms

def stratified_seed(seed: int, per_cell: int = 3) -> list[dict]:
    """A starting view that does *not* contain the special cell.

    This is the honest version of the rare-cell pool from 0.3: the cell that makes the current
    representation inadequate is the one cell nobody has looked at yet. It is also what keeps
    the four cells comparable -- the same starting view for every arm, no shuffle luck.

    The consequence is deliberate and worth stating: the structure process cannot detect
    inadequacy from its own input. Its input is the data it has, and that data is consistent with
    the coarse space. Only evidence can put a counterexample in front of it.
    """
    rng = random.Random(seed * 13 + 5)
    rows = []
    for cell in CELLS:
        if cell == PARITY_CELL:
            continue
        for _ in range(per_cell):
            row = {"frame": cell[0], "subject": cell[1], "object": rng.randrange(20)}
            row["y"] = int(true_label(row))
            rows.append(row)
    return rows


def run_arm(mode: str, seed: int = 5, budget: int = 10, seed_rows: int = 0) -> dict:
    """mode in A/B/C/D/E/F. Same starting rows, same pool, same budget for every arm."""
    pool, seen = [], set()
    for row in corpus(96, seed * 23 + 7):
        key = (row["frame"], row["subject"], row["object"])
        if key in seen:
            continue
        seen.add(key)
        pool.append(row)
    test = test_set(800)
    rep = Rep(BASE_UNITS, stratified_seed(seed))
    pool_index = list(range(len(pool)))
    trace = []
    spent = {"structure": 0, "evidence": 0}

    def do_structure() -> bool:
        nonlocal rep
        new_units = structure_action(rep)
        if new_units is None:
            return False
        rep = Rep(new_units, rep.observed)
        spent["structure"] += 1
        return True

    def do_evidence(idx) -> bool:
        if idx is None:
            return False
        rep.add(pool[idx])
        pool_index.remove(idx)
        spent["evidence"] += 1
        return True

    for step in range(budget):
        acc_before = accuracy(rep, test)
        action, predicted = "stop", 0.0
        if mode == "A":
            break
        elif mode == "B":
            predicted = _predicted_split_gain(rep)
            action = "split" if do_structure() else "noop"
        elif mode == "C":
            idx = discrimination_action(rep, pool, pool_index)
            predicted = _query_gain(rep, pool, idx)
            action = "query" if do_evidence(idx) else "noop"
        elif mode == "D":
            split_gain = _predicted_split_gain(rep)
            idx = discrimination_action(rep, pool, pool_index)
            ev_gain = _query_gain(rep, pool, idx)
            if max(split_gain, ev_gain) < 0.02:
                trace.append({"step": step, "action": "stop", "predicted": 0.0,
                              "realized": 0.0, "acc": acc_before})
                break
            if split_gain >= ev_gain:
                predicted = split_gain
                action = "split" if do_structure() else "noop"
            else:
                predicted = ev_gain
                action = "query" if do_evidence(idx) else "noop"
        elif mode == "E":                     # fixed order: evidence, then structure, then evidence
            if step == budget // 2 - 1:
                predicted = _predicted_split_gain(rep)
                action = "split" if do_structure() else "noop"
            else:
                idx = discrimination_action(rep, pool, pool_index)
                predicted = _query_gain(rep, pool, idx)
                action = "query" if do_evidence(idx) else "noop"
        elif mode == "F":                     # fixed order: structure, then evidence inside it
            if step == 0:
                predicted = _predicted_split_gain(rep)
                action = "split" if do_structure() else "noop"
            else:
                idx = discrimination_action(rep, pool, targeted_pool(rep, pool, pool_index))
                predicted = _query_gain(rep, pool, idx)
                action = "query" if do_evidence(idx) else "noop"
        else:
            raise ValueError(mode)

        realized = accuracy(rep, test) - acc_before
        trace.append({"step": step, "action": action, "predicted": round(predicted, 6),
                      "realized": round(realized, 6),
                      "acc": round(accuracy(rep, test), 6)})

    return {"mode": mode, "utility": round(accuracy(rep, test), 6), "spent": spent,
            "hypotheses": len(rep.space), "units": len(rep.units),
            "observed": len(rep.observed), "trace": trace}


def _query_gain(rep: Rep, pool: list[dict], idx) -> float:
    """Predicted entropy drop for the chosen row, in bits."""
    if idx is None:
        return 0.0
    h_now = _entropy(rep.weights())
    _, expected = _after(rep, pool[idx])
    return max(0.0, h_now - expected)


def _predicted_split_gain(rep: Rep, test: list[dict] | None = None) -> float:
    """How much label uncertainty inside a single unit the current representation cannot express.

    The first version compared best-fit violations before and after the split; that is always
    zero, because a sixteen-table space can fit any twelve rows exactly, so the prediction never
    fires even when the representation is plainly inadequate. The quantity that actually moves
    is the mixing *inside a unit*: a unit whose own labels are half and half cannot be represented
    by any table, and that is what a split would fix. Bits, not accuracy -- the two are on
    different scales, so the closed-loop arm compares normalised values, and the reported
    prediction check is about sign, not magnitude.
    """
    residual = rep.residual_entropy()
    if not residual:
        return 0.0
    h = max(residual.values())
    return h if h >= 0.12 else 0.0


def split_payoff_probe(seed: int = 5, sweep=(0, 2, 6)) -> dict:
    """Splitting the special cell with the data held fixed, as a function of how much of that
    data disagrees with the coarse space.

    The first guess here was that the marginal predictive would be invariant under a split, and
    that a structure change with no new evidence could therefore never pay. That guess is wrong,
    and the way it is wrong is the useful part: collapsing is not a likelihood-preserving map. A
    coarse table has exactly one refined extension that is constant across the new units, but the
    refined space also contains the extensions that are *not* constant -- and if the rows already
    in hand disagree inside the cell, one of those fits better. So the split pays exactly when the
    observed data already contains a counterexample to the coarse cell, and pays nothing when the
    cell is unobserved.
    """
    test = test_set(800)
    out = {}
    for count in sweep:
        rng = random.Random(seed)
        rows = stratified_seed(seed)
        for _ in range(count):
            row = {"frame": PARITY_CELL[0], "subject": PARITY_CELL[1],
                   "object": rng.randrange(20)}
            row["y"] = int(true_label(row))
            rows.append(row)
        coarse = Rep(BASE_UNITS, rows)
        refined = Rep(split_unit(BASE_UNITS, PARITY_CELL), rows)
        acc_c, acc_r = accuracy(coarse, test), accuracy(refined, test)
        out[str(count)] = {"accuracy_coarse": round(acc_c, 6),
                           "accuracy_refined": round(acc_r, 6),
                           "gain": round(acc_r - acc_c, 6)}
    return out


def factorial(seeds=(5, 11, 17, 23, 29, 31, 37)) -> dict:
    """A/B/C/D on identical data, plus the two fixed orders E and F for direction."""
    arms = {m: [] for m in ("A", "B", "C", "D", "E", "F")}
    for seed in seeds:
        for m in arms:
            arms[m].append(run_arm(m, seed=seed))

    def mean(m):
        return round(sum(r["utility"] for r in arms[m]) / len(arms[m]), 6)

    U = {m: mean(m) for m in arms}
    dM = U["B"] - U["A"]
    dI = U["C"] - U["A"]
    dMI = U["D"] - U["A"]
    gamma = U["D"] - U["B"] - U["C"] + U["A"]

    predictions = [(t["predicted"], t["realized"]) for r in arms["D"] for t in r["trace"]
                   if t["action"] in ("split", "query")]
    sign_hits = sum(1 for p, r in predictions
                    if (p > 0.02) == (r > 0.0)) if predictions else 0
    switches = sum(1 for r in arms["D"]
                   if len({t["action"] for t in r["trace"]} & {"split", "query"}) == 2)
    stops = sum(1 for r in arms["D"] if any(t["action"] == "stop" for t in r["trace"]))
    return {
        "utility": U,
        "delta_M": round(dM, 6),
        "delta_I": round(dI, 6),
        "delta_MI": round(dMI, 6),
        "interaction_gamma": round(gamma, 6),
        "ceiling_base": 0.875,
        "ceiling_refined": 1.0,
        "hypotheses": {m: sorted({r["hypotheses"] for r in arms[m]}) for m in arms},
        "directional": {"evidence_then_structure": U["E"],
                        "structure_then_evidence": U["F"]},
        "closed_loop": {
            "utility": U["D"],
            "seeds_using_both_processes": switches,
            "seeds_that_stopped_early": stops,
            "prediction_sign_accuracy": round(sign_hits / len(predictions), 6)
            if predictions else None,
            "n_predictions": len(predictions),
        },
        "split_payoff_vs_counterexamples": split_payoff_probe(),
        "per_seed": {m: [r["utility"] for r in arms[m]] for m in arms},
        "spent": {m: arms[m][0]["spent"] for m in arms},
        "runs": {m: arms[m][0] for m in arms},
    }


def architecture_decision(report: dict, min_effect: float = 0.05) -> dict:
    """The three pre-registered outcomes, decided by the numbers and nothing else."""
    dM, dI, gamma = report["delta_M"], report["delta_I"], report["interaction_gamma"]
    both_alone = dM > min_effect and dI > min_effect
    complement = gamma > min_effect
    if both_alone and complement:
        verdict, rationale = "two_independent_processes", (
            "each process pays on its own and the interaction is positive")
    elif complement or max(dM, dI) > min_effect:
        verdict, rationale = "two_processes_one_scorer_disputed", (
            "the pair is worth more than either half, but at least one half is not individually "
            "worth its budget; the process should propose, a shared constraint should select")
    else:
        verdict, rationale = "merge", (
            "neither process pays alone and they do not pay together")
    return {"verdict": verdict, "rationale": rationale, "min_effect": min_effect,
            "delta_M": dM, "delta_I": dI, "gamma": gamma}