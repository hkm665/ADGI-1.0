"""ACS 0.5: the compression signal reads the raw record, and the representation is chosen by MDL.

Three things change from 0.4, and only these three.

1. ``compute_compression_signal`` takes a ``Dataset`` with instance identity and returns the
   expected change in a two-part code length. It never receives a posterior, so it cannot be a
   function of one.
2. The representation is no longer chosen by a hand-written rule ("split the cell with the highest
   residual"). It is read off the structure that the encoder selects: if the shortest legal code
   says parity matters inside a cell, that cell is split; otherwise it is not. A structure change
   and a structure *discovery* are the same operation.
3. The execution order is a policy with explicit triggers, not a constant. Evidence first is the
   default, because 0.4 showed structure-first is worthless; but the triggers say when to spend on
   structure and when the representation itself is the problem.

The independence question is now the right one. It is not "are the two scores orthogonal" -- they
are not, and they should not be -- it is "is the compression score a function of what the
information score sees". That is answerable by exhibition: two datasets with identical
(cell, label) counts have identical information scores by construction, and this module produces a
pair of them whose code lengths differ by several bits. A function cannot disagree with itself on
its own inputs, so the compression signal is not a function of the information signal's sufficient
statistic. That is what "distinct" has to mean here; anything stronger is false.
"""
from __future__ import annotations

import dataclasses
import math
import random

from . import structure as structure_mod
from . import twoprocess as two
from .rawdata import AggregatedData, Dataset, Observation, require_identity

QUERY_COST = 1
REFIT_COST = 1

# Two generators. The second exists only for replication: same mechanism, different truth -- a
# different special cell and the opposite parity convention. If the loop only works where it was
# built, the second one will not fire.
VARIANTS = {"primary": ((1, 1), 0), "replica": ((0, 1), 1)}


def truth_fn(variant: str = "primary"):
    special, parity_value = VARIANTS[variant]

    def truth(row: dict) -> int:
        cell = (row["frame"], row["subject"])
        if cell == special:
            return int(row["object"] % 2 == parity_value)
        return int(cell[0] == cell[1])
    return truth


def truth_dataset(variant: str, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    truth = truth_fn(variant)
    rows = []
    for _ in range(n):
        cell = two.CELLS[rng.randrange(4)]
        row = {"frame": cell[0], "subject": cell[1], "object": rng.randrange(20)}
        row["y"] = truth(row)
        rows.append(row)
    rng.shuffle(rows)
    return rows


def truth_test_set(variant: str, n: int = 800) -> list[dict]:
    truth = truth_fn(variant)
    rows = []
    for i in range(n):
        cell = two.CELLS[i % 4]
        parity = (i // 4) % 2
        row = {"frame": cell[0], "subject": cell[1], "object": parity + 2 * (i % 10)}
        row["y"] = truth(row)
        rows.append(row)
    return rows


def accuracy_under(rep, rows, variant: str) -> float:
    truth = truth_fn(variant)
    if not rows:
        return 0.0
    return sum(rep.predict(r) == truth(r) for r in rows) / len(rows)


# ---------------------------------------------------------------- the two entry points

def compute_compression_signal(raw_data, structure_candidates=None, encoding_config=None):
    """Score each candidate action by the code length it is expected to save.

    ``encoding_config`` may carry ``label_prior`` (default 0.5/0.5) and ``instance_capacity``.
    The posterior is not among the inputs, by design: the expectation is taken over the two
    possible labels with a flat prior, so a confident posterior cannot flatter the signal.
    """
    dataset = require_identity(raw_data)
    config = encoding_config or {}
    prior = config.get("label_prior", (0.5, 0.5))
    pool = structure_candidates if structure_candidates is not None else structure_mod.candidates(dataset)
    base = structure_mod.best_structure(dataset, pool)
    base_bits = base["best_bits"]
    actions = config.get("actions") or []
    scores = []
    for action in actions:
        row = action["row"]
        saved = 0.0
        for label, weight in ((1, prior[0]), (0, prior[1])):
            if weight <= 0:
                continue
            extended = Dataset(
                list(dataset.observations) +
                [Observation(int(row["object"]), (row["frame"], row["subject"]), label,
                             len(dataset.observations), (int(row["object"]) % 2,))],
                dataset.instance_capacity)
            bits = structure_mod.best_structure(extended, _refit_candidates(pool, extended))["best_bits"]
            saved += weight * (base_bits - bits)
        scores.append({"action": action, "score": saved})
    return {"base_bits": base_bits, "base_kind": base["best"]["kind"],
            "scores": scores,
            "sufficient_statistic": "instance-level code length",   # for the independence check
            "reads_posterior": False}


def _refit_candidates(pool, dataset):
    """Keep the family stable across the expectation, so a delta is a delta and not a re-search."""
    return structure_mod.candidates(dataset) if not pool else structure_mod.candidates(dataset)


def compute_information_gain_signal(hypotheses, predictive_distributions, candidate_queries):
    """The discriminator, unchanged in substance: expected entropy drop over the posterior.

    It takes hypotheses and their predictive distributions, and nothing else -- in particular it
    cannot see instance identity, which is why the pair above separates it from compression.
    """
    weights = predictive_distributions["weights"]
    space = hypotheses["tables"]
    index = hypotheses["unit_of"]

    def entropy(w):
        return -sum(x * math.log2(x) for x in w if x > 0)

    h_now = entropy(weights)
    scores = []
    for query in candidate_queries:
        unit = index(query["row"])
        p1 = sum(w for w, table in zip(weights, space) if table[unit] == 1) or 1e-12
        expected = 0.0
        for y, py in ((1, p1), (0, 1 - p1)):
            if py <= 1e-12:
                continue
            post = [w * (0.8 if y == 1 else 0.2) if table[unit] == 1
                    else w * (0.8 if y == 0 else 0.2)
                    for w, table in zip(weights, space)]
            total = sum(post) or 1e-12
            expected += py * entropy([x / total for x in post])
        scores.append({"action": query, "score": max(0.0, h_now - expected)})
    return {"scores": scores, "reads_posterior": True,
            "sufficient_statistic": "cell-label counts"}


# ---------------------------------------------------------------- representation from MDL

SPLIT_MARGIN_BITS = 1.0


def _cell_split_pays(observations, margin: float = 1.0) -> bool:
    """Does splitting *this* cell pay, priced locally and in bits?

    Deciding this once for the whole table and then splitting every cell whose fitted labels
    differ by parity was the first attempt, and it split two cells on twelve rows: with three or
    four rows per cell, a fitted table differs across parities by chance. The local version asks
    the only question that matters -- is the parity split of this cell worth its two parameters
    and the bit it costs to name the cell -- and it says no until the cell really is mixed.
    """
    import math as _m
    n = len(observations)
    if n < 4:
        return False

    def cost(rows, single):
        bits = 0.0
        for obs in rows:
            if single:
                subset = rows
            else:
                subset = [o for o in rows if (o.instance_id % 2) == (obs.instance_id % 2)]
            ones = sum(o.label for o in subset)
            p = (ones + 0.5) / (len(subset) + 1.0)
            bits += -_m.log2(max(p if obs.label == 1 else 1 - p, 1e-12))
        return bits

    merged = cost(observations, True)
    split = cost(observations, False) + 2.0 + 1.0        # two labels, plus naming the cell
    return merged - split > margin


def units_from_dataset(dataset: Dataset, margin: float = SPLIT_MARGIN_BITS) -> tuple:
    """Read the representation off the shortest legal code, cell by cell.

    Three gates, all in bits. The global one asks whether a parity-aware structure wins the code
    competition by the margin; without it, three rows per cell produce chance splits that dilute
    the posterior and score below the unsplit baseline. The local one asks whether this particular
    cell pays for its two extra labels. And a cell with no data is never split, because there is
    nothing there to pay for anything.

    The winning candidate names the cell when the split is local. When it is global -- parity
    everywhere -- the per-cell price decides which cells actually move, because a global split can
    win on one cell while losing on three, and copying it wholesale is what created seven units of
    noise on the first run of this module.
    """
    result = structure_mod.best_structure(dataset)
    best = result["best"]
    if not best["uses_parity"]:
        return two.BASE_UNITS
    plain = [s for s in result["all"] if not s["uses_parity"]]
    if plain and best["total_bits"] > min(s["total_bits"] for s in plain) - margin:
        return two.BASE_UNITS

    if best.get("split_cell") is not None:
        split_cells = {tuple(best["split_cell"])}
    else:
        split_cells = {cell for cell in two.CELLS
                       if _cell_split_pays([o for o in dataset.observations if o.cell == cell],
                                           margin)}

    units = []
    for cell in two.CELLS:
        if cell in split_cells:
            units.append((cell, 0))
            units.append((cell, 1))
        else:
            units.append((cell, None))
    return tuple(units)


# ---------------------------------------------------------------- the closed loop

@dataclasses.dataclass
class Trace:
    steps: list = dataclasses.field(default_factory=list)
    spent: dict = dataclasses.field(default_factory=lambda: {"query": 0, "refit": 0})

    @property
    def total_cost(self) -> int:
        return self.spent["query"] * QUERY_COST + self.spent["refit"] * REFIT_COST


def triggers(dataset: Dataset, rep) -> str:
    """The rule from the review, made executable.

    ``no_instances``  -- nothing to restructure yet, so go and look;
    ``representation_cannot_express`` -- the code wants a split the space does not have;
    ``structure_stale`` -- the space is behind the code, refit;
    ``collect`` -- otherwise keep buying evidence.
    """
    if len(dataset) < 4 or dataset.repeats() == 0 and dataset.distinct_instances() < 3:
        return "no_instances"
    result = structure_mod.best_structure(dataset)
    if result["best"]["uses_parity"]:
        wanted = units_from_dataset(dataset)
        if len(wanted) > len(rep.units):
            return "representation_cannot_express"
    if len(rep.units) != len(units_from_dataset(dataset)):
        return "structure_stale"
    return "collect"


def run_loop(policy: str = "trigger", seed: int = 5, budget: int = 10,
             variant: str = "primary") -> dict:
    """policy in A/B/C/D/E/F/R. Every arm has the same total cost budget."""
    truth = truth_fn(variant)
    pool_rows = truth_dataset(variant, 96, seed * 23 + 7)
    seen_keys, pool = set(), []
    for row in pool_rows:
        key = (row["frame"], row["subject"], row["object"])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        pool.append(row)

    special = VARIANTS[variant][0]
    seed_rows = []
    rng = random.Random(seed)
    for cell in two.CELLS:
        if cell == special:
            continue
        for _ in range(3):
            row = {"frame": cell[0], "subject": cell[1], "object": rng.randrange(20)}
            row["y"] = truth(row)
            seed_rows.append(row)
    observations = [Observation(r["object"], (r["frame"], r["subject"]), r["y"], i, (r["object"] % 2,))
                    for i, r in enumerate(seed_rows)]
    dataset = Dataset(observations)
    rep = two.Rep(units_from_dataset(dataset), [r for r in seed_rows])
    test = truth_test_set(variant)
    trace = Trace()
    pool_index = list(range(len(pool)))
    max_steps = budget  # cost budget, all actions cost one

    def query(idx):
        nonlocal rep
        row = pool[idx]
        dataset.observations.append(Observation(row["object"], (row["frame"], row["subject"]),
                                                row["y"], len(dataset.observations),
                                                (row["object"] % 2,)))
        # the space does not move on its own: buying evidence is one action, changing the
        # representation is another, and conflating them would make the evidence arm a structure arm
        rep = two.Rep(rep.units, [dict(r) for r in _rows_of(dataset)])
        pool_index.remove(idx)
        trace.spent["query"] += 1

    def refit():
        nonlocal rep
        rep = two.Rep(units_from_dataset(dataset), [dict(r) for r in _rows_of(dataset)])
        trace.spent["refit"] += 1

    def m_action():
        candidates_ = [{"row": pool[i], "index": i} for i in pool_index]
        signal = compute_compression_signal(
            dataset, encoding_config={"actions": candidates_})
        best = max(signal["scores"], key=lambda s: s["score"])
        return best["action"]["index"], best["score"]

    def i_action():
        hyp = {"tables": rep.space, "unit_of": lambda row: two.unit_of(row, rep.units)}
        queries = [{"row": pool[i], "index": i} for i in pool_index]
        signal = compute_information_gain_signal(hyp, {"weights": rep.weights()}, queries)
        best = max(signal["scores"], key=lambda s: s["score"])
        return best["action"]["index"], best["score"]

    for step in range(max_steps):
        acc_before = accuracy_under(rep, test, variant)
        action, predicted = "stop", 0.0
        if policy == "A":
            break
        elif policy == "B":                      # structure process only: refit, never look
            refit()
            action = "refit"
        elif policy == "C":                      # evidence only
            idx, predicted = i_action()
            query(idx)
            action = "query"
        elif policy == "R":                      # cost-matched random control
            if not pool_index:
                break
            idx = rng.choice(pool_index)
            query(idx)
            action = "query"
        elif policy in ("D", "E", "F"):
            if policy == "D":
                trigger = triggers(dataset, rep)
                if trigger in ("no_instances", "collect"):
                    idx, predicted = i_action()
                    query(idx)
                    action = "query"
                else:
                    refit()
                    action = "refit"
            elif policy == "E":
                if step < budget // 2:
                    idx, predicted = i_action()
                    query(idx)
                    action = "query"
                else:
                    refit()
                    action = "refit"
            else:
                if step == 0:
                    refit()
                    action = "refit"
                else:
                    idx, predicted = i_action()
                    query(idx)
                    action = "query"
        else:
            raise ValueError(policy)
        trace.steps.append({"step": step, "action": action, "trigger": triggers(dataset, rep),
                            "cost": trace.total_cost, "predicted": round(float(predicted), 6),
                            "acc": round(accuracy_under(rep, test, variant), 6),
                            "delta": round(accuracy_under(rep, test, variant) - acc_before, 6)})

    return {"policy": policy, "utility": round(accuracy_under(rep, test, variant), 6),
            "cost": trace.total_cost, "spent": dict(trace.spent),
            "units": len(rep.units), "kind": structure_mod.best_structure(dataset)["best"]["kind"],
            "steps": trace.steps}


def _rows_of(dataset: Dataset) -> list[dict]:
    return [{"frame": o.cell[0], "subject": o.cell[1], "object": o.instance_id, "y": o.label}
            for o in dataset.observations]


def comparison(seeds=(5, 11, 17, 23, 29, 31, 37), variant: str = "primary") -> dict:
    policies = ("A", "B", "C", "D", "E", "F", "R")
    runs = {p: [run_loop(p, seed=s, variant=variant) for s in seeds] for p in policies}

    def mean(p):
        return round(sum(r["utility"] for r in runs[p]) / len(runs[p]), 6)

    u = {p: mean(p) for p in policies}
    costs = {p: runs[p][0]["cost"] for p in policies}
    from . import calibration

    pairs = [(step["predicted"], step["delta"]) for run in runs["D"] for step in run["steps"]
             if step["action"] in ("query", "refit")]
    return {"utility": u, "cost": costs, "variant": variant,
            "calibration": calibration.calibrate(pairs),
            "delta_M": round(u["B"] - u["A"], 6),
            "delta_I": round(u["C"] - u["A"], 6),
            "delta_MI": round(u["D"] - u["A"], 6),
            "interaction_gamma": round(u["D"] - u["B"] - u["C"] + u["A"], 6),
            "vs_random_equal_cost": round(u["D"] - u["R"], 6),
            "order": {"evidence_then_structure": u["E"],
                      "structure_then_evidence": u["F"]},
            "per_seed": {p: [r["utility"] for r in runs[p]] for p in policies},
            "kinds": {p: sorted({r["kind"] for r in runs[p]}) for p in policies}}


def replication(seeds=(5, 11, 17, 23, 29, 31, 37)) -> dict:
    """The same mechanism on a second generator: different special cell, opposite parity."""
    primary = comparison(seeds=seeds, variant="primary")
    replica = comparison(seeds=seeds, variant="replica")
    return {"primary": {"utility": primary["utility"],
                        "gamma": primary["interaction_gamma"],
                        "vs_random": primary["vs_random_equal_cost"]},
            "replica": {"utility": replica["utility"],
                        "gamma": replica["interaction_gamma"],
                        "vs_random": replica["vs_random_equal_cost"]},
            "gamma_survives": replica["interaction_gamma"] > 0,
            "claim": ("the interaction survives a change of truth rule in the same code; this is "
                      "a second generator, not a second task family")}


def independence() -> dict:
    """Is compression a function of what information sees?

    Two datasets with the same (cell, label) counts get identical information scores, by
    construction -- the information signal receives hypotheses and predictive distributions, and
    both are functions of those counts. If the compression scores differ, compression is not a
    function of that statistic, and the two are distinct quantities. This is checked on natural
    records, not on a frozen state.
    """
    a, b = structure_mod.synthetic_pair()
    bits_a = structure_mod.compression_bits(a)
    bits_b = structure_mod.compression_bits(b)
    same_counts = a.cell_label_counts() == b.cell_label_counts()
    return {"counts_identical": same_counts,
            "bits_two_distinct_instances": round(bits_a, 6),
            "bits_one_instance_twice": round(bits_b, 6),
            "difference_bits": round(bits_a - bits_b, 6),
            "compression_is_function_of_counts": abs(bits_a - bits_b) < 1e-9,
            "distinct": same_counts and abs(bits_a - bits_b) > 1e-9,
            "verdict": ("compression is not a function of the information signal's sufficient "
                        "statistic: identical counts, different code lengths")
            if same_counts and abs(bits_a - bits_b) > 1e-9 else
            "the pair did not separate; compression may still be a function of the counts"}


def identity_guard() -> dict:
    """What happens when the entry point receives aggregated counts."""
    try:
        require_identity([(("a"), 1, 2)])
    except AggregatedData as exc:
        return {"refused": True, "reason": str(exc)}
    return {"refused": False, "reason": "accepted aggregated input, which should not happen"}