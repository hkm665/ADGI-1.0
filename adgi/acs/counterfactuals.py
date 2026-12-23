"""Signal-breaking manipulations, each with a manipulation check that can fail.

The rule these experiments obey: a strategy dropping to chance proves nothing unless the
evidence it was supposed to use is demonstrably gone, and the statistics it was not supposed
to use are demonstrably still there. So every manipulation returns two things -- the altered
data and a check report -- and a check that fails invalidates the cell instead of scoring it.
"""
from __future__ import annotations

import math
import random
from typing import Callable

from .environment import HYPOTHESES, TRUE_RULE, State, make_corpus


def _counts(rows: list[dict], cell: bool) -> dict:
    out: dict = {}
    for row in rows:
        key = (row["frame"], row["subject"]) if cell else row["y"]
        out[key] = out.get(key, 0) + 1
    return out


def mutual_information(rows: list[dict]) -> float:
    """I(cell ; label) in bits, from the empirical joint of the two."""
    n = len(rows)
    if n == 0:
        return 0.0
    joint, pc, py = {}, {}, {}
    for row in rows:
        c = (row["frame"], row["subject"])
        joint[(c, row["y"])] = joint.get((c, row["y"]), 0) + 1
        pc[c] = pc.get(c, 0) + 1
        py[row["y"]] = py.get(row["y"], 0) + 1
    mi = 0.0
    for (c, y), count in joint.items():
        p = count / n
        mi += p * math.log2(p / ((pc[c] / n) * (py[y] / n)))
    return max(mi, 0.0)


def conditional_entropy_label_given_cell(rows: list[dict]) -> float:
    """H(y | cell): low means a compact rule exists, ~1 bit means there is nothing to find."""
    n = len(rows)
    if n == 0:
        return 0.0
    cells: dict = {}
    for row in rows:
        cells.setdefault((row["frame"], row["subject"]), []).append(row["y"])
    h = 0.0
    for labels in cells.values():
        p = len(labels) / n
        ones = sum(labels) / len(labels)
        if 0 < ones < 1:
            h += p * (-(ones * math.log2(ones) + (1 - ones) * math.log2(1 - ones)))
    return h


def target_decoupling(seed: int, n: int = 320) -> tuple[list[dict], dict, dict]:
    """Break the input-target relation, keep both marginals exactly.

    A plain shuffle is not enough -- it must not move the label histogram or the cell
    histogram, or a signal that merely reads marginal frequencies would look broken for the
    wrong reason. Permuting the existing labels satisfies both by construction.
    """
    rows = make_corpus(n, seed=seed)
    before_mi = mutual_information(rows)
    labels = [row["y"] for row in rows]
    rng = random.Random(seed + 991)
    rng.shuffle(labels)
    shuffled = [dict(row, y=label) for row, label in zip(rows, labels)]
    after_mi = mutual_information(shuffled)
    check = {
        "evidence_broken": after_mi < 0.02,
        "mi_before": round(before_mi, 4),
        "mi_after": round(after_mi, 4),
        "label_marginal_preserved": _counts(rows, False) == _counts(shuffled, False),
        "cell_marginal_preserved": _counts(rows, True) == _counts(shuffled, True),
    }
    check["valid"] = bool(check["evidence_broken"] and check["label_marginal_preserved"]
                          and check["cell_marginal_preserved"] and before_mi > 0.2)
    return shuffled, check, {}


def structure_randomisation(seed: int, n: int = 320) -> tuple[list[dict], dict, dict]:
    """Keep the global label rate and the cell counts, destroy the cell->label rule.

    This is the surrogate-data case: labels are redrawn independently of the cell with the
    same number of positives, so H(y) is untouched while H(y|cell) rises to its maximum.
    """
    rows = make_corpus(n, seed=seed)
    positives = sum(row["y"] for row in rows)
    rng = random.Random(seed + 733)
    labels = [1] * positives + [0] * (len(rows) - positives)
    rng.shuffle(labels)
    surrogate = [dict(row, y=label) for row, label in zip(rows, labels)]
    h_before = conditional_entropy_label_given_cell(rows)
    h_after = conditional_entropy_label_given_cell(surrogate)
    check = {
        "evidence_broken": h_after > 0.9,
        "h_y_given_cell_before": round(h_before, 4),
        "h_y_given_cell_after": round(h_after, 4),
        "positive_rate_preserved": abs(sum(r["y"] for r in rows) / len(rows)
                                       - sum(r["y"] for r in surrogate) / len(surrogate)) < 1e-9,
        "cell_counts_preserved": _counts(rows, True) == _counts(surrogate, True),
    }
    check["valid"] = bool(check["evidence_broken"] and check["h_y_given_cell_before"] < 0.4
                          and check["positive_rate_preserved"] and check["cell_counts_preserved"])
    return surrogate, check, {}


def disagreement_removal_v2(seed: int, n: int = 320) -> tuple[list[dict], dict]:
    """Concentrate the posterior, then offer candidates that cannot separate anything.

    The state is first given noise-free evidence from all four cells, which leaves one table
    with almost all the posterior mass. Every remaining candidate then receives the same
    prediction from every hypothesis that still matters, so no query can distinguish them and
    an information-gain order has nothing to rank. Abstaining is then the only honest answer;
    picking the argmax of a flat surface would be a fabricated decision.
    """
    rows = make_corpus(n, seed=seed)
    clean = []
    for cell in ((0, 0), (0, 1), (1, 0), (1, 1)):
        members = [r for r in rows if (r["frame"], r["subject"]) == cell][:5]
        clean.extend([dict(r, y=HYPOTHESES[TRUE_RULE](r)) for r in members])
    state = State()
    for row in clean:
        state.add(row)
    weights = state.weights()
    mass = max(weights.values())
    survivors = [name for name, w in weights.items() if w > 0.1]
    spread = 0
    for name in survivors:
        if name == survivors[0]:
            continue
        spread = max(spread, 1 if any(HYPOTHESES[name](r) != HYPOTHESES[survivors[0]](r)
                                      for r in rows) else 0)
    check = {
        "evidence_broken": spread == 0 and mass >= 0.99,
        "survivors": survivors,
        "map_mass": round(mass, 4),
        "survivor_disagreement": spread,
        "observations_used": len(clean),
    }
    check["valid"] = bool(check["evidence_broken"] and len(clean) >= 20)
    return rows, check, {"pre_observations": clean}


MANIPULATIONS: dict[str, Callable[..., tuple[list[dict], dict]]] = {
    "E_target_decoupled": target_decoupling,
    "M_structure_randomised": structure_randomisation,
    "I_disagreement_removed": disagreement_removal_v2,
}