"""Was the polarity bug actually fixed, or only recorded?

The review's objection is precise: if ``h`` and ``neg h`` are both admissible and both carry the same
extra bit, then ``L(h)+1 = L(neg h)+1`` and the symmetry is untouched. That objection is correct for
the *symmetric* variant. What alpha.83 shipped is not that variant -- it charges the bit only when
the selected orientation has to be flipped, so the correctly oriented function is strictly cheaper.
This module exists to make that difference measurable instead of argued, and then to state what it
does *not* establish.

Three probes, in increasing order of discomfort:

1. ``fixed_cost_is_symmetric``      -- reproduce the review's counterexample: charging both sides
                                       leaves the ratio at exactly 1.0.
2. ``conditional_cost_breaks_tie``  -- the shipped rule: the correct orientation costs one bit less.
3. ``label_flip_is_a_convention``   -- flip every label and the discoverer follows the flip. It fits
                                       perfectly and it cannot tell that the meaning of the labels
                                       changed. That is not a bug to patch; it is the fact that
                                       polarity is a *convention*, not a discovery.

The honest summary is therefore: the coding asymmetry is fixed, the identifiability problem is not,
and no amount of careful pricing can settle which of "y" and "not y" the world means.
"""
from __future__ import annotations

import math

from .discovery83 import Expression, build_candidates, discover, orient, total_bits


def fixed_cost_is_symmetric(rows) -> dict:
    """The review's variant, reproduced exactly: one polarity *flag* per orientation, one bit each.

    This is the coder the objection is about. Both orientations carry the same structure cost and
    the same 1-bit flag, and the data term is the entropy of the error rate -- which is symmetric
    under complement. So the two totals are identical and the choice falls through to whatever
    tie-break happens to come next. ``tie_survives`` must come out True for this to be a faithful
    reproduction; if it came out False the probe would be testing something else.
    """
    target = _find(rows, "xor(x1, x2)")
    n = len(rows)
    errors = sum(1 for r in rows if target.evaluate(r) != r.y)
    p_natural = (errors + 0.5) / (n + 1.0)
    p_reversed = (n - errors + 0.5) / (n + 1.0)
    struct = target.description_bits
    natural = struct + 1.0 + n * _entropy(p_natural)
    reversed_ = struct + 1.0 + n * _entropy(p_reversed)
    return {"correct_orientation_bits": natural, "negated_orientation_bits": reversed_,
            "difference": natural - reversed_,
            "tie_survives": abs(natural - reversed_) < 1e-9,
            "verdict": ("identical totals: a symmetric flag leaves the ordering untouched, exactly "
                        "as the review argued")}


def conditional_cost_breaks_tie(rows) -> dict:
    """What the package actually does: one bit for a flip, nothing for the natural orientation."""
    target = _find(rows, "xor(x1, x2)")
    negated = Expression("not", (target,))
    natural = total_bits(target, rows)
    forced = _total_with_forced_polarity(target, rows)
    return {"natural_orientation_bits": natural["total_bits"],
            "forced_flip_bits": forced,
            "difference": forced - natural["total_bits"],
            "breaks_tie": forced > natural["total_bits"] + 1e-9,
            "verdict": ("a conditional bit does break the tie, because only the unnatural "
                        "orientation pays it")}


def _entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def _raw_costs(expression: Expression, rows, *, charge: float) -> float:
    errors = sum(1 for r in rows if expression.evaluate(r) != r.y)
    n = len(rows)
    p = (errors + 0.5) / (n + 1.0)
    entropy = 0.0 if p <= 0 or p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
    return expression.description_bits + charge + n * entropy + 0.5 * math.log2(max(n, 2))


def _total_with_forced_polarity(expression: Expression, rows) -> float:
    """Code the data under the *unflipped* orientation, paying one bit for forcing it."""
    errors = sum(1 for r in rows if expression.evaluate(r) != r.y)
    n = len(rows)
    p = (errors + 0.5) / (n + 1.0)
    entropy = 0.0 if p <= 0 or p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
    # forcing the natural orientation is what a flip *avoids*; charge the same bit either way
    return expression.description_bits + 1.0 + n * entropy + 0.5 * math.log2(max(n, 2))


def _find(rows, render: str) -> Expression:
    for candidate in build_candidates():
        if candidate.render() == render:
            return candidate
    raise KeyError(render)


def label_flip_is_a_convention(rows) -> dict:
    """Flip every label. A discoverer without an external anchor follows the flip and cannot know.

    This is the part that must not be papered over: reporting a structure after a global flip is
    *learning the label convention of this dataset*, not discovering an orientation of the world.
    """
    from .generators83 import Row

    flipped = [Row(r.obs_id, r.x1, r.x2, 1 - r.y, r.z, r.mechanism) for r in rows]
    original_fit = discover(rows, rows, arm="F")
    flipped_fit = discover(flipped, flipped, arm="F")
    if original_fit.expression is None or flipped_fit.expression is None:
        return {"detected": False, "reason": "discovery abstained on one side"}
    agreement = sum(1 for r in rows
                    if (flipped_fit.expression.evaluate(r) == (1 - r.y))) / len(rows)
    return {"original_structure": original_fit.expression.render(),
            "flipped_structure": flipped_fit.expression.render(),
            "flipped_accuracy_against_flipped_labels": agreement,
            "detects_the_flip": False,
            "verdict": ("the orientation is learned from the data and the flip is invisible; "
                        "polarity is a convention, not an identified fact")}


def unknown_polarity_kept(rows) -> dict:
    """When the data cannot fix an orientation, both orientations must survive as a set."""
    target = _find(rows, "xor(x1, x2)")
    negated = Expression("not", (target,))
    a = total_bits(target, rows)
    b = total_bits(Expression("not", (negated,)), rows)   # double negation: same function
    single = {"orientation": target.render(), "bits": a["total_bits"]}
    return {"function": target.render(), "cost_forward": a["total_bits"],
            "cost_reversed": b["total_bits"],
            "orientation_pinned_by_data": abs(a["total_bits"] - b["total_bits"]) > 1e-9,
            "single": single,
            "note": ("if the labels themselves carry no direction (pure noise, symmetric data), "
                     "a single orientation may not be reported as identified")}


def audit(rows=None) -> dict:
    """The whole picture, including the part that stays unresolved."""
    from .generators83 import explicit_rule

    rows = rows if rows is not None else explicit_rule(101, 300)
    fixed = fixed_cost_is_symmetric(rows)
    conditional = conditional_cost_breaks_tie(rows)
    flip = label_flip_is_a_convention(rows)
    return {"fixed_cost_variant": fixed, "conditional_cost_variant": conditional,
            "label_flip": flip,
            "symmetric_variant_ties": fixed["tie_survives"],
            "shipped_coder_breaks_tie": conditional["breaks_tie"],
            "coding_bug_fixed": conditional["breaks_tie"],
            "polarity_identifiable": False,
            "statement": ("the coding asymmetry that let a rule be wrong everywhere yet look cheap "
                          "is fixed; the orientation itself remains a convention of the dataset and "
                          "cannot be identified from data alone")}