"""Generate an ambiguity pair: identical token strings, different gold bracketings.

The point is not to build a harder benchmark. It is to check whether the missing
information is anywhere in the input at all. Two corpora that are byte-identical once
the gold field is removed cannot be told apart by any learner, so a parser that scores
1.000 on one must score 0.000 on the other -- not because it is weak, but because the
surface carries no evidence.

Run: python3 scripts/build_alpha73_ambiguous_pair.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "examples" / "structural_discovery"

OP = "pek"
WORDS = ["alpha", "bravo", "cedar", "delta", "ember", "flint"]


def _right(depth, words):
    if depth == 0:
        return words[0]
    return (words[0], _right(depth - 1, words[1:]))


def _left(depth, words):
    if depth == 0:
        return words[0]
    return (_left(depth - 1, words[:-1]), words[-1])


def _flatten(brackets, out):
    if isinstance(brackets, str):
        out.append(brackets)
        return out
    _flatten(brackets[0], out)
    out.append(OP)
    _flatten(brackets[1], out)
    return out


def main():
    training = []
    for depth in (1, 2):
        for i in range(8):
            words = [WORDS[(depth + i + k) % len(WORDS)] for k in range(depth + 1)]
            brackets = _right(depth, words)
            training.append({"id": f"tr-{len(training):04d}",
                             "tokens": _flatten(brackets, []),
                             "gold_brackets": brackets, "gold_depth": depth})

    holdout = []
    for depth in (2, 3):
        for i in range(6):
            words = [WORDS[(depth * 2 + i + k) % len(WORDS)] for k in range(depth + 1)]
            right = _right(depth, words)
            left = _left(depth, words)
            tokens = _flatten(right, [])
            assert _flatten(left, []) == tokens, "the pair must share the surface string"
            holdout.append({"id": f"ho-{len(holdout):04d}", "tokens": tokens,
                            "gold_brackets": right, "alt_brackets": left,
                            "gold_depth": depth})

    payload = {
        "schema_version": 1,
        "provenance": ("alpha.73 ambiguity pair: every holdout sentence carries two gold "
                       "bracketings over the same token string"),
        "design": {"operator": OP,
                   "training_depths": [1, 2], "holdout_depths": [2, 3],
                   "note": ("gold_brackets and alt_brackets are different trees with identical "
                            "leaves in identical order, so no function of the tokens can "
                            "separate them")},
        "training": training,
        "holdout": holdout,
        "annotation_policy": "both bracketings come from the generator, never from a parser",
    }
    path = OUT / "alpha73_ambiguous_pair.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)} ({len(training)} train / {len(holdout)} holdout)")


if __name__ == "__main__":
    main()