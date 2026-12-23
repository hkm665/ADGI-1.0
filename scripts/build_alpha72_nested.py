"""Generate the alpha.72 nested-structure corpora deterministically.

Two corpora with the same words and the same operator, differing only in how the
generator brackets: right-attaching and left-attaching. That makes the
disambiguation question a controlled comparison instead of a guess.

Training covers depths 1-2 only; holdout covers depths 3-4, which the generator
never showed. Whether the parser covers them is the recursion test.

Run: python3 scripts/build_alpha72_nested.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "examples" / "structural_discovery"

OP = "pek"
WORDS = ["alpha", "bravo", "cedar", "delta", "ember", "flint", "gamma", "hazel"]


def _leaves(depth: int) -> int:
    return depth + 1


def _right(depth: int, words: list[str]) -> object:
    if depth == 0:
        return words[0]
    return (words[0], _right(depth - 1, words[1:]))


def _left(depth: int, words: list[str]) -> object:
    if depth == 0:
        return words[0]
    return (_left(depth - 1, words[:-1]), words[-1])


def _flatten(brackets, op, out):
    if isinstance(brackets, str):
        out.append(brackets)
        return out
    _flatten(brackets[0], op, out)
    out.append(op)
    _flatten(brackets[1], op, out)
    return out


def _rows(direction: str, depths: list[int], per_depth: int):
    rows = []
    cursor = 0
    build = _right if direction == 'right' else _left
    for depth in depths:
        for _ in range(per_depth):
            words = [WORDS[(cursor + i) % len(WORDS)] for i in range(_leaves(depth))]
            cursor += 1
            brackets = build(depth, words)
            tokens = _flatten(brackets, OP, [])
            rows.append({'id': f'{direction}-{depth}-{len(rows):04d}',
                         'tokens': tokens, 'gold_brackets': brackets,
                         'gold_depth': depth})
    return rows


def _write(name, train, holdout, provenance):
    payload = {
        'schema_version': 1,
        'provenance': provenance,
        'design': {'operator': OP, 'vocabulary': len(WORDS),
                   'train_depths': [1, 2], 'holdout_depths': [3, 4],
                   'direction': name.replace('alpha72_nested_', '').replace('.json', '')},
        'training': train,
        'holdout': holdout,
        'annotation_policy': 'gold bracketing comes from the generator, never from a parser',
    }
    path = OUT / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + '\n')
    print(f'wrote {path.relative_to(ROOT)} ({len(train)} train / {len(holdout)} holdout)')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for direction in ('right', 'left'):
        train = _rows(direction, [1, 2], 12)
        holdout = _rows(direction, [3, 4], 6)
        payload_note = (f'alpha.72 nested {direction}-attaching generator; parser induced from '
                        f'depths 1-2, scored on depths 3-4')
        _write(f'alpha72_nested_{direction}.json', train, holdout, payload_note)


if __name__ == '__main__':
    main()