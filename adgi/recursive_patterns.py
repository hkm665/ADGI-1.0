"""Depth-bounded recursive structure over induced flat patterns.

alpha.71 could only place slots inside a fixed-width window. A window position
cannot hold *another* structure, so nothing that nests can be represented. This
module adds exactly one thing: a slot may be filled by a span that is itself
derived from a production, up to a depth limit.

The grammar is not hand-written. It is read off an induced flat pattern: a
three-token pattern whose middle position is a literal and whose two remaining
positions are slots is exactly the production ``R -> R <literal> R``. That is a
genuine recursive rule, and it is what a phrase like ``a P b P c`` needs.

What this module deliberately does *not* claim:

* It does not resolve ambiguity. An ``R -> R P R`` grammar with n words has
  Catalan(n-1) parses; the bracketing is not in the tokens.
* It does not learn a preference between bracketings from structure alone. A
  tie-break rule is a convention, and the module reports which convention it
  used instead of pretending the data chose it.
"""
from __future__ import annotations

from itertools import product
from typing import Any

from .abstract_patterns import induce_abstract_patterns

MAX_PARSES = 20000


class RecursivePatternError(ValueError):
    pass


def catalan(n: int) -> int:
    """Number of binary bracketings of n+1 leaves."""
    if n < 0:
        raise RecursivePatternError("n must be non-negative")
    out = 1
    for i in range(n):
        out = out * 2 * (2 * i + 1) // (i + 2)
    return out


def induce_recursive_grammar(dataset: dict[str, Any], *, min_support: int = 2,
                             max_window: int = 3, min_fixed: int = 1) -> dict[str, Any]:
    """Derive a binary recursive production from the dominant flat pattern.

    Only patterns of the form ``<slot> <literal> <slot>`` are eligible: they are
    the ones whose literal can act as a binary operator between two structures.
    """
    model = induce_abstract_patterns(dataset, min_support=min_support, max_slots=2,
                                     min_fixed=min_fixed, max_window=max_window)
    candidates = []
    for p in model['patterns']:
        if p['width'] != 3:
            continue
        kinds = [item['kind'] for item in p['pattern']]
        if kinds != ['slot', 'literal', 'slot']:
            continue
        candidates.append(p)
    if not candidates:
        raise RecursivePatternError(
            'no pattern of the form <slot> <literal> <slot> was induced; '
            'a recursive production needs a binary operator between two structures')
    candidates.sort(key=lambda p: (-p['support'], p['pattern'][1]['value']))
    best = candidates[0]
    return {
        'schema_version': 1,
        'operator': best['pattern'][1]['value'],
        'support': best['support'],
        'production': 'R -> R <op> R | W',
        'eligible_patterns': len(candidates),
        'flat_pattern_count': len(model['patterns']),
        'source_model_fingerprint': model.get('model_fingerprint'),
    }


def parse_recursive(tokens: list[str], grammar: dict[str, Any], *, max_depth: int = 3,
                    limit: int = MAX_PARSES) -> dict[str, Any]:
    """Chart-parse ``tokens`` with ``R -> R op R | W``, bounded by nesting depth.

    ``max_depth`` counts nested R-nodes below the root: depth 1 is a flat triple,
    depth 2 allows one operand to be a triple itself.
    """
    if not isinstance(tokens, list) or not tokens:
        raise RecursivePatternError('tokens must be a non-empty list')
    op = grammar.get('operator')
    if not op:
        raise RecursivePatternError('grammar requires an operator')
    n = len(tokens)
    # chart[i][j] = list of (depth, bracket) for span [i, j)
    chart: dict[tuple[int, int], list[tuple[int, Any]]] = {}

    def items(i: int, j: int) -> list[tuple[int, Any]]:
        key = (i, j)
        if key in chart:
            return chart[key]
        out: list[tuple[int, Any]] = []
        if j == i + 1:
            out.append((0, tokens[i]))
        elif j > i + 1:
            for k in range(i + 1, j - 1):
                if tokens[k] != op:
                    continue
                for dl, left in items(i, k):
                    for dr, right in items(k + 1, j):
                        depth = 1 + max(dl, dr)
                        if depth > max_depth:
                            continue
                        out.append((depth, (left, right)))
                        if len(out) >= limit:
                            break
                    if len(out) >= limit:
                        break
                if len(out) >= limit:
                    break
        chart[key] = out
        return out

    parses = items(0, n)
    leaves = sum(1 for t in tokens if t != op)
    return {
        'tokens': tokens,
        'leaf_count': leaves,
        'parse_count': len(parses),
        'max_depth_used': max((d for d, _ in parses), default=0),
        'catalan_expected': catalan(max(leaves - 1, 0)),
        'parses': [b for _, b in parses],
        'truncated': len(parses) >= limit,
    }


def canonical_bracketing(tokens: list[str], grammar: dict[str, Any], *, max_depth: int = 3,
                         strategy: str = 'right') -> dict[str, Any] | None:
    """Pick one parse deterministically.

    ``strategy='right'`` attaches to the right (the split is the leftmost legal
    operator), ``'left'`` attaches to the left. Both are conventions; neither is
    learned, and the caller must say which one it used.
    """
    if strategy not in ('right', 'left'):
        raise RecursivePatternError("strategy must be 'right' or 'left'")
    op = grammar['operator']
    n = len(tokens)
    memo: dict[tuple[int, int], Any] = {}

    def build(i: int, j: int, depth: int) -> Any:
        if j == i + 1:
            return tokens[i]
        if depth > max_depth:
            return None
        order = range(i + 1, j - 1) if strategy == 'right' else range(j - 2, i, -1)
        for k in order:
            if tokens[k] != op:
                continue
            left = build(i, k, depth + 1)
            if left is None:
                continue
            right = build(k + 1, j, depth + 1)
            if right is None:
                continue
            return (left, right)
        return None

    return {'brackets': build(0, n, 1), 'strategy': strategy}


def _normalise(brackets: Any) -> Any:
    """JSON round-trips turn tuples into lists; compare in one canonical form."""
    if isinstance(brackets, (list, tuple)):
        return tuple(_normalise(x) for x in brackets)
    return brackets


def _leaves(brackets: Any) -> list[str]:
    if isinstance(brackets, str):
        return [brackets]
    return _leaves(brackets[0]) + _leaves(brackets[1])


def evaluate_recursive(dataset: dict[str, Any], grammar: dict[str, Any], *,
                       max_depth: int = 3, strategy: str = 'right') -> dict[str, Any]:
    """Compare the parser against gold bracketings supplied by the generator."""
    rows = dataset.get('holdout') if isinstance(dataset, dict) else None
    if not isinstance(rows, list) or not rows:
        raise RecursivePatternError('holdout is required')
    gold_in_set = 0
    canonical_hits = 0
    depths: dict[int, dict[str, int]] = {}
    cases = []
    for r in rows:
        gold = r.get('gold_brackets')
        if gold is None:
            raise RecursivePatternError('holdout rows require gold_brackets')
        parsed = parse_recursive(r['tokens'], grammar, max_depth=max_depth)
        chosen = canonical_bracketing(r['tokens'], grammar, max_depth=max_depth, strategy=strategy)
        target = _normalise(gold)
        in_set = any(_normalise(p) == target for p in parsed['parses'])
        hit = chosen is not None and _normalise(chosen['brackets']) == target
        gold_in_set += in_set
        canonical_hits += hit
        d = r.get('gold_depth', 1)
        slot = depths.setdefault(d, {'n': 0, 'in_set': 0, 'canonical': 0, 'parses': 0, 'catalan': 0})
        slot['n'] += 1
        slot['in_set'] += in_set
        slot['canonical'] += hit
        slot['parses'] += parsed['parse_count']
        slot['catalan'] += parsed['catalan_expected']
        cases.append({'id': r.get('id'), 'depth': d, 'in_parse_set': in_set,
                      'canonical_match': hit, 'parse_count': parsed['parse_count'],
                      'catalan': parsed['catalan_expected']})
    n = len(rows)
    by_depth = {str(d): {'examples': v['n'],
                         'gold_in_parse_set': round(v['in_set'] / v['n'], 4),
                         'canonical_match': round(v['canonical'] / v['n'], 4),
                         'mean_parse_count': round(v['parses'] / v['n'], 3),
                         'catalan_expected': round(v['catalan'] / v['n'], 3)}
                for d, v in sorted(depths.items())}
    return {
        'examples': n,
        'operator': grammar.get('operator'),
        'max_depth': max_depth,
        'strategy': strategy,
        'gold_in_parse_set': round(gold_in_set / n, 4),
        'canonical_match': round(canonical_hits / n, 4),
        'by_depth': by_depth,
        'gold_used_for_learning': False,
        'cases': cases,
    }