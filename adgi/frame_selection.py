"""Choosing how to name a frame, without looking at the test set.

alpha.75 showed that the same classes transfer or vanish depending on whether a frame is
named by its words, by where its slots sit, or by something coarser -- and that nothing in
the package chose between those. This module makes the choice explicit and auditable.

The criteria below are fixed before any of them is evaluated, in this order:

C1 the key must yield at least two classes (otherwise there is nothing to transfer);
C2 the key must be invariant when every word in the corpus is renamed -- structure that
   survives a change of vocabulary cannot be built out of words;
C3 of the survivors, prefer the higher accuracy on the development rows;
C4 then prefer the coarser key (fewer distinct frame identities);
C5 then prefer the simpler key (fewer components).

C2 is the one that matters. It removes the literal key on evidence rather than on taste,
by applying a surface change that preserves structure and asking which names refuse to
notice. What it cannot do is prove the survivor is the right level: several keys survive
the rename and tie on the development rows, and this is reported rather than hidden.
"""
from __future__ import annotations

from typing import Any, Iterable

from .abstract_patterns import AbstractPatternError, induce_abstract_patterns
from .lexical_classes import (
    _anchor_ordinal,
    _frame_key_of,
    _ordinal_index,
    _row_cell,
    evaluate_joint_transfer,
    induce_joint_fill_classes,
)

CANDIDATES: tuple[str, ...] = ('literal', 'layout', 'width', 'gaps', 'shape')
PARAMS = dict(min_support=5, max_slots=4, min_fixed=2, max_window=10)


def rename_tokens(rows: Iterable[dict[str, Any]], prefix: str = 'r') -> list[dict[str, Any]]:
    """Bijectively rename every token, preserving all identity and difference structure."""
    rows = list(rows)
    vocabulary = sorted({token for row in rows for token in row['tokens']})
    mapping = {token: f'{prefix}{i:03d}' for i, token in enumerate(vocabulary)}
    out = []
    for row in rows:
        new = dict(row)
        new['tokens'] = [mapping[token] for token in row['tokens']]
        out.append(new)
    return out


def _keys_for_rows(model: dict[str, Any], rows: list[dict[str, Any]], frame_key: str,
                   word_ordinal: int) -> list[Any]:
    if not model.get('patterns'):
        return [None] * len(rows)
    anchor = _anchor_ordinal(model['patterns'][0], word_ordinal)
    if anchor is None:
        return [None] * len(rows)
    return [_row_cell(row['tokens'], model, anchor, frame_key) for row in rows]


def key_invariance(dataset: dict[str, Any], rows: list[dict[str, Any]], frame_key: str,
                   word_ordinal: int = 2) -> dict[str, Any]:
    """How much of the frame identity survives renaming every word in the corpus."""
    original = induce_abstract_patterns(dataset, **PARAMS)
    renamed_training = rename_tokens(dataset['training'])
    renamed_rows = rename_tokens(rows)
    renamed_model = induce_abstract_patterns({'training': renamed_training}, **PARAMS)
    before = _keys_for_rows(original, rows, frame_key, word_ordinal)
    after = _keys_for_rows(renamed_model, renamed_rows, frame_key, word_ordinal)
    comparable = [(a, b) for a, b in zip(before, after) if a is not None and b is not None]
    agree = sum(1 for a, b in comparable if a[0] == b[0])
    return {'rows': len(rows), 'comparable': len(comparable), 'agree': agree,
            'invariance': round(agree / len(comparable), 4) if comparable else 0.0}


def _components(frame_key: str, pattern: dict[str, Any]) -> int:
    key = _frame_key_of(pattern, frame_key)
    return len(key) if isinstance(key, tuple) else 1


def selection_table(dataset: dict[str, Any], dev_rows: list[dict[str, Any]],
                    word_ordinal: int = 2, target_ordinal: int = 3,
                    candidates: tuple[str, ...] = CANDIDATES) -> list[dict[str, Any]]:
    model = induce_abstract_patterns(dataset, **PARAMS)
    rows = []
    for frame_key in candidates:
        classes = induce_joint_fill_classes(model, word_ordinal=word_ordinal,
                                            dims=('frame', 'anchor'), frame_key=frame_key)
        invariance = key_invariance(dataset, dev_rows, frame_key, word_ordinal)
        transfer = evaluate_joint_transfer(dev_rows, model, word_ordinal=word_ordinal,
                                           target_ordinal=target_ordinal, frame_key=frame_key)
        best = (transfer.get('budgets') or {}).get('all', {})
        distinct = len({_frame_key_of(p, frame_key) for p in model['patterns']})
        width = _components(frame_key, model['patterns'][0]) if model['patterns'] else 0
        rows.append({
            'frame_key': frame_key,
            'C1_classifiable': classes['classifiable'],
            'C1_class_sizes': sorted(len(v) for v in classes['classes'].values()),
            'C2_invariance': invariance['invariance'],
            'C2_comparable_rows': invariance['comparable'],
            'C3_dev_accuracy': best.get('accuracy'),
            'C3_dev_scored': transfer['examples'],
            'C4_distinct_frame_keys': distinct,
            'C5_components': width,
        })
    return rows


def select_frame_key(dataset: dict[str, Any], dev_rows: list[dict[str, Any]],
                     word_ordinal: int = 2, target_ordinal: int = 3,
                     candidates: tuple[str, ...] = CANDIDATES) -> dict[str, Any]:
    table = selection_table(dataset, dev_rows, word_ordinal, target_ordinal, candidates)
    survivors = [r for r in table if r['C1_classifiable'] and r['C2_invariance'] >= 1.0]
    rejected = [{'frame_key': r['frame_key'],
                 'reason': ('not classifiable' if not r['C1_classifiable']
                            else 'changes under renaming')}
                for r in table if r not in survivors]
    if not survivors:
        return {'chosen': None, 'table': table, 'rejected': rejected,
                'note': 'no candidate key survives the criteria'}
    ranked = sorted(survivors,
                    key=lambda r: (-(r['C3_dev_accuracy'] or 0.0),
                                   r['C4_distinct_frame_keys'],
                                   r['C5_components']))
    chosen = ranked[0]['frame_key']
    tied = [r['frame_key'] for r in survivors
            if r['C3_dev_accuracy'] == ranked[0]['C3_dev_accuracy']
            and r['C4_distinct_frame_keys'] == ranked[0]['C4_distinct_frame_keys']]
    return {'chosen': chosen, 'table': table, 'rejected': rejected,
            'survivors': [r['frame_key'] for r in survivors],
            'indistinguishable_on_dev': [k for k in tied if k != chosen],
            'decided_by': ('C3 accuracy' if len(survivors) == 1 else
                           'C5 key complexity' if len(tied) > 1 else 'C3 accuracy')}