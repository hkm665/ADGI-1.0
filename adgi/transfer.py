"""Cross-generator transfer: measure what actually survives a surface change.

The question this answers is narrow and answerable: if a model is induced on one
generator and applied to a corpus produced by a *different* generator with the
same abstract structure, which of the two things -- the span layout or the fill
vocabulary -- survives?

Three variants isolate one surface factor each, so a zero can be attributed:

* ``reordered``  -- same lexicon, the frame's order is reversed.
* ``disjoint``   -- different lexicon and different order.
* ``newcontent`` -- same frame and order, content words never seen in training.

Span F1 is positional: it says whether the model put a boundary where gold has
one, regardless of which word it predicted. Masked reconstruction top-1 says
whether it predicted the actual word. Reporting only one of them is how a
lookup table gets mistaken for generalisation, so both are always reported.
"""
from __future__ import annotations

from typing import Any

from .abstract_patterns import evaluate_abstract_patterns, reconstruct_masked


def transfer_ledger(model: dict[str, Any], datasets: dict[str, dict[str, Any]], *,
                    slot_positions: Any = None, use_context: bool = True) -> dict[str, Any]:
    """Apply one model to several corpora and return one row per corpus.

    ``slot_positions`` restricts the reconstruction probe to positions that are
    slots in the source grammar; pass ``None`` to probe every predictable position.
    """
    rows = []
    for name, data in datasets.items():
        span = evaluate_abstract_patterns(data, model)
        masked = reconstruct_masked(data, model, training_rows=False,
                                    use_context=use_context)
        marginal = reconstruct_masked(data, model, training_rows=False, use_context=False)
        rows.append({
            'dataset': name,
            'span_f1': round(span['span_f1'], 4),
            'exact_match': round(span['exact_match'], 4),
            'predictable_positions': masked['predictable_positions'],
            'conditional_top1': round(masked['top1_accuracy'], 4),
            'marginal_top1': round(marginal['top1_accuracy'], 4),
            'unigram_top1': round(masked['unigram_top1_accuracy'], 4),
        })
    return {
        'rows': rows,
        'interpretation': ('span_f1 answers "where", top1 answers "which word". A model that '
                           'scores 1.0 on the first and 0.0 on the second knows the layout of the '
                           'corpus it trained on and none of the vocabulary of the one it is '
                           'applied to.'),
    }


def per_position(model: dict[str, Any], data: dict[str, Any], positions: Any, *,
                 use_context: bool = True) -> dict[str, Any]:
    """Reconstruction restricted to one position at a time."""
    out = {}
    for pos in positions:
        cond = reconstruct_masked(data, model, training_rows=False, use_context=use_context,
                                  only_positions={pos})
        marg = reconstruct_masked(data, model, training_rows=False, use_context=False,
                                  only_positions={pos})
        out[str(pos)] = {'conditional_top1': round(cond['top1_accuracy'], 4),
                         'marginal_top1': round(marg['top1_accuracy'], 4),
                         'unigram_top1': round(cond['unigram_top1_accuracy'], 4),
                         'positions': cond['predictable_positions']}
    return out