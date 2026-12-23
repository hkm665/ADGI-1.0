"""Component-level slots: a slot may consume more than one token.

alpha.69 could only place a one-token hole in a pattern. That is fine while
every filler starts with the same word (``the nara`` / ``the beko``: ``the`` is
absorbed as an anchor and the varying word becomes the slot), and it breaks the
moment the first word varies too (``the nara`` / ``a beko``) -- the learner then
emits mutually inconsistent rules that each swallow a different word.

This module keeps the same alignment idea but lets a slot cover a bounded span
of 1..max_slot_width tokens. Induction is seeded by the flat one-token
abstraction and then re-aligned with bounded dynamic programming, so the result
is not an independent mechanism: it is the same hypothesis space with a wider
slot.

Reported honestly: this is still a fixed-width window pattern with positional
slots. It does not model recursion, and slot identity across patterns is a local
index until ``abstract_patterns.unify_slots`` is applied.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib, json
from typing import Any

from .abstract_patterns import (AbstractPatternError, _rows, induce_abstract_patterns,
                                detect_pattern_conflicts, MASK)


def _fingerprint_fields(model: dict[str, Any]) -> dict[str, Any]:
    return {'schema_version': model.get('schema_version'), 'method': model.get('method'),
            'patterns': model.get('patterns'), 'training_examples': model.get('training_examples'),
            'claim_scope': model.get('claim_scope')}


def _fingerprint(model: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(_fingerprint_fields(model), ensure_ascii=False,
                                     sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _elements_from_flat(pattern: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{'kind': 'literal', 'value': item['value']} if item['kind'] == 'literal'
            else {'kind': 'slot', 'index': item['index'], 'min_width': 1, 'max_width': 1}
            for item in pattern]


def _match_at(elements: list[dict[str, Any]], tokens: list[str], start: int) -> list[dict[str, Any]]:
    """All alignments of `elements` against `tokens` beginning at `start`.

    Slots consume between ``min_width`` and ``max_width`` tokens. Two adjacent
    slots would make the split ambiguous, so such patterns are rejected at
    induction time and never reach this function.
    """
    results: list[dict[str, Any]] = []

    def walk(ei: int, ti: int, binds: dict[int, tuple[int, int]]) -> None:
        if ei == len(elements):
            results.append({'end': ti, 'binds': dict(binds)})
            return
        el = elements[ei]
        if el['kind'] == 'literal':
            if ti < len(tokens) and tokens[ti] == el['value']:
                walk(ei + 1, ti + 1, binds)
            return
        for width in range(el['min_width'], el['max_width'] + 1):
            if ti + width > len(tokens):
                break
            binds[el['index']] = (ti, ti + width)
            walk(ei + 1, ti + width, binds)
            del binds[el['index']]

    walk(0, start, {})
    return results


def _mean_slot_entropy(fills: dict[int, Counter]) -> float:
    """Average conditional entropy of the slot fills, in bits.

    Merging two independent positions into one wide slot makes that slot's fill
    set the cross product of the two, which raises entropy. So a decomposition
    that keeps them separate is preferred precisely when separation is more
    predictable -- the decision is a measurement, not a preference.
    """
    import math
    entropies = []
    for counter in fills.values():
        total = sum(counter.values())
        if total <= 0:
            continue
        h = 0.0
        for count in counter.values():
            prob = count / total
            h -= prob * math.log2(prob)
        entropies.append(h)
    return sum(entropies) / len(entropies) if entropies else 0.0


def _has_adjacent_slots(elements: list[dict[str, Any]]) -> bool:
    return any(elements[i]['kind'] == 'slot' and elements[i + 1]['kind'] == 'slot'
               for i in range(len(elements) - 1))


def _collapse_adjacent_slots(elements: list[dict[str, Any]],
                             max_slot_width: int) -> list[dict[str, Any]]:
    """Merge a run of adjacent flat slots into one component slot.

    A flat seed cannot express ``a beko`` as one constituent, so it splits into
    two neighbouring one-token slots. That split is the defect; collapsing it
    into a single wide slot is the repair, and it is why the component model
    needs fewer slots than the flat model for the same corpus.
    """
    out: list[dict[str, Any]] = []
    for el in elements:
        if el['kind'] == 'slot' and out and out[-1]['kind'] == 'slot' and out[-1].get('_merged'):
            out[-1]['max_width'] = max(out[-1]['max_width'], min(max_slot_width,
                                                                out[-1]['max_width'] + 1))
            continue
        if el['kind'] == 'slot':
            out.append({'kind': 'slot', 'index': el['index'], 'min_width': 1,
                        'max_width': max_slot_width, '_merged': True})
            continue
        out.append(dict(el))
    for el in out:
        el.pop('_merged', None)
    return out


def _slot_ranges(elements: list[dict[str, Any]]) -> dict[int, int]:
    widths: dict[int, int] = defaultdict(int)
    for el in elements:
        if el['kind'] == 'slot':
            widths[el['index']] = max(widths[el['index']], el['max_width'])
    return dict(widths)


def _preferred_alignments(tokens: list[str],
                          elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Alignments at the maximal span the sentence allows.

    A pattern may match at several offsets inside one sentence (``the nara`` and
    ``nara`` both fit when the slot may take one or two tokens), and counting
    every offset would contaminate the fill statistics with fragments. Prefer
    alignments that span the whole sentence; otherwise take the longest ones.
    """
    found = []
    for start in range(len(tokens)):
        for alignment in _match_at(elements, tokens, start):
            found.append({**alignment, 'start': start})
    if not found:
        return []
    whole = [a for a in found if a['start'] == 0 and a['end'] == len(tokens)]
    if whole:
        return whole
    longest = max(a['end'] - a['start'] for a in found)
    return [a for a in found if a['end'] - a['start'] == longest]


def induce_component_patterns(dataset: dict[str, Any], *, min_support: int = 2,
                              max_slot_width: int = 3, max_slots: int = 3,
                              min_fixed: int = 2, max_window: int = 10) -> dict[str, Any]:
    """Seed with flat patterns, then widen slots where the data demands it."""
    if not isinstance(dataset, dict):
        raise AbstractPatternError('dataset must be an object')
    train = _rows(dataset.get('training'), 'training')
    if type(max_slot_width) is not int or not 1 <= max_slot_width <= 4:
        raise AbstractPatternError('max_slot_width must be an integer in [1, 4]')
    seeds = induce_abstract_patterns(dataset, min_support=min_support, max_window=max_window,
                                     max_slots=max_slots, min_fixed=min_fixed)
    grown = []
    for seed in seeds['patterns']:
        base = _elements_from_flat(seed['pattern'])
        variants = []
        # Hypothesis A: keep the flat decomposition, one token per slot. This is
        # unambiguous even for adjacent slots because every width is fixed at 1.
        variants.append(('flat', [dict(el) for el in base]))
        # Hypothesis B: collapse adjacent slots into one wide component slot.
        # Only needed when a filler occupies a different number of tokens.
        if any(base[i]['kind'] == 'slot' and base[i + 1]['kind'] == 'slot'
               for i in range(len(base) - 1)):
            wide = [dict(el) for el in base]
            for el in wide:
                if el['kind'] == 'slot':
                    el['max_width'] = max_slot_width
            variants.append(('collapsed', _collapse_adjacent_slots(wide, max_slot_width)))
        for mode, elements in variants:
            if mode == 'collapsed' and any(
                    elements[i]['kind'] == 'slot' and elements[i + 1]['kind'] == 'slot'
                    for i in range(len(elements) - 1)):
                continue
            fills: dict[int, Counter] = defaultdict(Counter)
            instances = 0
            covered_rows = 0
            for row in train:
                tokens = row['tokens']
                alignments = _preferred_alignments(tokens, elements)
                whole = [a for a in alignments if a['start'] == 0 and a['end'] == len(tokens)]
                if whole:
                    covered_rows += 1
                for alignment in alignments:
                    instances += 1
                    for index, (a, b) in alignment['binds'].items():
                        fills[index][tuple(tokens[a:b])] += 1
            if instances < min_support:
                continue
            # A slot that only ever holds one value is a literal in disguise.
            if any(len(fills[i]) < 2 for i in _slot_ranges(elements)):
                continue
            for el in elements:
                if el['kind'] == 'slot':
                    observed = max((len(k) for k in fills[el['index']]), default=1)
                    el['min_width'] = 1
                    el['max_width'] = max(1, observed)
            grown.append({'elements': elements, 'fills': fills, 'instances': instances,
                          'mode': mode, 'covered_rows': covered_rows,
                          'coverage': covered_rows / max(1, len(train)),
                          'seed_id': seed['id']})
    # One hypothesis per seed: keep whichever covers more of the training set, and
    # among equals keep the decomposition that does not merge slots. Merging is a
    # repair for variable-length fillers, not a default -- it throws away the
    # distinction between two adjacent positions.
    mode_rank = {'flat': 0, 'collapsed': 1}
    best_per_seed: dict[str, dict[str, Any]] = {}
    for item in grown:
        item['mean_slot_entropy'] = _mean_slot_entropy(item['fills'])
    for item in grown:
        prior = best_per_seed.get(item['seed_id'])
        key = (-item['coverage'], round(item['mean_slot_entropy'], 6),
               mode_rank.get(item['mode'], 9), -item['instances'])
        if prior is None:
            best_per_seed[item['seed_id']] = item
            continue
        prior_key = (-prior['coverage'], round(prior['mean_slot_entropy'], 6),
                     mode_rank.get(prior['mode'], 9), -prior['instances'])
        if key < prior_key:
            best_per_seed[item['seed_id']] = item
    # Deduplicate identical element sequences; keep the higher support.
    by_signature: dict[str, dict[str, Any]] = {}
    for item in best_per_seed.values():
        signature = json.dumps({'elements': item['elements']}, sort_keys=True, ensure_ascii=False)
        prior = by_signature.get(signature)
        if prior is None or (item['coverage'], item['instances']) > (prior['coverage'], prior['instances']):
            by_signature[signature] = item
    # Prefer the hypothesis that explains more of the training set; among equals
    # prefer the one that keeps slots separate, because merging two independent
    # positions destroys information the wider slot cannot recover.
    ordered = sorted(by_signature.values(),
                     key=lambda x: (-x['coverage'], round(x['mean_slot_entropy'], 6),
                                    mode_rank.get(x['mode'], 9), -x['instances'],
                                    json.dumps(x['elements'], sort_keys=True, ensure_ascii=False)))
    patterns = []
    for rank, item in enumerate(ordered):
        elements = item['elements']
        fill_counts = {}
        fill_tokens = {}
        for index, counter in item['fills'].items():
            fill_counts[str(index)] = {' '.join(k): v for k, v in sorted(counter.items())}
            fill_tokens[str(index)] = sorted({' '.join(k) for k in counter})
        patterns.append({'id': f'C{rank + 1:04d}',
                         'elements': elements,
                         'decomposition': item['mode'],
                         'training_coverage': item['coverage'],
                         'mean_slot_entropy': round(item['mean_slot_entropy'], 4),
                         'seed_pattern': item['seed_id'],
                         'slot_indices': sorted(_slot_ranges(elements)),
                         'slot_widths': _slot_ranges(elements),
                         'slot_fill_counts': fill_counts,
                         'slot_fill_tokens': fill_tokens,
                         'slot_fill_vocabulary': {k: len(v) for k, v in fill_tokens.items()},
                         'support': item['instances'],
                         'fixed_anchor_count': sum(1 for el in elements if el['kind'] == 'literal'),
                         'width_min': sum(1 for el in elements if el['kind'] == 'literal')
                                       + sum(el['min_width'] for el in elements if el['kind'] == 'slot'),
                         'width_max': sum(1 for el in elements if el['kind'] == 'literal')
                                       + sum(el['max_width'] for el in elements if el['kind'] == 'slot')})
    model = {'schema_version': 1,
             'method': 'component slots: flat-seeded abstraction re-aligned with bounded dynamic programming',
             'patterns': patterns,
             'pattern_conflicts': detect_component_conflicts(patterns),
             'training_examples': len(train),
             'training_ids': sorted(r['id'] for r in train),
             'holdout_used_for_learning': False,
             'training_supervision': 'raw token sequences only; labels/spans/trees ignored',
             'induction_parameters': {'min_support': min_support, 'max_slot_width': max_slot_width,
                                      'max_slots': max_slots, 'min_fixed': min_fixed,
                                      'max_window': max_window},
             'claim_scope': ('bounded component-slot pattern induction over fixed-width windows; '
                             'slots may span 1..max_slot_width tokens'),
             'limitations': ['Slots are contiguous and non-adjacent; adjacent slots are rejected.',
                             'No recursion, no cross-sentence anaphora, no semantic roles.',
                             'Slot identity across patterns is local until unify_slots is applied.',
                             'Results depend on tokenization and corpus distribution.']}
    model['fingerprint'] = _fingerprint(model)
    return model


def detect_component_conflicts(patterns: list[dict[str, Any]]) -> dict[str, Any]:
    """Same consistency idea as the flat model, at component granularity.

    A token surfaced as a fixed anchor by one pattern and as the sole content of
    a slot by another means the pattern set has not settled.
    """
    literal_tokens: dict[str, set[str]] = defaultdict(set)
    fill_tokens: dict[str, set[str]] = defaultdict(set)
    for p in patterns:
        for el in p.get('elements', []):
            if el['kind'] == 'literal':
                literal_tokens[el['value']].add(p['id'])
        for index, tokens in (p.get('slot_fill_tokens') or {}).items():
            if len(tokens) == 1:  # multi-token fillers are not single tokens
                fill_tokens[tokens[0]].add(p['id'])
    shared = {t: {'literal_in': sorted(literal_tokens[t]), 'slot_fill_in': sorted(fill_tokens[t])}
              for t in sorted(set(literal_tokens) & set(fill_tokens))}
    return {'by_token': shared, 'conflict_token_count': len(shared), 'consistent': not shared}


def parse_with_component_patterns(tokens: list[str], model: dict[str, Any]) -> dict[str, Any]:
    if (not isinstance(tokens, list) or not tokens or len(tokens) > 256
            or any(not isinstance(x, str) or not x for x in tokens)):
        raise AbstractPatternError('tokens must be a non-empty token list')
    if not isinstance(model, dict) or model.get('schema_version') != 1 or not isinstance(model.get('patterns'), list):
        raise AbstractPatternError('invalid component pattern model')
    if model.get('fingerprint') != _fingerprint(model):
        raise AbstractPatternError('model fingerprint mismatch')
    conflicts = (model.get('pattern_conflicts') or {}).get('by_token', {})
    matches = []
    for p in model['patterns']:
        elements = p.get('elements') or []
        for start in range(len(tokens)):
            for alignment in _match_at(elements, tokens, start):
                spans = []
                disputed = []
                ok = True
                for index, (a, b) in sorted(alignment['binds'].items()):
                    value = ' '.join(tokens[a:b])
                    known = value in (p.get('slot_fill_tokens') or {}).get(str(index), [])
                    dispute = all(tokens[i] in conflicts for i in range(a, b))
                    spans.append({'start': a, 'end': b, 'slot_index': index, 'value': value,
                                  'observed_in_training': known, 'disputed_anchor': dispute})
                    if dispute:
                        disputed.append(spans[-1])
                matches.append({'pattern_id': p['id'], 'start': start, 'end': alignment['end'],
                                'slot_spans': spans,
                                'slot_signature': tuple(s['slot_index'] for s in spans),
                                'support': p['support'], 'disputed': disputed, 'ok': ok})
    matches.sort(key=lambda m: (-(m['end'] - m['start']), -m['support'], m['start'], m['pattern_id']))
    chosen = []
    for m in matches:
        if not any(m['start'] < x['end'] and x['start'] < m['end'] for x in chosen):
            chosen.append(m)
    chosen.sort(key=lambda m: m['start'])
    coverage = sum(x['end'] - x['start'] for x in chosen) / len(tokens)
    competing = defaultdict(set)
    for m in matches:
        for other in matches:
            if other is m or other['start'] != m['start'] or other['end'] == m['end']:
                continue
            if other['slot_signature'] != m['slot_signature']:
                competing[m['pattern_id']].add(other['pattern_id'])
    disputed = [span for x in chosen for span in x['disputed']]
    if not chosen:
        decision, reason = 'unknown', 'no_pattern_match'
    elif coverage < 1.0:
        decision, reason = 'conditional', 'partial_coverage'
    elif disputed:
        decision, reason = 'conditional', 'disputed_anchor_binding'
    elif any(x['pattern_id'] in competing for x in chosen):
        decision, reason = 'conditional', 'competing_decomposition'
    else:
        decision, reason = 'accepted', 'full_coverage'
    return {'status': decision, 'decision_status': decision, 'decision_reason': reason,
            'tokens': list(tokens), 'matches': chosen,
            'predicted_spans': [{'start': x['start'], 'end': x['end'], 'kind': 'component'} for x in chosen]
                              + [{'start': s['start'], 'end': s['end'], 'kind': 'slot',
                                  'slot_index': s['slot_index']} for x in chosen for s in x['slot_spans']],
            'covered_token_ratio': coverage, 'disputed_bindings': disputed,
            'model_fingerprint': model['fingerprint'], 'claim_scope': model.get('claim_scope')}


def evaluate_component_patterns(dataset: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    rows = dataset.get('holdout') if isinstance(dataset, dict) else None
    if not isinstance(rows, list) or not rows:
        raise AbstractPatternError('holdout is required')
    tp = fp = fn = exact = 0
    cases = []
    for r in rows:
        gold = r.get('gold_spans')
        if not isinstance(gold, list):
            raise AbstractPatternError('holdout rows require gold_spans')
        pred = parse_with_component_patterns(r['tokens'], model)
        gs = {(x['start'], x['end']) for x in gold}
        ps = {(x['start'], x['end']) for x in pred['predicted_spans']}
        tp += len(gs & ps)
        fp += len(ps - gs)
        fn += len(gs - ps)
        exact += gs == ps
        cases.append({'id': r['id'], 'exact': gs == ps, 'gold': len(gs), 'predicted': len(ps),
                      'decision_status': pred['decision_status'],
                      'decision_reason': pred['decision_reason'],
                      'coverage': pred['covered_token_ratio']})
    pr = tp / (tp + fp) if tp + fp else 0
    re = tp / (tp + fn) if tp + fn else 0
    return {'examples': len(rows), 'precision': pr, 'recall': re,
            'span_f1': 2 * pr * re / (pr + re) if pr + re else 0,
            'exact_match': exact / len(rows), 'gold_used_for_learning': False, 'cases': cases}


def reconstruct_masked_component(rows: Any, model: dict[str, Any], *, top_k: int = 3) -> dict[str, Any]:
    """Mask a contiguous span of 1..max_slot_width tokens and restore it.

    Single-token masking is what the flat model can already do; masking the whole
    ``a beko`` constituent is the question this module exists to answer.
    """
    if isinstance(rows, dict):
        seqs = list(_rows(rows.get('training'), 'training'))
        for i, r in enumerate(rows.get('holdout') or []):
            if isinstance(r, dict) and isinstance(r.get('tokens'), list) and r['tokens']:
                seqs.append({'id': r.get('id', f'holdout{i}'), 'tokens': list(r['tokens'])})
    elif isinstance(rows, list):
        seqs = [{'id': r.get('id', f'row{i}'), 'tokens': list(r['tokens'])} for i, r in enumerate(rows)]
    else:
        raise AbstractPatternError('reconstruct_masked_component requires a dataset or row list')
    unigram: Counter = Counter()
    for p in model.get('patterns', []):
        for index, counter in (p.get('slot_fill_counts') or {}).items():
            unigram.update({k: v for k, v in counter.items()})
    unigram_guess = unigram.most_common(1)[0][0] if unigram else None
    predictable = hits1 = hitsk = 0
    unigram_hits = 0
    rr_sum = 0.0
    total = 0
    by_width: dict[int, dict[str, int]] = defaultdict(lambda: {'n': 0, 'hit1': 0})
    for seq in seqs:
        tokens = seq['tokens']
        total += len(tokens)
        for a in range(len(tokens)):
            for b in range(a + 1, min(len(tokens), a + 4) + 1):
                target = ' '.join(tokens[a:b])
                mass: Counter = Counter()
                for p in model.get('patterns', []):
                    elements = p.get('elements') or []
                    for alignment in _preferred_alignments(tokens, elements):
                        for index, (sa, sb) in alignment['binds'].items():
                            if sa == a and sb == b:
                                fills = (p.get('slot_fill_counts') or {}).get(str(index), {})
                                tot = sum(fills.values()) or 1
                                for value, count in fills.items():
                                    mass[value] += count / tot
                if not mass:
                    continue
                predictable += 1
                ranked = sorted(mass.items(), key=lambda kv: (-kv[1], kv[0]))
                rank = next((i for i, (v, _) in enumerate(ranked) if v == target), None)
                if rank is not None:
                    rr_sum += 1.0 / (rank + 1)
                    if rank == 0:
                        hits1 += 1
                    if rank < top_k:
                        hitsk += 1
                if unigram_guess == target:
                    unigram_hits += 1
                by_width[b - a]['n'] += 1
                by_width[b - a]['hit1'] += 1 if rank == 0 else 0
    n = predictable or 1
    return {'sequences': len(seqs), 'predictable_spans': predictable,
            'top1_accuracy': hits1 / n, f'top{top_k}_accuracy': hitsk / n, 'mrr': rr_sum / n,
            'unigram_top1_accuracy': unigram_hits / n, 'unigram_baseline_span': unigram_guess,
            'lift_over_unigram': (hits1 / n) - (unigram_hits / n),
            'by_span_width': {str(k): {'n': v['n'], 'top1': v['hit1'] / max(1, v['n'])}
                              for k, v in sorted(by_width.items())}}