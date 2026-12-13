"""Unsupervised variable-slot pattern induction from raw token sequences.

This is a bounded alignment-based abstraction learner: repeated windows are
clustered when they share invariant positions while differing in a small set
of positions. It is not a general grammar learner or semantic parser.

alpha.70 additions (see ALPHA70_RELEASE_REPORT.md):

* every pattern now carries ``slot_fill_counts`` -- the empirical fill
  distribution per slot, derived from training windows only. This turns a
  pattern from a matcher into a predictor: a slot can say *what* belongs there.
* ``detect_pattern_conflicts`` finds tokens that one pattern treats as a fixed
  anchor and another treats as a slot filler at the same offset. Such a model is
  internally inconsistent, so bindings that rely on the disputed token are
  marked unsupported and the decision is downgraded.
* ``reconstruct_masked`` scores the model on masked-token reconstruction
  instead of gold-span agreement, with a unigram control. Gold spans measure
  memory; reconstruction measures prediction.
* ``slot_capacity_curve`` sweeps the slot ceiling so the coverage cliff is a
  measurement rather than a claim.
* ``unify_slots`` merges slot identities across patterns by fill-set overlap
  and reports the over-merge risk at every threshold.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib, json, math
from itertools import combinations
from typing import Any

MASK = "\u2588"  # U+2588 FULL BLOCK: never produced by the tokenizer, safe sentinel


class AbstractPatternError(ValueError):
    pass


def _rows(value: Any, field: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise AbstractPatternError(f"{field} must be a non-empty list")
    out = []
    ids = set()
    for i, r in enumerate(value):
        if not isinstance(r, dict) or not isinstance(r.get('id'), str) or not r['id'] or r['id'] in ids:
            raise AbstractPatternError(f"{field}[{i}] requires a unique id")
        ids.add(r['id'])
        t = r.get('tokens')
        if not isinstance(t, list) or not t or len(t) > 256 or any(not isinstance(x, str) or not x for x in t):
            raise AbstractPatternError(f"{field}[{i}].tokens is invalid")
        out.append({'id': r['id'], 'tokens': list(t)})
    return out


def _fingerprint_fields(model: dict[str, Any]) -> dict[str, Any]:
    return {'schema_version': model.get('schema_version'), 'method': model.get('method'),
            'patterns': model.get('patterns'), 'training_examples': model.get('training_examples'),
            'claim_scope': model.get('claim_scope')}


def _compute_fingerprint(model: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(_fingerprint_fields(model), ensure_ascii=False,
                                     sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def detect_pattern_conflicts(patterns: list[dict[str, Any]]) -> dict[str, Any]:
    """Find tokens that are fixed anchors in one pattern and slot fills in another.

    Offsets are compared as "distance from the pattern start", which is the only
    positional notion this representation has. A token asserted both as structure
    and as variable content means the pattern set has not settled on a
    decomposition; downstream matching must not treat such bindings as evidence.
    """
    literal_at: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    fill_at: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for p in patterns:
        pid = p.get('id')
        for j, item in enumerate(p.get('pattern', [])):
            if item.get('kind') == 'literal':
                literal_at[j][item.get('value')].add(pid)
            elif item.get('kind') == 'slot':
                for value in (p.get('slot_fill_counts') or {}).get(str(item.get('index')), {}):
                    fill_at[j][value].add(pid)
    conflicts = {}
    for offset in sorted(literal_at):
        shared = set(literal_at[offset]) & set(fill_at.get(offset, {}))
        if shared:
            conflicts[str(offset)] = {
                token: {'literal_in': sorted(literal_at[offset][token]),
                        'slot_fill_in': sorted(fill_at[offset][token])}
                for token in sorted(shared)}
    return {'conflict_offsets': sorted(int(x) for x in conflicts),
            'by_offset': conflicts,
            'conflict_token_count': len({t for v in conflicts.values() for t in v}),
            'consistent': not conflicts}


def induce_abstract_patterns(dataset: dict[str, Any], *, min_support: int = 3, max_window: int = 8,
                             max_slots: int | None = 2, min_fixed: int = 2) -> dict[str, Any]:
    if not isinstance(dataset, dict):
        raise AbstractPatternError('dataset must be an object')
    train = _rows(dataset.get('training'), 'training')
    hold = dataset.get('holdout', [])
    if not isinstance(hold, list):
        raise AbstractPatternError('holdout must be a list')
    hold_ids = {r.get('id') for r in hold if isinstance(r, dict)}
    if {r['id'] for r in train} & hold_ids:
        raise AbstractPatternError('training and holdout IDs overlap')
    if (type(min_support) is not int or min_support < 2 or type(max_window) is not int
            or not 2 <= max_window <= 16
            or (max_slots is not None and (type(max_slots) is not int or max_slots < 1))
            or type(min_fixed) is not int or min_fixed < 1):
        raise AbstractPatternError('invalid induction limits')
    # Group windows by length and variable-position mask. Gold/labels are never read.
    candidates = []
    for width in range(min_fixed + 1, min(max_window, max(len(r['tokens']) for r in train)) + 1):
        windows = []
        for row in train:
            t = row['tokens']
            windows.extend(tuple(t[i:i + width]) for i in range(len(t) - width + 1))
        # Enumerate masks with 1..max_slots wildcard positions.
        # max_slots=None removes the ceiling: every position that is not required to be
        # fixed may vary. The cap was an efficiency bound, not a property of the corpus.
        ceiling = width - min_fixed if max_slots is None else min(max_slots, width - min_fixed)
        for nslots in range(1, ceiling + 1):
            for slots in combinations(range(width), nslots):
                slotset = set(slots)
                groups = defaultdict(set)
                for w in windows:
                    key = tuple(None if i in slotset else w[i] for i in range(width))
                    groups[key].add(w)
                for key, examples in groups.items():
                    if len(examples) >= min_support:
                        # Require every slot to vary; otherwise a narrower mask captures it.
                        if any(len({w[i] for w in examples}) < 2 for i in slots):
                            continue
                        pattern = [{'kind': 'slot', 'index': i} if i in slotset
                                   else {'kind': 'literal', 'value': key[i]} for i in range(width)]
                        candidates.append((len(examples), sum(x is not None for x in key),
                                           width, slots, key, examples, pattern))
    # Canonical ordering is independent of input row order. Prefer the broadest
    # supported abstraction first; narrower patterns subsumed by it are redundant.
    candidates.sort(key=lambda x: (-x[0], -len(x[3]), -x[2],
                                   tuple('\\0' if v is None else v for v in x[4]), tuple(x[3])))
    selected = []
    seen = set()
    covered_fragments = set()
    for support, fixed, width, slots, key, examples, pattern in candidates:
        sig = (width, tuple(slots), key)
        if sig in seen:
            continue
        seen.add(sig)
        subsumed = False
        for prior in selected:
            if prior['support'] < support:
                continue
            prior_slots = set(prior['slot_positions'])
            this_slots = set(slots)
            if prior['width'] == width and this_slots.issubset(prior_slots):
                compatible = True
                for j, item in enumerate(prior['pattern']):
                    if item['kind'] == 'literal' and key[j] is not None and item['value'] != key[j]:
                        compatible = False
                        break
            else:
                compatible = False
            if compatible:
                subsumed = True
                break
            # Shorter literal fragments already explained by a longer learned
            # pattern are not emitted as independent structural rules. The check
            # is against the union of everything selected so far, not against one
            # prior at a time: at small widths a window can straddle two different
            # templates, and then no single longer pattern contains all of its
            # instances even though the corpus is already fully explained.
            if width < prior['width'] and prior['support'] >= support:
                if examples and examples.issubset(covered_fragments):
                    subsumed = True
                    break
        if subsumed:
            continue
        fill_counts = {str(j): dict(Counter(w[j] for w in examples)) for j in slots}
        # Conditional statistics: P(fill_i | fills of the other slots).
        # Without these the only thing a slot can do is narrow the candidate set;
        # with them a slot can pick within it. Keys are built from bound slots
        # only, longest context first, so prediction can back off cleanly.
        context_counts: dict[str, dict[str, dict[str, int]]] = {}
        for i in slots:
            others = [j for j in slots if j != i]
            table: dict[str, Counter] = {}
            for w in examples:
                for size in range(1, len(others) + 1):
                    for combo in combinations(sorted(others), size):
                        key = '|'.join(f'S{j}={w[j]}' for j in combo)
                        table.setdefault(key, Counter())[w[i]] += 1
            context_counts[str(i)] = {k: dict(v) for k, v in table.items()}
        selected.append({'id': f'P{len(selected) + 1:04d}', 'width': width, 'pattern': pattern,
                         'slot_positions': list(slots), 'support': support,
                         'distinct_instances': len(examples),
                         'slot_fill_counts': fill_counts,
                         'slot_fill_vocabulary': {k: len(v) for k, v in fill_counts.items()},
                         'slot_context_counts': context_counts,
                         'instances': [list(x) for x in sorted(examples)[:64]],
                         'fixed_anchor_count': fixed,
                         '_examples_internal': examples,
                         '_substrings_internal': {tuple(instance[i:i + w]) for instance in examples
                                                  for w in range(1, width)
                                                  for i in range(len(instance) - w + 1)}})
        covered_fragments |= selected[-1]['_substrings_internal'] | selected[-1]['_examples_internal']
        if len(selected) >= 512:
            break
    for item in selected:
        item.pop('_examples_internal', None)
        item.pop('_substrings_internal', None)
    conflicts = detect_pattern_conflicts(selected)
    model = {'schema_version': 1,
             'method': 'unsupervised aligned-window invariant/variable-position abstraction',
             'patterns': selected,
             'pattern_conflicts': conflicts,
             'training_ids': sorted(r['id'] for r in train), 'training_examples': len(train),
             'holdout_ids': sorted(x for x in hold_ids if isinstance(x, str)),
             'holdout_used_for_learning': False,
             'training_supervision': 'raw token sequences only; labels/spans/trees ignored',
             'claim_scope': 'bounded variable-slot pattern abstraction from repeated aligned windows',
             'limitations': ['Slots are positional and contiguous within a fixed-width window.',
                             'Slot width is one token; multi-token constituents need component_patterns.',
                             'No semantic role or equivalence inference is performed.',
                             'No recursive or arbitrary context-free grammar induction.',
                             'Results depend on tokenization and corpus distribution.']}
    # Fingerprint only canonical learned content and induction configuration.
    # Provenance IDs and row order are intentionally excluded from model identity.
    model['fingerprint'] = _compute_fingerprint(model)
    return model


def parse_with_abstract_patterns(tokens: list[str], model: dict[str, Any]) -> dict[str, Any]:
    if (not isinstance(tokens, list) or not tokens or len(tokens) > 256
            or any(not isinstance(x, str) or not x for x in tokens)):
        raise AbstractPatternError('tokens must be a non-empty token list')
    if not isinstance(model, dict) or model.get('schema_version') != 1 or not isinstance(model.get('patterns'), list):
        raise AbstractPatternError('invalid pattern model')
    fp = model.get('fingerprint')
    if fp != _compute_fingerprint(model):
        raise AbstractPatternError('model fingerprint mismatch')
    conflicts = model.get('pattern_conflicts') or detect_pattern_conflicts(model['patterns'])
    conflict_by_offset = conflicts.get('by_offset', {})
    matches = []
    for p in model['patterns']:
        width = p.get('width')
        pat = p.get('pattern')
        if type(width) is not int or width != len(pat) or width > len(tokens):
            continue
        for start in range(len(tokens) - width + 1):
            slots = {}
            slot_spans = []
            ok = True
            for j, item in enumerate(pat):
                if item.get('kind') == 'literal':
                    if tokens[start + j] != item.get('value'):
                        ok = False
                        break
                elif item.get('kind') == 'slot':
                    values = (p.get('slot_fill_counts') or {}).get(str(item.get('index')), {})
                    disputed = conflict_by_offset.get(str(j), {}).get(tokens[start + j])
                    slots[str(item.get('index'))] = tokens[start + j]
                    slot_spans.append({'start': start + j, 'end': start + j + 1,
                                       'slot_index': item.get('index'), 'value': tokens[start + j],
                                       'observed_in_training': tokens[start + j] in values,
                                       'disputed_anchor': bool(disputed)})
                else:
                    raise AbstractPatternError('unknown pattern element')
            if ok:
                matches.append({'pattern_id': p['id'], 'start': start, 'end': start + width,
                                'slots': slots, 'slot_spans': slot_spans, 'support': p['support'],
                                'slot_signature': tuple(x['slot_index'] for x in slot_spans)})
    # Deterministic non-overlap selection: longest width, then support.
    matches.sort(key=lambda m: (-(m['end'] - m['start']), -m['support'], m['start'], m['pattern_id']))
    chosen = []
    for m in matches:
        if not any(m['start'] < x['end'] and x['start'] < m['end'] for x in chosen):
            chosen.append(m)
    chosen.sort(key=lambda m: m['start'])
    coverage = sum(x['end'] - x['start'] for x in chosen) / len(tokens)
    # Competing decompositions: two matches that share a start but disagree about
    # which offsets are slots cannot both be evidence for one structure.
    competing = defaultdict(set)
    for m in matches:
        for other in matches:
            if other is m or other['start'] != m['start'] or other['end'] == m['end']:
                continue
            if other['slot_signature'] != m['slot_signature']:
                competing[m['pattern_id']].add(other['pattern_id'])
    disputed = [span for x in chosen for span in x['slot_spans'] if span['disputed_anchor']]
    # Three-way decision. `accepted` requires full coverage, no disputed anchor
    # binding, and no competing decomposition over the chosen matches.
    reason = 'full_coverage'
    if not chosen:
        decision, reason = 'unknown', 'no_pattern_match'
    elif coverage < 1.0:
        decision, reason = 'conditional', 'partial_coverage'
    elif disputed:
        decision, reason = 'conditional', 'disputed_anchor_binding'
    elif any(x['pattern_id'] in competing for x in chosen):
        decision, reason = 'conditional', 'competing_decomposition'
    else:
        decision = 'accepted'
    return {'status': decision, 'decision_status': decision, 'decision_reason': reason,
            'tokens': list(tokens), 'matches': chosen,
            'predicted_spans': [{'start': x['start'], 'end': x['end'], 'kind': 'pattern'} for x in chosen]
                              + [span for x in chosen for span in x['slot_spans']],
            'covered_token_ratio': coverage,
            'disputed_bindings': disputed,
            'competing_pattern_pairs': {k: sorted(v) for k, v in competing.items()},
            'model_fingerprint': fp, 'claim_scope': model.get('claim_scope')}


def evaluate_abstract_patterns(dataset: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    rows = dataset.get('holdout') if isinstance(dataset, dict) else None
    if not isinstance(rows, list) or not rows:
        raise AbstractPatternError('holdout is required')
    tp = fp = fn = exact = 0
    cases = []
    for r in rows:
        gold = r.get('gold_spans')
        if not isinstance(gold, list):
            raise AbstractPatternError('holdout rows require gold_spans')
        pred = parse_with_abstract_patterns(r['tokens'], model)
        gs = {(x['start'], x['end']) for x in gold}
        ps = {(x['start'], x['end']) for x in pred['predicted_spans']}
        a, b, c = len(gs & ps), len(ps - gs), len(gs - ps)
        tp += a
        fp += b
        fn += c
        exact += gs == ps
        cases.append({'id': r['id'], 'exact': gs == ps, 'gold': len(gs), 'predicted': len(ps),
                      'decision_status': pred['decision_status'],
                      'decision_reason': pred['decision_reason']})
    pr = tp / (tp + fp) if tp + fp else 0
    re = tp / (tp + fn) if tp + fn else 0
    return {'examples': len(rows), 'precision': pr, 'recall': re,
            'span_f1': 2 * pr * re / (pr + re) if pr + re else 0,
            'exact_match': exact / len(rows), 'gold_used_for_learning': False, 'cases': cases}


# ---------------------------------------------------------------------------
# masked reconstruction: prediction instead of agreement
# ---------------------------------------------------------------------------

def _distribution_entropy(dist: dict[str, float]) -> float:
    total = sum(dist.values())
    if total <= 0:
        return 0.0
    return -sum((v / total) * math.log2(v / total) for v in dist.values() if v > 0)


def _slot_candidates(tokens: list[str], position: int, model: dict[str, Any],
                     use_context: bool = False, ctx_min_support: int = 2,
                     min_entropy_gain: float = 0.0) -> dict[str, float]:
    """Distribute probability mass over fill values for the token at `position`.

    Only windows where `position` falls inside a slot contribute. Literal
    positions carry no predictive mass by construction: they are asserted, not
    inferred.

    ``use_context`` switches from the per-slot marginal to the conditional table
    P(fill_i | fills of other slots), with backoff: full context, then the
    single-slot contexts that have enough evidence, then the marginal.
    """
    totals: Counter = Counter()
    for p in model.get('patterns', []):
        width = p.get('width')
        pat = p.get('pattern')
        if type(width) is not int or width != len(pat):
            continue
        for start in range(len(tokens) - width + 1):
            offset = position - start
            if not 0 <= offset < width:
                continue
            ok = True
            for j, item in enumerate(pat):
                if item.get('kind') == 'literal' and tokens[start + j] != item.get('value'):
                    ok = False
                    break
            if not ok:
                continue
            item = pat[offset]
            if item.get('kind') != 'slot':
                continue
            index = str(item.get('index'))
            values = (p.get('slot_fill_counts') or {}).get(index, {})
            total = sum(values.values())
            if not total:
                continue
            chosen = None
            if use_context:
                bound = {}
                for j, other in enumerate(pat):
                    if other.get('kind') == 'slot' and other.get('index') != item.get('index'):
                        bound[int(other['index'])] = tokens[start + j]
                table = (p.get('slot_context_counts') or {}).get(index, {})
                if bound:
                    full_key = '|'.join(f'S{j}={bound[j]}' for j in sorted(bound))
                    full = table.get(full_key)
                    if full and sum(full.values()) >= ctx_min_support:
                        chosen = full
                    else:
                        singles = []
                        for j in sorted(bound):
                            counts = table.get(f'|'.join([f'S{j}={bound[j]}']))
                            if counts and sum(counts.values()) >= ctx_min_support:
                                singles.append(counts)
                        if singles:
                            blended: Counter = Counter()
                            for counts in singles:
                                per = sum(counts.values()) or 1
                                for value, count in counts.items():
                                    blended[value] += count / per / len(singles)
                            chosen = dict(blended)
            if chosen is not None and use_context:
                # A context is only worth using if it is actually sharper than the
                # marginal. Where two slots are independent the conditional table is
                # just a noisier copy of the marginal, and following it loses the
                # marginal's frequency prior. Gate on entropy, not on intuition.
                if _distribution_entropy(chosen) > _distribution_entropy(values) - min_entropy_gain:
                    chosen = None
            if chosen is None:
                chosen = values
            norm = sum(chosen.values()) or 1
            for value, count in chosen.items():
                totals[value] += count / norm
    return dict(totals)


def reconstruct_masked(rows: Any, model: dict[str, Any], *, top_k: int = 3,
                       only_positions: Any = None, training_rows: bool = True,
                       use_context: bool = True) -> dict[str, Any]:
    """Mask one token at a time and ask the pattern library to restore it.

    Reported metrics:
      * ``predictable_positions`` -- positions the model can say anything about
        (i.e. some slot window covers them). Literal-only coverage is not
        predictive.
      * ``top1_accuracy`` / ``topk`` / ``mrr`` -- accuracy over those positions.
      * ``unigram_top1_accuracy`` -- the control: always guess the globally most
        frequent training fill. A model that does not beat this has learned
        nothing that transfers.
    """
    if isinstance(rows, dict):
        seqs = list(_rows(rows.get('training'), 'training')) if training_rows else []
        for i, r in enumerate(rows.get('holdout') or []):
            if isinstance(r, dict) and isinstance(r.get('tokens'), list) and r['tokens']:
                seqs.append({'id': r.get('id', f'holdout{i}'), 'tokens': list(r['tokens'])})
    elif isinstance(rows, list):
        seqs = [{'id': r.get('id', f'row{i}'), 'tokens': list(r['tokens'])}
                for i, r in enumerate(rows)]
    else:
        raise AbstractPatternError('reconstruct_masked requires a dataset or row list')
    if not seqs:
        raise AbstractPatternError('reconstruct_masked requires at least one sequence')
    unigram: Counter = Counter()
    for p in model.get('patterns', []):
        for counts in (p.get('slot_fill_counts') or {}).values():
            unigram.update(counts)
    unigram_guess = unigram.most_common(1)[0][0] if unigram else None
    predictable = hits1 = hitsk = 0
    marginal_hits1 = contextual_hits1 = 0
    unigram_hits = 0
    rr_sum = 0.0
    total_positions = sum(len(s['tokens']) for s in seqs)
    per_row = []
    for seq in seqs:
        tokens = seq['tokens']
        row_hits = {'positions': 0, 'hits1': 0, 'hitsk': 0}
        for i in range(len(tokens)):
            if only_positions is not None and i not in only_positions:
                continue
            candidates = _slot_candidates(tokens, i, model, use_context=use_context)
            if not candidates:
                continue
            marginal = _slot_candidates(tokens, i, model, use_context=False)
            predictable += 1
            row_hits['positions'] += 1
            ranked = sorted(candidates.items(), key=lambda kv: (-kv[1], kv[0]))
            gold = tokens[i]
            rank = next((r for r, (value, _) in enumerate(ranked) if value == gold), None)
            if rank is not None:
                rr_sum += 1.0 / (rank + 1)
                if rank == 0:
                    hits1 += 1
                    row_hits['hits1'] += 1
                if rank < top_k:
                    hitsk += 1
                    row_hits['hitsk'] += 1
            if ranked and ranked[0][0] == gold:
                contextual_hits1 += 1
            marginal_ranked = sorted(marginal.items(), key=lambda kv: (-kv[1], kv[0]))
            if marginal_ranked and marginal_ranked[0][0] == gold:
                marginal_hits1 += 1
            if unigram_guess == gold:
                unigram_hits += 1
        per_row.append({'id': seq['id'], **row_hits})
    n = predictable or 1
    return {'sequences': len(seqs), 'total_positions': total_positions,
            'predictable_positions': predictable,
            'predictable_ratio': predictable / max(1, total_positions),
            'top1_accuracy': hits1 / n,
            f'top{top_k}_accuracy': hitsk / n,
            'mrr': rr_sum / n,
            'marginal_top1_accuracy': marginal_hits1 / n,
            'conditional_top1_accuracy': contextual_hits1 / n,
            'context_used': bool(use_context),
            'unigram_top1_accuracy': unigram_hits / n,
            'unigram_baseline_token': unigram_guess,
            'lift_over_unigram': (hits1 / n) - (unigram_hits / n),
            'gold_used_for_scoring_only': True, 'rows': per_row}


# ---------------------------------------------------------------------------
# capacity sweep: make the ceiling a measurement
# ---------------------------------------------------------------------------

def slot_capacity_curve(dataset: dict[str, Any], *, max_slots_values=(1, 2, 3, 4),
                        min_support: int = 2, min_fixed: int = 2,
                        max_window: int = 8) -> dict[str, Any]:
    """Sweep the slot ceiling and report rules / coverage / predictive accuracy.

    With a fixed ``max_slots`` the induction space is truncated: a corpus whose
    sentences vary in more positions than the ceiling can never be explained.
    This curve shows where that happens instead of letting it look like "the
    data was too hard".
    """
    points = []
    for ceiling in max_slots_values:
        try:
            model = induce_abstract_patterns(dataset, min_support=min_support,
                                             max_window=max_window, max_slots=ceiling,
                                             min_fixed=min_fixed)
        except AbstractPatternError as exc:
            points.append({'max_slots': ceiling, 'error': str(exc)})
            continue
        reconstruction = reconstruct_masked(dataset, model)
        coverage = None
        span_f1 = None
        exact = None
        hold = dataset.get('holdout') or []
        if hold:
            ratios = [parse_with_abstract_patterns(r['tokens'], model)['covered_token_ratio'] for r in hold]
            coverage = sum(ratios) / len(ratios)
            if all(isinstance(r.get('gold_spans'), list) for r in hold):
                report = evaluate_abstract_patterns(dataset, model)
                span_f1 = report['span_f1']
                exact = report['exact_match']
        points.append({'max_slots': ceiling, 'patterns': len(model['patterns']),
                       'mean_holdout_coverage': coverage,
                       'holdout_span_f1': span_f1,
                       'holdout_exact': exact,
                       'top1_accuracy': reconstruction['top1_accuracy'],
                       'unigram_top1_accuracy': reconstruction['unigram_top1_accuracy'],
                       'predictable_ratio': reconstruction['predictable_ratio'],
                       'max_slots_per_pattern': max((len(p['slot_positions']) for p in model['patterns']),
                                                    default=0),
                       'fingerprint': model['fingerprint']})
    viable = [p for p in points if p.get('patterns')]
    usable = [p for p in points if p.get('holdout_span_f1') == 1.0]
    return {'dataset_training_rows': len(dataset.get('training') or []),
            'min_support': min_support, 'min_fixed': min_fixed,
            'points': points,
            'first_viable_max_slots': viable[0]['max_slots'] if viable else None,
            'first_exact_max_slots': usable[0]['max_slots'] if usable else None,
            'interpretation': ('first_exact_max_slots is the smallest ceiling that reproduces the '
                               'holdout structure exactly; coverage alone saturates earlier and is '
                               'therefore not diagnostic')}


# ---------------------------------------------------------------------------
# cross-rule slot identity
# ---------------------------------------------------------------------------

def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def unify_slots(model: dict[str, Any], *, threshold: float = 0.5,
                require_shared_anchor: bool = True) -> dict[str, Any]:
    """Merge slot identities across patterns, but only on structural evidence.

    Fill-set overlap alone is not identity: on a narrow vocabulary every slot
    overlaps every other slot and everything collapses into one. So a pair is
    mergeable only when all of the following hold, and each is reported
    separately so the decision can be audited:

      * ``fill_jaccard`` >= ``threshold``;
      * the two slots come from patterns that share at least one literal anchor
        (the same structural neighbourhood), unless ``require_shared_anchor``
        is False;
      * the merge is reported with its offset relation, which is informational
        rather than blocking: cross-pattern offsets are only comparable when the
        patterns start at the same place, which this representation cannot know.

    Over-merge is still flagged: if every reference collapses into one slot the
    risk is ``high``, because that is what a vocabulary too narrow to test
    identity looks like.
    """
    if not 0.0 <= threshold <= 1.0:
        raise AbstractPatternError('threshold must be in [0, 1]')
    refs = []
    for p in model.get('patterns', []):
        anchors = {item.get('value') for item in p.get('pattern', [])
                   if item.get('kind') == 'literal'}
        for j in p.get('slot_positions', []):
            fills = (p.get('slot_fill_counts') or {}).get(str(j)) or {}
            refs.append({'key': f"{p['id']}:S{j}", 'pattern_id': p['id'], 'slot_index': j,
                         'offset': j, 'fills': set(fills), 'support': p.get('support', 0),
                         'anchors': anchors})
    if not refs:
        return {'threshold': threshold, 'canonical_slots': 0, 'slot_references': 0,
                'merges': [], 'alias_table': {}, 'suspicious_merges': [],
                'over_merge_risk': 'no slots to merge', 'pairwise': [], 'evidence': []}
    parent = list(range(len(refs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    pairwise = []
    evidence = []
    for i in range(len(refs)):
        for j in range(i + 1, len(refs)):
            same_pattern = refs[i]['pattern_id'] == refs[j]['pattern_id']
            shared_anchors = (refs[i]['anchors'] & refs[j]['anchors'])
            score = _jaccard(refs[i]['fills'], refs[j]['fills'])
            anchor_ok = same_pattern or bool(shared_anchors)
            mergeable = score >= threshold and (anchor_ok or not require_shared_anchor)
            pairwise.append({'a': refs[i]['key'], 'b': refs[j]['key'], 'jaccard': score,
                             'shared_anchors': sorted(shared_anchors),
                             'same_offset': refs[i]['offset'] == refs[j]['offset'],
                             'same_pattern': same_pattern, 'mergeable': mergeable})
            evidence.append({'pair': [refs[i]['key'], refs[j]['key']],
                             'fill_jaccard': round(score, 4),
                             'anchor_overlap': sorted(shared_anchors)[:8],
                             'anchor_overlap_count': len(shared_anchors),
                             'same_offset': refs[i]['offset'] == refs[j]['offset'],
                             'decision': 'merged' if mergeable else (
                                 'rejected_low_overlap' if score < threshold
                                 else 'rejected_no_shared_anchor')})
            if mergeable:
                union(i, j)
    groups = defaultdict(list)
    for i, ref in enumerate(refs):
        groups[find(i)].append(i)
    alias_table = {}
    merges = []
    canonical = 0
    for root in sorted(groups):
        members = groups[root]
        key = f"S{canonical:04d}"
        canonical += 1
        for i in members:
            alias_table[refs[i]['key']] = key
        if len(members) > 1:
            merged_fills = set().union(*[refs[i]['fills'] for i in members])
            merges.append({'canonical': key,
                           'members': sorted(refs[i]['key'] for i in members),
                           'merged_fill_count': len(merged_fills),
                           'fills': sorted(merged_fills)})
    suspicious = []
    for merge in merges:
        pids = sorted({k.split(':')[0] for k in merge['members']})
        if len(pids) < 2:
            continue
        vocabularies = [{item.get('value') for item in next(
            p for p in model.get('patterns', []) if p['id'] == pid).get('pattern', [])
            if item.get('kind') == 'literal'} for pid in pids]
        shared = set.intersection(*vocabularies) if all(vocabularies) else set()
        if not shared:
            suspicious.append({'canonical': merge['canonical'], 'patterns': pids})
    if canonical == 1 and len(refs) > 1:
        risk = ('high: all slots collapsed into one canonical slot; the fill vocabulary is too '
                'narrow to test identity')
    elif suspicious:
        risk = f'medium: {len(suspicious)} merged group(s) span patterns with no shared anchor'
    else:
        risk = 'low: merges are corroborated by shared anchor vocabulary'
    rejected = sum(1 for e in evidence if e['decision'].startswith('rejected'))
    return {'threshold': threshold, 'canonical_slots': canonical, 'slot_references': len(refs),
            'compression_ratio': canonical / len(refs), 'merges': merges, 'alias_table': alias_table,
            'suspicious_merges': suspicious, 'over_merge_risk': risk,
            'require_shared_anchor': require_shared_anchor,
            'pairs_total': len(evidence), 'pairs_rejected': rejected,
            'evidence': evidence,
            'pairwise': sorted(pairwise, key=lambda x: (-x['jaccard'], x['a'], x['b']))[:200]}
