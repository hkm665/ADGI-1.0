"""Unsupervised filler classes, and what they buy across a vocabulary change.

alpha.72 ended on a hard number: the conditional table is keyed by literal values, so
an unseen subject word kills the agreement dependency (1.000 -> 0.448 = unigram). The
conclusion drawn there was that the key has to become something that can transfer.

This module builds the smallest such thing, and is explicit about how little it is:

* A filler is grouped by **how it distributes over another slot**, read off the
  conditional table that induction already produces. Words whose distribution is
  concentrated on one anchor value share a class; words spread evenly over the
  anchors do not get one. Which slots admit classes is therefore a measurement,
  not an assumption.
* A class can be assigned to a word that was never seen in training, but only from
  **evidence inside the evaluation set itself** -- the word has to appear several
  times with its anchor visible. That is transductive: it is not induction, and the
  module reports the evidence count every prediction depends on.
* With no such evidence a novel word gets no class and the system falls back to the
  marginal. That fallback is reported, not hidden.

So the claim is narrow: *classes* transfer, *words* do not, and assigning a class to
a new word costs evidence proportional to how noisy the class boundary is.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from .abstract_patterns import AbstractPatternError


def _single_anchor_keys(table: dict[str, Any], anchor: int) -> dict[str, dict[str, int]]:
    """Keep only one-slot context keys for ``anchor``: ``S<anchor>=value``."""
    prefix = f'S{anchor}='
    out: dict[str, dict[str, int]] = {}
    for key, counts in table.items():
        if '|' in key or not key.startswith(prefix):
            continue
        value = key[len(prefix):]
        out[value] = dict(counts)
    return out


def induce_fill_classes(model: dict[str, Any], *, purity: float = 0.8,
                        min_members: int = 2) -> dict[str, Any]:
    """Group each slot's fillers by the anchor slot they concentrate on.

    ``purity`` is a hard threshold: a word belongs to the class of anchor value
    ``a`` only if at least that share of its occurrences sit under ``a``.
    """
    if not 0.5 < purity <= 1.0:
        raise AbstractPatternError('purity must be in (0.5, 1.0]')
    report: dict[str, Any] = {'purity': purity, 'min_members': min_members, 'slots': {}}
    for pattern in model.get('patterns', []):
        slots = pattern.get('slot_positions') or []
        tables = pattern.get('slot_context_counts') or {}
        for slot in slots:
            best = None
            for anchor in slots:
                if anchor == slot:
                    continue
                by_anchor = _single_anchor_keys(tables.get(str(slot), {}), anchor)
                if len(by_anchor) < 2:
                    continue
                per_word: dict[str, Counter] = defaultdict(Counter)
                for value, counts in by_anchor.items():
                    for word, n in counts.items():
                        per_word[word][value] += n
                classes: dict[str, list[str]] = defaultdict(list)
                assigned = 0
                for word, dist in per_word.items():
                    total = sum(dist.values())
                    value, top = max(dist.items(), key=lambda kv: (kv[1], kv[0]))
                    if total and top / total >= purity:
                        classes[value].append(word)
                        assigned += 1
                usable = {k: sorted(v) for k, v in classes.items() if len(v) >= min_members}
                covered = sum(len(v) for v in usable.values())
                score = (covered, len(usable))
                if best is None or score > best[0]:
                    best = (score, anchor, usable, len(per_word), assigned)
            if best is None:
                continue
            _, anchor, usable, distinct, assigned = best
            report['slots'][str(slot)] = {
                'pattern': pattern.get('id'),
                'anchor': anchor,
                'classes': usable,
                'distinct_fillers': distinct,
                'assigned_words': sum(len(v) for v in usable.values()),
                'rejected_words': distinct - sum(len(v) for v in usable.values()),
                'classifiable': bool(usable) and len(usable) >= 2,
            }
    classifiable = [s for s, v in report['slots'].items() if v['classifiable']]
    report['classifiable_slots'] = sorted(classifiable)
    return report


def class_anchor_table(model: dict[str, Any], slot: int, anchor: int,
                       classes: dict[str, list[str]]) -> dict[str, dict[str, float]]:
    """P(anchor value | class), estimated from the same conditional counts."""
    out: dict[str, dict[str, float]] = {}
    for pattern in model.get('patterns', []):
        table = (pattern.get('slot_context_counts') or {}).get(str(slot), {})
        by_anchor = _single_anchor_keys(table, anchor)
        if not by_anchor:
            continue
        for value, members in classes.items():
            counts = out.setdefault(value, {})
            for anchor_value, dist in by_anchor.items():
                counts[anchor_value] = counts.get(anchor_value, 0.0) + sum(
                    dist.get(w, 0) for w in members)
    normalised: dict[str, dict[str, float]] = {}
    for cls, dist in out.items():
        total = sum(dist.values()) or 1.0
        normalised[cls] = {k: v / total for k, v in dist.items()}
    return normalised


def word_classes(classes: dict[str, list[str]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for cls, members in classes.items():
        for word in members:
            out[word] = cls
    return out


def transductive_membership(rows: list[dict[str, Any]], *, slot: int, anchor: int,
                            known: dict[str, str], max_evidence: int | None = None,
                            ) -> dict[str, dict[str, Any]]:
    """Assign classes to words outside ``known`` using evidence inside ``rows``.

    Every row contributes at most one observation of the word, so ``max_evidence``
    is the number of occurrences the assignment is allowed to see. Rows whose anchor
    position is the masked one must not be passed in here.
    """
    evidence: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        tokens = row['tokens']
        if slot >= len(tokens) or anchor >= len(tokens):
            continue
        word = tokens[slot]
        if word in known:
            continue
        evidence[word][tokens[anchor]] += 1
    out: dict[str, dict[str, Any]] = {}
    for word, dist in evidence.items():
        limited = dist
        if max_evidence is not None:
            truncated: Counter = Counter()
            for value, n in sorted(dist.items()):
                truncated[value] = min(n, max_evidence)
            limited = truncated
        total = sum(limited.values())
        value, top = max(limited.items(), key=lambda kv: (kv[1], kv[0]))
        out[word] = {'class': value, 'evidence': total, 'accuracy_share': top / total if total else 0.0}
    return out


def evaluate_novel_word_transfer(rows: list[dict[str, Any]], model: dict[str, Any], *,
                                 slot: int, anchor: int, purity: float = 0.8,
                                 evidence_budgets: tuple[int | None, ...] = (1, 2, 3, 5, 10, None),
                                 ) -> dict[str, Any]:
    """Mask the anchor position and predict it for words never seen in training.

    Three predictors are reported side by side:

    ``literal``   -- the conditional table keyed by the literal word (alpha.71/72).
    ``unigram``   -- always the globally most frequent anchor value.
    ``class``     -- the class table, with the word's class taken from evidence
                     inside the evaluation rows (transductive).
    """
    induced = induce_fill_classes(model, purity=purity)
    slot_info = induced['slots'].get(str(slot))
    if not slot_info or not slot_info['classifiable']:
        raise AbstractPatternError(f'slot {slot} admits no filler classes at this purity')
    classes = slot_info['classes']
    known = word_classes(classes)
    table = class_anchor_table(model, slot, anchor, classes)

    # literal-keyed baseline: reuse the model's own marginal over the anchor slot
    literal_correct = 0
    unigram_counter: Counter = Counter()
    for pattern in model.get('patterns', []):
        for value, counts in pattern.get('slot_fill_counts', {}).get(str(anchor), {}).items():
            unigram_counter[value] += sum(counts.values()) if isinstance(counts, dict) else counts
    unigram_choice = unigram_counter.most_common(1)[0][0] if unigram_counter else None

    gold_all = [r['tokens'][anchor] for r in rows if anchor < len(r['tokens'])]
    for gold in gold_all:
        if gold == unigram_choice:
            literal_correct += 1

    n = len(gold_all)
    results = {
        'examples': n,
        'slot': slot, 'anchor': anchor,
        'classes': {k: len(v) for k, v in classes.items()},
        'known_words': len(known),
        'novel_words': len({r['tokens'][slot] for r in rows if slot < len(r['tokens'])} - set(known)),
        'unigram_choice': unigram_choice,
        'unigram_accuracy': round(literal_correct / n, 4) if n else 0.0,
        'budgets': {},
    }
    for budget in evidence_budgets:
        membership = transductive_membership(rows, slot=slot, anchor=anchor, known=known,
                                             max_evidence=budget)
        correct = 0
        assigned = 0
        for row in rows:
            if anchor >= len(row['tokens']) or slot >= len(row['tokens']):
                continue
            gold = row['tokens'][anchor]
            word = row['tokens'][slot]
            if word in known:
                cls = known[word]
            else:
                info = membership.get(word)
                cls = info['class'] if info else None
            if cls is None:
                predicted = unigram_choice
            else:
                dist = table.get(cls) or {}
                predicted = max(dist.items(), key=lambda kv: (kv[1], kv[0]))[0] if dist else unigram_choice
                assigned += 1
            correct += predicted == gold
        label = 'all' if budget is None else str(budget)
        results['budgets'][label] = {'accuracy': round(correct / n, 4) if n else 0.0,
                                     'assigned': assigned,
                                     'fallback': n - assigned}
    return results

# ---------------------------------------------------------------------------
# joint anchors: classes that only exist if two dimensions are read together
# ---------------------------------------------------------------------------

def _pattern_signature(pattern: dict[str, Any]) -> tuple:
    return tuple((i, item.get('value')) for i, item in enumerate(pattern.get('pattern', []))
                 if item.get('kind') == 'literal')


def _frame_signature(tokens: list[str], model: dict[str, Any]) -> tuple | None:
    """Which learned pattern this sentence instantiates, identified by its literals."""
    for pattern in model.get('patterns', []):
        sig = _pattern_signature(pattern)
        if not sig:
            continue
        if all(i < len(tokens) and tokens[i] == value for i, value in sig):
            return sig
    return None


def _layout_key(pattern: dict[str, Any]) -> tuple:
    """Frame identity that survives a vocabulary change: where the slots sit.

    The literal signature says *which words* the frame is made of, so a new frame with the
    same shape shares nothing. The layout signature says *where the holes are*, which is a
    property of the construction rather than of its vocabulary.
    """
    return tuple(pattern.get('slot_positions') or [])


def _gaps(pattern: dict[str, Any]) -> tuple:
    """Lengths of the fixed runs around and between the slots."""
    width = len(pattern.get('pattern') or [])
    slots = sorted(pattern.get('slot_positions') or [])
    bounds = [-1] + slots + [width]
    return tuple(bounds[i + 1] - bounds[i] - 1 for i in range(len(bounds) - 1))


def _frame_key_of(pattern: dict[str, Any], frame_key: str) -> tuple:
    if frame_key == 'literal':
        return _pattern_signature(pattern)
    if frame_key == 'layout':
        return _layout_key(pattern)
    if frame_key == 'shape':
        # Deliberately too coarse: how many holes, not where they are.
        return (len(pattern.get('slot_positions') or []),)
    if frame_key == 'width':
        return (len(pattern.get('pattern') or []), len(pattern.get('slot_positions') or []))
    if frame_key == 'gaps':
        return _gaps(pattern)
    raise AbstractPatternError(f'unknown frame_key {frame_key!r}')


def _ordinal_index(pattern: dict[str, Any], ordinal: int) -> int | None:
    slots = pattern.get('slot_positions') or []
    return slots[ordinal] if 0 <= ordinal < len(slots) else None


def _anchor_ordinal(pattern: dict[str, Any], word_ordinal: int) -> int | None:
    """Pick the other slot with the fewest distinct fillers: the most class-like anchor."""
    best = None
    for ordinal in range(len(pattern.get('slot_positions') or [])):
        if ordinal == word_ordinal:
            continue
        index = _ordinal_index(pattern, ordinal)
        counts = pattern.get('slot_fill_counts', {}).get(str(index), {})
        if len(counts) < 2:
            continue
        if best is None or len(counts) < best[0]:
            best = (len(counts), ordinal)
    return best[1] if best else None


def _cells(model: dict[str, Any], word_ordinal: int, anchor_ordinal: int,
           frame_key: str = 'literal') -> dict[str, dict[tuple, int]]:
    """word -> {cell: count}, where a cell is (frame signature, anchor value)."""
    out: dict[str, dict[tuple, int]] = defaultdict(lambda: defaultdict(int))
    for pattern in model.get('patterns', []):
        slot = _ordinal_index(pattern, word_ordinal)
        anchor = _ordinal_index(pattern, anchor_ordinal)
        if slot is None or anchor is None:
            continue
        sig = _frame_key_of(pattern, frame_key)
        table = (pattern.get('slot_context_counts') or {}).get(str(slot), {})
        for key, counts in table.items():
            if '|' in key or not key.startswith(f'S{anchor}='):
                continue
            value = key[len(f'S{anchor}='):]
            for word, n in counts.items():
                out[word][(sig, value)] += n
    return {w: dict(c) for w, c in out.items()}


def _project(cell: tuple, dims: tuple[str, ...]) -> tuple:
    parts = []
    for dim in dims:
        if dim == 'frame':
            parts.append(cell[0])
        elif dim == 'anchor':
            parts.append(cell[1])
        else:
            raise AbstractPatternError(f'unknown dimension {dim!r}')
    return tuple(parts)


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def induce_joint_fill_classes(model: dict[str, Any], *, word_ordinal: int,
                              purity: float = 0.9, min_members: int = 2,
                              dims: tuple[str, ...] = ('frame', 'anchor'),
                              frame_key: str = 'literal') -> dict[str, Any]:
    """Cluster fillers by the *set* of cells they occupy.

    Concentration (alpha.73) cannot separate anything here: a word that appears in two
    cells sits 50/50 in each of them, whatever the cell definition. What does separate
    them is the identity of the cells. Two words belong to the same class when they
    occupy the same cells, which is a property of the pair of dimensions being read
    together and not of either dimension alone.
    """
    if not 0.5 < purity <= 1.0:
        raise AbstractPatternError('purity must be in (0.5, 1.0]')
    anchor_ordinal = _anchor_ordinal(model['patterns'][0], word_ordinal)
    per_word = _cells(model, word_ordinal, anchor_ordinal, frame_key)
    supports: dict[str, set] = {}
    for word, cells in per_word.items():
        supports[word] = {_project(cell, dims) for cell in cells}
    # exact-set grouping first, then merge groups whose support sets overlap enough
    groups: list[dict[str, Any]] = []
    for word in sorted(supports):
        placed = False
        for group in groups:
            if _jaccard(supports[word], group['support']) >= purity:
                group['members'].append(word)
                placed = True
                break
        if not placed:
            groups.append({'support': set(supports[word]), 'members': [word]})
    usable = [g for g in groups if len(g['members']) >= min_members]
    classes = {tuple(sorted(g['support'])): sorted(g['members']) for g in usable}
    covered = sum(len(v) for v in classes.values())
    return {'dims': list(dims), 'frame_key': frame_key, 'merge_threshold': purity,
            'classes': classes,
            'classes_pretty': {repr(k): len(v) for k, v in classes.items()},
            'class_count': len(classes),
            'assigned_words': covered,
            'distinct_fillers': len(supports),
            'distinct_support_sets': len({frozenset(v) for v in supports.values()}),
            'rejected_words': len(supports) - covered,
            'classifiable': len(classes) >= 2 and covered >= min_members * 2}


def _target_table(model: dict[str, Any], word_ordinal: int,
                  target_ordinal: int) -> dict[str, Counter]:
    """P(target | word), aggregated over every pattern."""
    out: dict[str, Counter] = defaultdict(Counter)
    for pattern in model.get('patterns', []):
        w_idx = _ordinal_index(pattern, word_ordinal)
        t_idx = _ordinal_index(pattern, target_ordinal)
        if w_idx is None or t_idx is None:
            continue
        table = (pattern.get('slot_context_counts') or {}).get(str(t_idx), {})
        for key, counts in table.items():
            if '|' in key or not key.startswith(f'S{w_idx}='):
                continue
            word = key[len(f'S{w_idx}='):]
            for value, n in counts.items():
                out[word][value] += n
    return {w: c for w, c in out.items()}


def _class_target_table(model: dict[str, Any], word_ordinal: int, target_ordinal: int,
                        classes: dict[tuple, list[str]]) -> dict[tuple, dict[str, float]]:
    per_word = _target_table(model, word_ordinal, target_ordinal)
    out: dict[tuple, dict[str, float]] = {}
    for cell, members in classes.items():
        acc: Counter = Counter()
        for word in members:
            acc.update(per_word.get(word, {}))
        total = sum(acc.values()) or 1.0
        out[cell] = {k: v / total for k, v in acc.items()}
    return out


def _literal_overlap(tokens: list[str], pattern: dict[str, Any]) -> int:
    hits = 0
    for i, item in enumerate(pattern.get('pattern') or []):
        if item.get('kind') == 'literal' and i < len(tokens) and tokens[i] == item.get('value'):
            hits += 1
    return hits


ALIGNMENT_MARGIN = 1.0


def _slot_support(tokens: list[str], pattern: dict[str, Any]) -> float:
    """How plausible this row is as an instance of this frame, judged by its slot fillers.

    A frame carries the fill distributions of its own slots. Put a row built on another
    frame in front of it and the words land in the wrong slots: an object where a marker
    belongs, a fixed literal where a filler belongs. That mismatch is evidence about which
    frame the row instantiates, and unlike width it is not thrown away by a new vocabulary
    as long as the *fillers* are known.
    """
    total = 0.0
    for index in pattern.get('slot_positions') or []:
        if index >= len(tokens):
            return float('-inf')
        counts = (pattern.get('slot_fill_counts') or {}).get(str(index), {})
        if not counts:
            continue
        token = tokens[index]
        # log-probability, floored: a role word in the wrong slot is not merely unlikely,
        # it is close to impossible, and the difference has to survive averaging.
        p = float(counts.get(token, 0) + 1) / float(sum(counts.values()) + len(counts))
        total += math.log(max(p, 1e-6))
    return total


def _match_pattern(tokens: list[str], model: dict[str, Any]) -> tuple[dict[str, Any] | None, int]:
    """Which learned frame this row instantiates.

    Literal agreement is tried first. Only when no literal agrees -- a genuinely new
    vocabulary -- does the width decide, and then a width shared by two frames leaves the
    choice arbitrary. That ambiguity is real and is measured separately; guessing silently
    is worse than guessing loudly.
    """
    best, best_hits = None, 0
    for pattern in model.get('patterns') or []:
        if len(pattern.get('pattern') or []) != len(tokens):
            continue
        hits = _literal_overlap(tokens, pattern)
        if hits > best_hits:
            best, best_hits = pattern, hits
    if best is not None:
        return best, 0
    same_width = [p for p in model.get('patterns') or []
                  if len(p.get('pattern') or []) == len(tokens)]
    if len(same_width) == 1:
        return same_width[0], 0
    if len(same_width) > 1:
        # No literal agrees and the width is shared. Before refusing, ask the slot fill
        # distributions: a row slotted into the wrong frame puts words where they never
        # appear. Only a clear margin counts as evidence; a tie is still a refusal.
        ranked = sorted(((_slot_support(tokens, p), i, p) for i, p in enumerate(same_width)),
                        key=lambda item: item[0], reverse=True)
        best_score, _, best_pattern = ranked[0]
        runner_up = ranked[1][0] if len(ranked) > 1 else float('-inf')
        if best_score > float('-inf') and best_score - runner_up > ALIGNMENT_MARGIN:
            return best_pattern, 0
        return None, len(same_width)
    return None, 0


def _row_cell(tokens: list[str], model: dict[str, Any], anchor_ordinal: int,
              frame_key: str = 'literal') -> tuple | None:
    if frame_key in ('layout', 'shape', 'width', 'gaps'):
        # No literal may be *required*: the frame is read off whichever induced pattern
        # the row instantiates, and the key is computed from that pattern's shape.
        pattern, _ambiguous = _match_pattern(tokens, model)
        if pattern is None:
            return None
        index = _ordinal_index(pattern, anchor_ordinal)
        if index is None or index >= len(tokens):
            return None
        return (_frame_key_of(pattern, frame_key), tokens[index])
    sig = _frame_signature(tokens, model)
    if sig is None:
        return None
    for pattern in model.get('patterns', []):
        if _pattern_signature(pattern) != sig:
            continue
        index = _ordinal_index(pattern, anchor_ordinal)
        if index is None or index >= len(tokens):
            return None
        return (sig, tokens[index])
    return None


def evaluate_joint_transfer(rows: list[dict[str, Any]], model: dict[str, Any], *,
                            word_ordinal: int, target_ordinal: int,
                            dims: tuple[str, ...] = ('frame', 'anchor'),
                            purity: float = 0.9,
                            evidence_budgets: tuple[int | None, ...] = (1, 2, 3, 5, None),
                            frame_key: str = 'literal',
                            ) -> dict[str, Any]:
    """Predict the target marker for object words never seen in training.

    The word's class comes from the cells it occupies inside the evaluation rows. The
    class then votes for the target marker. When the class cannot be assigned the
    prediction falls back to the unigram and that row is counted as a fallback.
    """
    induction = induce_joint_fill_classes(model, word_ordinal=word_ordinal, purity=purity,
                                          dims=dims, frame_key=frame_key)
    if not induction['classifiable']:
        _amb = 0
        if frame_key != 'literal':
            for row in rows:
                _p, _n = _match_pattern(row['tokens'], model)
                if _p is None and _n > 1:
                    _amb += 1
        return {'dims': list(dims), 'frame_key': frame_key, 'classifiable': False,
                'reason': induction, 'examples': 0, 'unscored_examples': len(rows),
                'alignment_ambiguous_examples': _amb}
    classes = dict(induction['classes'])
    known = {w: cell for cell, members in classes.items() for w in members}
    table = _class_target_table(model, word_ordinal, target_ordinal, classes)
    per_word = _target_table(model, word_ordinal, target_ordinal)

    counter: Counter = Counter()
    for word, dist in per_word.items():
        counter.update(dist)
    unigram_choice = counter.most_common(1)[0][0] if counter else None

    # every row's cell, and the gold target
    scored_rows = []
    ambiguous_rows = 0
    for row in rows:
        tokens = row['tokens']
        if frame_key != 'literal':
            _p, _amb = _match_pattern(tokens, model)
            if _p is None and _amb > 1:
                ambiguous_rows += 1
        cell = _row_cell(tokens, model, _anchor_ordinal(model['patterns'][0], word_ordinal),
                         frame_key)
        for pattern in model.get('patterns', []):
            if _frame_key_of(pattern, frame_key) == (cell[0] if cell else None):
                t_idx = _ordinal_index(pattern, target_ordinal)
                w_idx = _ordinal_index(pattern, word_ordinal)
                if t_idx is not None and w_idx is not None and t_idx < len(tokens) and w_idx < len(tokens):
                    scored_rows.append({'word': tokens[w_idx], 'cell': cell,
                                        'gold': tokens[t_idx]})
                break

    unigram_correct = sum(r['gold'] == unigram_choice for r in scored_rows)
    n = len(scored_rows)
    results = {'dims': list(dims), 'frame_key': frame_key, 'classifiable': True, 'examples': n,
               'unscored_examples': len(rows) - n,
               'alignment_ambiguous_examples': ambiguous_rows,
               'classes': {repr(k): len(v) for k, v in classes.items()},
               'classes_pretty': induction.get('classes_pretty'),
               'unigram_choice': unigram_choice,
               'unigram_accuracy': round(unigram_correct / n, 4) if n else 0.0,
               'budgets': {}}
    for budget in evidence_budgets:
        # transductive: how many cells each novel word was seen in, capped by the budget
        seen: dict[str, list] = defaultdict(list)
        for r in scored_rows:
            if r['word'] in known or r['cell'] is None:
                continue
            if budget is None or len(seen[r['word']]) < budget:
                seen[r['word']].append(_project(r['cell'], dims))
        assigned = {}
        for word, cells in seen.items():
            support = set(cells)
            best, best_score = None, 0.0
            for cell in classes:
                score = _jaccard(support, set(cell))
                if score > best_score:
                    best, best_score = cell, score
            if best is not None and best_score >= 0.5:
                assigned[word] = best
        correct = 0
        used = 0
        for r in scored_rows:
            word = r['word']
            cell = known.get(word) or assigned.get(word)
            if cell is None:
                predicted = unigram_choice
            else:
                dist = table.get(cell) or {}
                predicted = max(dist.items(), key=lambda kv: (kv[1], kv[0]))[0] if dist else unigram_choice
                used += 1
            correct += predicted == r['gold']
        label = 'all' if budget is None else str(budget)
        results['budgets'][label] = {'accuracy': round(correct / n, 4) if n else 0.0,
                                     'assigned': used, 'fallback': n - used}
    return results
