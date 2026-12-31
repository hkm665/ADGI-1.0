"""Experimental Boundary-Aware Phrase Lexicon tokenizer.

Candidate discovery uses a generalized suffix automaton with linear state
count in the number of lexical spans. Candidate scoring is work-budgeted and
can still be quadratic across many distinct candidates; this is not yet a
production/full-corpus miner.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import operator
import unicodedata
from typing import Iterable, Iterator, Mapping, Sequence


def _integer(value, field: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{field} must be an integer, not bool")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{field} must be an integer") from exc


def _is_han(char: str) -> bool:
    code = ord(char)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x3134F
    )


def _lexical_spans(text: str) -> tuple[bytes, ...]:
    """Split text into reversible descriptive spans, never semantic classes."""
    spans: list[bytes] = []
    current: list[str] = []
    current_kind: str | None = None

    def flush() -> None:
        nonlocal current, current_kind
        if current:
            spans.append("".join(current).encode("utf-8"))
        current = []
        current_kind = None

    for char in text:
        if char.isspace():
            kind = "space"
        elif _is_han(char):
            kind = "han"
        elif unicodedata.category(char)[0] in ("L", "M", "N"):
            kind = "word"
        else:
            kind = "symbol"

        if kind == "han" or kind == "symbol":
            flush()
            spans.append(char.encode("utf-8"))
        elif kind != current_kind:
            flush()
            current = [char]
            current_kind = kind
        else:
            current.append(char)
    flush()
    return tuple(spans)


def _lexical_span_count(text: str, *, stop_after: int | None = None) -> int:
    """Count reversible lexical spans without materializing or encoding them.

    When stop_after is supplied, return as soon as the count exceeds that
    threshold. This is equivalent to len(_lexical_spans(text)) but avoids
    scanning the remainder of long candidates that already violate a small
    max_phrase_units limit.
    """
    count = 0
    current_kind: str | None = None
    for char in text:
        if char.isspace():
            kind = "space"
        elif _is_han(char):
            kind = "han"
        elif unicodedata.category(char)[0] in ("L", "M", "N"):
            kind = "word"
        else:
            kind = "symbol"
        if kind == "han" or kind == "symbol":
            if current_kind is not None:
                count += 1
                current_kind = None
            count += 1
        elif kind != current_kind:
            if current_kind is not None:
                count += 1
            current_kind = kind
        if stop_after is not None and count > stop_after:
            return count
    if current_kind is not None:
        count += 1
    return count


def _tokenizer_mining_sequence(
    text: str,
    tokenizer: "BoundaryAwarePhraseTokenizer",
) -> tuple[bytes, ...]:
    """Preserve existing phrase IDs while retaining lexical mining boundaries.

    Consecutive byte-fallback IDs are reassembled and split with the same
    reversible lexical-span policy. Existing phrase IDs remain atomic units,
    so extension candidates can include an already-known phrase.
    """
    units: list[bytes] = []
    fallback = bytearray()

    def flush_fallback() -> None:
        if not fallback:
            return
        raw = bytes(fallback)
        fallback.clear()
        decoded = raw.decode("utf-8", errors="strict")
        units.extend(_lexical_spans(decoded))

    for token_id in tokenizer.encode(text, add_bos=False, add_eos=False):
        if token_id >= tokenizer.BASE_VOCAB_SIZE:
            flush_fallback()
            units.append(tokenizer.phrases[token_id - tokenizer.BASE_VOCAB_SIZE])
        else:
            fallback.append(token_id - 4)
    flush_fallback()
    return tuple(units)


def _suffix_automaton_candidates(
    sequences: Sequence[Sequence[bytes]],
    *,
    consume_work,
    include_all_lengths: bool = False,
) -> tuple[tuple[int, int, int], ...] | Iterator[tuple[int, int, int]]:
    """Return repeated variable-length substrings using O(total spans) states."""
    states = [{
        "next": {},
        "link": -1,
        "length": 0,
        "first_end": None,
        "occurrences": 0,
    }]
    for doc_index, sequence in enumerate(sequences):
        last = 0
        for position, token in enumerate(sequence):
            consume_work()
            current = len(states)
            states.append({
                "next": {},
                "link": 0,
                "length": states[last]["length"] + 1,
                "first_end": (doc_index, position),
                "occurrences": 1,
            })
            parent = last
            while parent != -1 and token not in states[parent]["next"]:
                consume_work()
                states[parent]["next"][token] = current
                parent = states[parent]["link"]
            if parent == -1:
                states[current]["link"] = 0
            else:
                target = states[parent]["next"][token]
                if states[parent]["length"] + 1 == states[target]["length"]:
                    states[current]["link"] = target
                else:
                    clone = len(states)
                    consume_work(len(states[target]["next"]))
                    states.append({
                        "next": dict(states[target]["next"]),
                        "link": states[target]["link"],
                        "length": states[parent]["length"] + 1,
                        "first_end": states[target]["first_end"],
                        "occurrences": 0,
                    })
                    while parent != -1 and states[parent]["next"].get(token) == target:
                        consume_work()
                        states[parent]["next"][token] = clone
                        parent = states[parent]["link"]
                    states[target]["link"] = clone
                    states[current]["link"] = clone
            last = current

    # Suffix-link propagation counts occurrences over all documents. Each
    # document starts from root, so no candidate can cross a document boundary.
    state_count = len(states) - 1
    consume_work(state_count * max(1, state_count.bit_length()))
    order = sorted(range(1, len(states)), key=lambda item: states[item]["length"], reverse=True)
    for state_index in order:
        consume_work()
        parent = states[state_index]["link"]
        if parent >= 0:
            states[parent]["occurrences"] += states[state_index]["occurrences"]

    # A suffix-automaton state represents every substring length in
    # (link.length, state.length]. Returning only the longest representative
    # is sufficient for occurrence discovery, but not for exact greedy
    # description-length ranking: a shorter suffix can be much cheaper when
    # the longer representative contains an already-selected phrase token.
    # Keep the legacy O(states) profile mode, and lazily enumerate the full
    # interval for the exact miner so memory remains O(states).
    if include_all_lengths:
        def iter_all_lengths():
            for state in states[1:]:
                if state["occurrences"] < 2:
                    continue
                doc_index, end_position = state["first_end"]
                parent_length = states[state["link"]]["length"] if state["link"] >= 0 else 0
                for length in range(parent_length + 1, state["length"] + 1):
                    consume_work()
                    yield (doc_index, end_position, length)
        return iter_all_lengths()

    candidates = []
    for state in states[1:]:
        consume_work()
        if state["occurrences"] < 2:
            continue
        doc_index, end_position = state["first_end"]
        candidates.append((doc_index, end_position, state["length"]))
    return tuple(candidates)


def _candidate_occurrences(candidate, sequences, consume_work, *, document_indices=None):
    """Find exact occurrences with KMP, optionally scanning a proven candidate-document superset."""
    prefix = [0] * len(candidate)
    matched = 0
    for index in range(1, len(candidate)):
        while matched and candidate[index] != candidate[matched]:
            consume_work()
            matched = prefix[matched - 1]
        consume_work()
        if candidate[index] == candidate[matched]:
            matched += 1
        prefix[index] = matched

    by_doc: dict[int, list[int]] = defaultdict(list)
    indices = range(len(sequences)) if document_indices is None else document_indices
    for doc_index in indices:
        sequence = sequences[doc_index]
        matched = 0
        for position, token in enumerate(sequence):
            while matched and token != candidate[matched]:
                consume_work()
                matched = prefix[matched - 1]
            consume_work()
            if token == candidate[matched]:
                matched += 1
            if matched == len(candidate):
                by_doc[doc_index].append(position - len(candidate) + 1)
                matched = prefix[matched - 1]
    return by_doc


def _fixed_width_token_id_stream_size(token_ids: Sequence[int]) -> int:
    """Return the frozen comparison size: eight bytes per unsigned 64-bit ID."""
    for token_id in token_ids:
        token_id = _integer(token_id, "token ID")
        if token_id < 0 or token_id >= 1 << 64:
            raise ValueError("token IDs must fit unsigned 64-bit serialization")
    return 8 * len(token_ids)


def _canonical_tokenizer_metadata_size(tokenizer: "BoundaryAwarePhraseTokenizer") -> int:
    """Canonical compact JSON byte count, matching the documented comparison format."""
    encoded = json.dumps(
        tokenizer.to_metadata(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return len(encoded)


def _serialized_document_stream_size(
    document: str,
    tokenizer: "BoundaryAwarePhraseTokenizer",
    *,
    consume_work,
) -> int:
    token_ids = tokenizer.encode(document, add_bos=False, add_eos=False)
    consume_work(max(1, len(document.encode("utf-8")) + len(token_ids)))
    # encode() is the trusted producer of in-range integer IDs. The public
    # checked helper remains available for untrusted/arbitrary ID sequences;
    # repeating its per-ID validation here dominated the hot scoring path.
    return 8 * len(token_ids)


def _serialized_document_stream_size_with_candidate_phrase(
    document: str,
    tokenizer: "BoundaryAwarePhraseTokenizer",
    phrase: bytes,
    *,
    consume_work,
) -> int:
    """Measure exact longest-match stream size without rebuilding a candidate trie."""
    data = document.encode("utf-8")
    if not phrase:
        raise ValueError("candidate phrase cannot be empty")
    index = 0
    token_count = 0
    while index < len(data):
        node = tokenizer._trie
        cursor = index
        best_end = index
        while cursor < len(data) and data[cursor] in node:
            node = node[data[cursor]]
            cursor += 1
            if node.get(None) is not None:
                best_end = cursor
        candidate_end = index + len(phrase)
        if (
            candidate_end <= len(data)
            and candidate_end > best_end
            and data.startswith(phrase, index)
        ):
            best_end = candidate_end
        index = best_end if best_end > index else index + 1
        token_count += 1
    consume_work(max(1, len(data) + token_count))
    return 8 * token_count


def _token_stream_boundary_index(
    data: bytes,
    tokenizer: "BoundaryAwarePhraseTokenizer",
    *,
    consume_work,
) -> dict[int, int]:
    """Map byte offsets at greedy-token boundaries to token indices."""
    boundaries = {0: 0}
    cursor = 0
    token_index = 0
    while cursor < len(data):
        node = tokenizer._trie
        probe = cursor
        best_end = cursor
        while probe < len(data) and data[probe] in node:
            node = node[data[probe]]
            probe += 1
            if node.get(None) is not None:
                best_end = probe
        cursor = best_end if best_end > cursor else cursor + 1
        token_index += 1
        boundaries[cursor] = token_index
    consume_work(max(1, len(data) + token_index))
    return boundaries


def _serialized_document_stream_size_with_candidate_boundaries(
    baseline_stream_bytes: int,
    data: bytes,
    boundary_index: dict[int, int],
    tokenizer: "BoundaryAwarePhraseTokenizer",
    phrase: bytes,
    *,
    consume_work,
    scan_stats: dict | None = None,
    occurrence_starts: Sequence[int] | None = None,
) -> int:
    """Compute exact stream cost by rescanning only changed tokenization regions.

    When occurrence_starts is supplied, starts are exact baseline token-boundary
    byte offsets obtained from the KMP token-sequence scan. This avoids a second
    full raw-byte substring search for every candidate. The legacy raw-byte path
    remains available as a differential oracle.
    """
    if not phrase:
        raise ValueError("candidate phrase cannot be empty")
    result_bytes = baseline_stream_bytes
    search_from = 0
    data_length = len(data)
    retokenized_bytes = 0
    if occurrence_starts is None:
        starts = None
    else:
        starts = iter(occurrence_starts)
    while True:
        if starts is None:
            start = data.find(phrase, search_from)
            if start < 0:
                break
        else:
            start = next(starts, None)
            if start is None:
                break
            if start < search_from:
                continue
        if start not in boundary_index:
            search_from = start + 1
            continue
        cursor = start
        new_token_count = 0
        while cursor < data_length:
            node = tokenizer._trie
            probe = cursor
            best_end = cursor
            while probe < data_length and data[probe] in node:
                node = node[data[probe]]
                probe += 1
                if node.get(None) is not None:
                    best_end = probe
            candidate_end = cursor + len(phrase)
            if (
                candidate_end <= data_length
                and candidate_end > best_end
                and data.startswith(phrase, cursor)
            ):
                best_end = candidate_end
            cursor = best_end if best_end > cursor else cursor + 1
            new_token_count += 1
            consume_work(max(1, cursor - start))
            if cursor in boundary_index:
                break
        old_token_count = boundary_index[cursor] - boundary_index[start]
        result_bytes += 8 * (new_token_count - old_token_count)
        retokenized_bytes += cursor - start
        search_from = cursor
    if scan_stats is not None:
        scan_stats["candidate_document_bytes_retokenized"] += retokenized_bytes
    return result_bytes


def _metadata_size_after_appending_phrase(
    tokenizer: "BoundaryAwarePhraseTokenizer",
    phrase: bytes,
    base_metadata_size: int,
) -> int:
    """Exact canonical metadata byte size for appending one phrase.

    The snapshot schema is fixed-width apart from vocab_size and phrases_hex.
    Fingerprints always serialize to 64 ASCII hex characters, so their content
    changes do not change metadata length.
    """
    phrase_entry_bytes = 2 * len(phrase) + 2  # JSON quotes around phrase.hex()
    if tokenizer.phrases:
        phrase_entry_bytes += 1  # comma in the phrases_hex array
    vocab_size_delta = (
        len(str(tokenizer.vocab_size + 1)) - len(str(tokenizer.vocab_size))
    )
    return base_metadata_size + phrase_entry_bytes + vocab_size_delta


def _serialized_corpus_cost(
    documents: Sequence[str],
    tokenizer: "BoundaryAwarePhraseTokenizer",
    *,
    consume_work,
) -> int:
    """Exact comparison cost: fixed-width uint64 token IDs plus canonical metadata bytes."""
    stream_bytes = sum(
        _serialized_document_stream_size(
            document, tokenizer, consume_work=consume_work
        )
        for document in documents
    )
    return stream_bytes + _canonical_tokenizer_metadata_size(tokenizer)


def _token_count_with_tokenizer_bytes(
    data: bytes,
    tokenizer: "BoundaryAwarePhraseTokenizer",
) -> int:
    """Count longest-match tokens without allocating the token-ID list."""
    index = 0
    token_count = 0
    while index < len(data):
        node = tokenizer._trie
        cursor = index
        best_end = index
        while cursor < len(data) and data[cursor] in node:
            node = node[data[cursor]]
            cursor += 1
            if node.get(None) is not None:
                best_end = cursor
        index = best_end if best_end > index else index + 1
        token_count += 1
    return token_count


def _candidate_gain_upper_bound(
    phrase: bytes,
    document_bytes: Sequence[bytes],
    current_tokenizer: "BoundaryAwarePhraseTokenizer",
    metadata_delta: int,
    *,
    consume_work,
) -> int:
    """Return a safe net-gain upper bound without scanning document contents.

    A document of N bytes can contain at most floor(N / phrase_bytes) disjoint
    matches. Isolated current-tokenizer encoding upper-bounds the token savings
    per occurrence; contextual longest-match interactions can only reduce it.
    This per-document bound is tighter than a single corpus-wide bound while
    remaining cheap for pre-KMP pruning.
    """
    phrase.decode("utf-8", errors="strict")
    isolated_token_count = _token_count_with_tokenizer_bytes(
        phrase, current_tokenizer
    )
    consume_work(max(1, len(phrase) + isolated_token_count))
    if not phrase:
        return -metadata_delta
    max_occurrences = 0
    for document in document_bytes:
        consume_work(1)
        max_occurrences += len(document) // len(phrase)
    max_stream_savings = max(0, isolated_token_count - 1) * max_occurrences * 8
    return max_stream_savings - metadata_delta


def _mine_phrases(
    documents: Sequence[str],
    *,
    max_mining_work: int,
    max_new_tokens: int | None = None,
    max_phrase_units: int | None = None,
    enable_pruning: bool = True,
    parent_tokenizer: "BoundaryAwarePhraseTokenizer | None" = None,
    stats: dict | None = None,
) -> tuple[bytes, ...]:
    # Sorting makes candidate selection independent of input iterable order.
    sequence_tokenizer = parent_tokenizer or BoundaryAwarePhraseTokenizer()
    entries = [
        (_tokenizer_mining_sequence(text, sequence_tokenizer), text.encode("utf-8"))
        for text in documents
        if text
    ]
    entries.sort(key=lambda item: tuple(item[0]))
    if stats is not None:
        stats.clear()
        stats.update({
            "work_units_consumed": 0,
            "candidate_descriptors": 0,
            "duplicate_candidate_phrases_skipped": 0,
            "candidate_upper_bound_cache_hits": 0,
            "branch_bound_pruned_candidates": 0,
            "exact_candidate_evaluations": 0,
            "candidate_document_reencodes": 0,
            "candidate_document_bytes_reencoded": 0,
            "candidate_document_boundary_scans": 0,
            "candidate_occurrence_documents_scanned": 0,
            "candidate_document_bytes_searched": 0,
            "candidate_document_bytes_retokenized": 0,
            "max_affected_documents_per_candidate": 0,
            "selected_document_retokenizations": 0,
            "selected_document_bytes_retokenized": 0,
        })
    if not entries:
        return ()
    sequences = [list(sequence) for sequence, _ in entries]
    document_bytes = [raw for _, raw in entries]
    documents_text = [raw.decode("utf-8") for raw in document_bytes]
    selected: list[bytes] = []
    work = 0
    def consume_work(amount: int = 1) -> None:
        nonlocal work
        work += amount
        if stats is not None:
            stats["work_units_consumed"] = work
        if work > max_mining_work:
            raise ValueError(
                "phrase miner exceeded max_mining_work; reduce the synthetic corpus "
                "or raise the explicit work budget after review"
            )

    # Exact, compact document candidate index. Any occurrence of a phrase
    # contains both its first and last byte-pair, so intersecting these
    # per-bigram document bitsets is a no-false-negative filter.
    document_bigram_masks: dict[int, int] = {}
    for doc_index, document in enumerate(document_bytes):
        consume_work(max(1, len(document)))
        bit = 1 << doc_index
        for pair in {
            (document[offset] << 8) | document[offset + 1]
            for offset in range(max(0, len(document) - 1))
        }:
            document_bigram_masks[pair] = document_bigram_masks.get(pair, 0) | bit

    if parent_tokenizer is None:
        current_tokenizer = BoundaryAwarePhraseTokenizer()
        result_parent_fingerprint = None
        result_lineage_fingerprints = ()
    else:
        # Compare the first extension candidate against the actual parent
        # snapshot. The proposed child fingerprint/lineage is charged in the
        # candidate metadata, not silently installed in the baseline.
        current_tokenizer = parent_tokenizer
        result_parent_fingerprint = parent_tokenizer.fingerprint
        result_lineage_fingerprints = (
            *parent_tokenizer.lineage_fingerprints,
            parent_tokenizer.fingerprint,
        )
    current_metadata_size = _canonical_tokenizer_metadata_size(current_tokenizer)
    candidate_base_tokenizer = type(current_tokenizer)(
        current_tokenizer.phrases,
        parent_fingerprint=result_parent_fingerprint,
        lineage_fingerprints=result_lineage_fingerprints,
    )
    candidate_base_metadata_size = _canonical_tokenizer_metadata_size(
        candidate_base_tokenizer
    )
    selected_set: set[bytes] = set(current_tokenizer.phrases)
    current_document_stream_bytes = [
        _serialized_document_stream_size(
            document, current_tokenizer, consume_work=consume_work
        )
        for document in documents_text
    ]
    current_document_boundaries = [
        _token_stream_boundary_index(data, current_tokenizer, consume_work=consume_work)
        for data in document_bytes
    ]
    # Byte offsets corresponding to each lexical token position. These are
    # computed once and let exact KMP occurrences drive candidate retokenization.
    document_token_byte_offsets = []
    for sequence in sequences:
        offsets = [0]
        for token in sequence:
            offsets.append(offsets[-1] + len(token))
        document_token_byte_offsets.append(offsets)
    current_cost = sum(current_document_stream_bytes) + current_metadata_size

    while max_new_tokens is None or len(selected) < max_new_tokens:
        candidates = _suffix_automaton_candidates(
            sequences, consume_work=consume_work, include_all_lengths=True
        )
        best = None
        best_gain = 0
        upper_gain_cache: dict[bytes, int] = {}
        scored_candidate_phrases: set[bytes] = set()
        for doc_index, end_position, candidate_length in candidates:
            if stats is not None:
                stats["candidate_descriptors"] += 1
            consume_work(candidate_length)
            candidate = tuple(
                sequences[doc_index][end_position - candidate_length + 1:end_position + 1]
            )
            phrase = b"".join(candidate)
            if phrase in scored_candidate_phrases:
                if stats is not None:
                    stats["duplicate_candidate_phrases_skipped"] += 1
                continue
            if max_phrase_units is not None:
                # Joining lexical spans can change boundary classification at
                # the phrase edge (e.g. a leading space plus adjacent Han chars).
                # Enforce the limit on the phrase's own reversible segmentation,
                # not only on the source candidate span count.
                phrase_text = phrase.decode("utf-8", errors="strict")
                if _lexical_span_count(phrase_text, stop_after=max_phrase_units) > max_phrase_units:
                    continue
            if phrase in selected_set:
                continue
            candidate_metadata_size = _metadata_size_after_appending_phrase(
                current_tokenizer,
                phrase,
                candidate_base_metadata_size,
            )
            metadata_delta = candidate_metadata_size - current_metadata_size
            # Apply the safe upper bound before KMP occurrence scans. This
            # cannot change the selected greedy candidate; it only avoids
            # exact-position work for candidates that cannot beat best_gain.
            if phrase in upper_gain_cache:
                upper_gain = upper_gain_cache[phrase]
                if stats is not None:
                    stats["candidate_upper_bound_cache_hits"] += 1
            else:
                upper_gain = _candidate_gain_upper_bound(
                    phrase,
                    document_bytes,
                    current_tokenizer,
                    metadata_delta,
                    consume_work=consume_work,
                )
                upper_gain_cache[phrase] = upper_gain
            if enable_pruning and (
                upper_gain < best_gain
                or (
                    upper_gain == best_gain
                    and (best is None or phrase >= best[1])
                )
            ):
                if stats is not None:
                    stats["branch_bound_pruned_candidates"] += 1
                continue
            affected_documents: set[int] = set()
            if len(phrase) >= 2:
                first_pair = (phrase[0] << 8) | phrase[1]
                last_pair = (phrase[-2] << 8) | phrase[-1]
                candidate_doc_mask = (
                    document_bigram_masks.get(first_pair, 0)
                    & document_bigram_masks.get(last_pair, 0)
                )
                while candidate_doc_mask:
                    lowest_bit = candidate_doc_mask & -candidate_doc_mask
                    doc_index = lowest_bit.bit_length() - 1
                    candidate_doc_mask ^= lowest_bit
                    consume_work(max(1, len(document_bytes[doc_index])))
                    if phrase in document_bytes[doc_index]:
                        affected_documents.add(doc_index)
                # Any exact token-sequence occurrence necessarily contains
                # both byte-pair sentinels in the same raw document. The
                # filter is therefore a no-false-negative superset; KMP still
                # verifies exact token boundaries and positions.
                candidate_document_indices = sorted(affected_documents)
            else:
                # Single-byte phrases have no positive stream-saving upper
                # bound, but retain exact behavior when pruning is disabled.
                for doc_index, sequence in enumerate(sequences):
                    for span in sequence:
                        consume_work()
                        if phrase in span:
                            affected_documents.add(doc_index)
                            break
                candidate_document_indices = range(len(sequences))
            by_doc = _candidate_occurrences(
                candidate, sequences, consume_work,
                document_indices=candidate_document_indices,
            )
            if stats is not None:
                stats["candidate_occurrence_documents_scanned"] += len(candidate_document_indices)
            nonoverlap = 0
            for positions in by_doc.values():
                last_end = -1
                for start in positions:
                    if start >= last_end:
                        nonoverlap += 1
                        last_end = start + len(candidate)
            if not nonoverlap:
                continue
            scored_candidate_phrases.add(phrase)
            if stats is not None:
                stats["exact_candidate_evaluations"] += 1
                stats["candidate_document_boundary_scans"] += len(affected_documents)
                stats["candidate_document_bytes_searched"] += sum(
                    len(document_bytes[index]) for index in affected_documents
                )
                stats["max_affected_documents_per_candidate"] = max(
                    stats["max_affected_documents_per_candidate"],
                    len(affected_documents),
                )
            candidate_document_stream_bytes = {
                index: _serialized_document_stream_size_with_candidate_boundaries(
                    current_document_stream_bytes[index],
                    document_bytes[index],
                    current_document_boundaries[index],
                    current_tokenizer,
                    phrase,
                    consume_work=consume_work,
                    scan_stats=stats,
                    occurrence_starts=(
                        document_token_byte_offsets[index][position]
                        for position in by_doc[index]
                    ),
                )
                for index in sorted(affected_documents)
            }
            stream_delta = sum(
                candidate_document_stream_bytes[index] - current_document_stream_bytes[index]
                for index in sorted(affected_documents)
            )
            candidate_cost = current_cost + stream_delta + metadata_delta
            net_gain = current_cost - candidate_cost
            if net_gain > 0:
                rank = (-net_gain, phrase)
                if best is None or rank < best[0]:
                    best = (
                        rank, phrase, candidate_cost, candidate_metadata_size,
                        candidate_document_stream_bytes,
                    )
                    best_gain = net_gain
        if best is None:
            break
        (
            _, phrase, current_cost, current_metadata_size,
            selected_document_stream_bytes,
        ) = best
        current_tokenizer = type(current_tokenizer)(
            (*current_tokenizer.phrases, phrase),
            parent_fingerprint=result_parent_fingerprint,
            lineage_fingerprints=result_lineage_fingerprints,
        )
        candidate_base_metadata_size = current_metadata_size
        for index, stream_size in selected_document_stream_bytes.items():
            current_document_stream_bytes[index] = stream_size
        selected.append(phrase)
        selected_set.add(phrase)

        # Re-tokenize every document where the new byte phrase can match.
        # This also captures occurrences inside longer lexical spans, which
        # cannot be represented by KMP positions over the old span sequence.
        for doc_index in sorted(selected_document_stream_bytes):
            consume_work(max(1, len(document_bytes[doc_index])))
            sequences[doc_index] = list(
                _tokenizer_mining_sequence(documents_text[doc_index], current_tokenizer)
            )
            current_document_boundaries[doc_index] = _token_stream_boundary_index(
                document_bytes[doc_index], current_tokenizer, consume_work=consume_work
            )
            if stats is not None:
                stats["selected_document_retokenizations"] += 1
                stats["selected_document_bytes_retokenized"] += len(document_bytes[doc_index])
    return tuple(selected)

class BoundaryAwarePhraseTokenizer:
    """Immutable phrase dictionary with longest-match encoding and byte fallback."""

    PAD, BOS, EOS, UNK = 0, 1, 2, 3
    BASE_VOCAB_SIZE = 260
    tokenizer_id = "adgi-boundary-aware-phrase-lexicon-v1"
    schema_version = 1
    segmentation_policy = "unicode-category-han-codepoint-v1"
    __slots__ = ("_phrases", "_parent_fingerprint", "_lineage_fingerprints", "_trie")

    def __init__(
        self,
        phrases: Sequence[bytes] = (),
        *,
        parent_fingerprint: str | None = None,
        lineage_fingerprints: Sequence[str] = (),
    ):
        lineage = tuple(lineage_fingerprints)
        if parent_fingerprint is not None and (not isinstance(parent_fingerprint, str) or not parent_fingerprint):
            raise ValueError("parent_fingerprint must be a non-empty string")
        if any(not isinstance(item, str) or len(item) != 64 for item in lineage):
            raise ValueError("lineage_fingerprints must contain SHA-256 fingerprints")
        if len(set(lineage)) != len(lineage):
            raise ValueError("lineage_fingerprints cannot contain duplicates")
        if lineage and parent_fingerprint != lineage[-1]:
            raise ValueError("parent_fingerprint must match the final lineage fingerprint")
        normalized = []
        seen = set()
        for phrase in phrases:
            if not isinstance(phrase, bytes) or not phrase:
                raise ValueError("phrase entries must be non-empty bytes")
            phrase.decode("utf-8", errors="strict")
            if phrase in seen:
                raise ValueError("phrase entries cannot contain duplicates")
            seen.add(phrase)
            normalized.append(phrase)
        self._phrases = tuple(normalized)
        self._parent_fingerprint = parent_fingerprint
        self._lineage_fingerprints = lineage
        trie: dict = {}
        for index, phrase in enumerate(self._phrases):
            node = trie
            for byte in phrase:
                node = node.setdefault(byte, {})
            node[None] = self.BASE_VOCAB_SIZE + index
        self._trie = trie

    @property
    def phrases(self) -> tuple[bytes, ...]:
        return self._phrases

    @property
    def vocab_size(self) -> int:
        return self.BASE_VOCAB_SIZE + len(self._phrases)

    @property
    def parent_fingerprint(self) -> str | None:
        return self._parent_fingerprint

    @property
    def lineage_fingerprints(self) -> tuple[str, ...]:
        return self._lineage_fingerprints

    @property
    def fingerprint(self) -> str:
        payload = {
            "tokenizer": self.tokenizer_id,
            "schema_version": self.schema_version,
            "segmentation_policy": self.segmentation_policy,
            "vocab_size": self.vocab_size,
            "phrases_hex": [phrase.hex() for phrase in self.phrases],
            "parent_fingerprint": self.parent_fingerprint,
            "lineage_fingerprints": list(self.lineage_fingerprints),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        *,
        max_mining_work: int = 250_000,
        max_new_tokens: int | None = None,
        max_phrase_units: int | None = None,
    ) -> "BoundaryAwarePhraseTokenizer":
        if isinstance(texts, (str, bytes, bytearray)):
            raise TypeError("training corpus must be an iterable of text documents")
        documents = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("training corpus must contain strings")
            if text:
                documents.append(text)
        if not documents:
            raise ValueError("training corpus must contain non-empty text")
        max_mining_work = _integer(max_mining_work, "max_mining_work")
        if max_mining_work < 1:
            raise ValueError("max_mining_work must be positive")
        if max_new_tokens is not None:
            max_new_tokens = _integer(max_new_tokens, "max_new_tokens")
            if max_new_tokens < 0:
                raise ValueError("max_new_tokens cannot be negative")
        if max_phrase_units is not None:
            max_phrase_units = _integer(max_phrase_units, "max_phrase_units")
            if max_phrase_units < 1:
                raise ValueError("max_phrase_units must be positive")
        phrases = _mine_phrases(
            documents, max_mining_work=max_mining_work,
            max_new_tokens=max_new_tokens, max_phrase_units=max_phrase_units
        )
        return cls(phrases)

    def extend(
        self,
        texts: Iterable[str],
        *,
        max_mining_work: int = 250_000,
        max_new_tokens: int | None = None,
        max_phrase_units: int | None = None,
    ) -> "BoundaryAwarePhraseTokenizer":
        if isinstance(texts, (str, bytes, bytearray)):
            raise TypeError("extension corpus must be an iterable of text documents")
        documents = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("extension corpus must contain strings")
            if text:
                documents.append(text)
        if max_new_tokens is not None:
            max_new_tokens = _integer(max_new_tokens, "max_new_tokens")
            if max_new_tokens < 0:
                raise ValueError("max_new_tokens cannot be negative")
        if max_phrase_units is not None:
            max_phrase_units = _integer(max_phrase_units, "max_phrase_units")
            if max_phrase_units < 1:
                raise ValueError("max_phrase_units must be positive")
        max_mining_work = _integer(max_mining_work, "max_mining_work")
        if max_mining_work < 1:
            raise ValueError("max_mining_work must be positive")
        if not documents or max_new_tokens == 0:
            return self
        additions = _mine_phrases(
            documents,
            max_mining_work=max_mining_work,
            max_new_tokens=max_new_tokens,
            max_phrase_units=max_phrase_units,
            parent_tokenizer=self,
        )
        existing = set(self.phrases)
        additions = tuple(item for item in additions if item not in existing)
        if not additions:
            return self
        return type(self)(
            (*self.phrases, *additions),
            parent_fingerprint=self.fingerprint,
            lineage_fingerprints=(*self.lineage_fingerprints, self.fingerprint),
        )

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        if not isinstance(add_bos, bool) or not isinstance(add_eos, bool):
            raise TypeError("add_bos and add_eos must be bool")
        data = text.encode("utf-8")
        tokens: list[int] = []
        index = 0
        while index < len(data):
            node = self._trie
            cursor = index
            best_id = None
            best_end = index
            while cursor < len(data) and data[cursor] in node:
                node = node[data[cursor]]
                cursor += 1
                token_id = node.get(None)
                if token_id is not None:
                    best_id, best_end = token_id, cursor
            if best_id is not None:
                tokens.append(best_id)
                index = best_end
            else:
                tokens.append(data[index] + 4)
                index += 1
        if add_bos:
            tokens.insert(0, self.BOS)
        if add_eos:
            tokens.append(self.EOS)
        return tokens

    def decode(self, ids: Iterable[int], *, errors: str = "replace") -> str:
        if errors not in ("strict", "replace", "ignore"):
            raise ValueError("errors must be 'strict', 'replace', or 'ignore'")
        data = bytearray()
        for token in ids:
            token_id = _integer(token, "token ID")
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError("token ID is outside this tokenizer vocabulary")
            if 4 <= token_id < self.BASE_VOCAB_SIZE:
                data.append(token_id - 4)
            elif token_id >= self.BASE_VOCAB_SIZE:
                data.extend(self.phrases[token_id - self.BASE_VOCAB_SIZE])
        return data.decode("utf-8", errors=errors)

    def to_metadata(self) -> dict:
        return {
            "tokenizer": self.tokenizer_id,
            "schema_version": self.schema_version,
            "segmentation_policy": self.segmentation_policy,
            "vocab_size": self.vocab_size,
            "phrases_hex": [phrase.hex() for phrase in self.phrases],
            "parent_fingerprint": self.parent_fingerprint,
            "lineage_fingerprints": list(self.lineage_fingerprints),
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_metadata(cls, metadata: Mapping) -> "BoundaryAwarePhraseTokenizer":
        if not isinstance(metadata, Mapping) or metadata.get("tokenizer") != cls.tokenizer_id:
            raise ValueError("unsupported phrase tokenizer metadata")
        if metadata.get("schema_version") != cls.schema_version:
            raise ValueError("unsupported phrase tokenizer schema version")
        if metadata.get("segmentation_policy") != cls.segmentation_policy:
            raise ValueError("unsupported phrase tokenizer segmentation policy")
        phrases_hex = metadata.get("phrases_hex")
        if not isinstance(phrases_hex, list) or any(not isinstance(item, str) for item in phrases_hex):
            raise ValueError("phrase metadata must contain a list of hex strings")
        tokenizer = cls(
            [bytes.fromhex(item) for item in phrases_hex],
            parent_fingerprint=metadata.get("parent_fingerprint"),
            lineage_fingerprints=metadata.get("lineage_fingerprints", ()),
        )
        if _integer(metadata.get("vocab_size"), "metadata vocab_size") != tokenizer.vocab_size:
            raise ValueError("phrase metadata vocabulary size does not match entries")
        if metadata.get("fingerprint") != tokenizer.fingerprint:
            raise ValueError("phrase metadata fingerprint does not match contents")
        return tokenizer
