import unittest
import random

from adgi.open_growth_tokenizer import (
    BoundaryAwarePhraseTokenizer,
    _suffix_automaton_candidates,
    _fixed_width_token_id_stream_size,
    _canonical_tokenizer_metadata_size,
    _serialized_corpus_cost,
    _serialized_document_stream_size,
    _serialized_document_stream_size_with_candidate_phrase,
    _serialized_document_stream_size_with_candidate_boundaries,
    _token_stream_boundary_index,
    _metadata_size_after_appending_phrase,
    _token_count_with_tokenizer_bytes,
    _candidate_gain_upper_bound,
    _mine_phrases,
    _tokenizer_mining_sequence,
    _lexical_spans,
)


class BoundaryAwarePhraseTokenizerTests(unittest.TestCase):
    def test_fixed_width_token_id_stream_uses_eight_bytes_per_id(self):
        self.assertEqual(_fixed_width_token_id_stream_size([0, 127, 128, 16383, 16384]), 40)
        self.assertEqual(_fixed_width_token_id_stream_size([]), 0)
        with self.assertRaises(ValueError):
            _fixed_width_token_id_stream_size([1 << 64])
        with self.assertRaises(ValueError):
            _fixed_width_token_id_stream_size([-1])

    def test_serialized_cost_uses_exact_unicode_stream_and_metadata_bytes(self):
        import json

        corpus = ["员工当前部门", "员工当前部门🙂"]
        tokenizer = BoundaryAwarePhraseTokenizer([ "员工当前部门".encode("utf-8") ])
        expected_stream = sum(
            _fixed_width_token_id_stream_size(tokenizer.encode(text, add_bos=False))
            for text in corpus
        )
        expected_metadata = len(
            json.dumps(tokenizer.to_metadata(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        )
        actual = _serialized_corpus_cost(corpus, tokenizer, consume_work=lambda amount=1: None)
        self.assertEqual(actual, expected_stream + expected_metadata)
        self.assertEqual(_canonical_tokenizer_metadata_size(tokenizer), expected_metadata)

    def test_candidate_phrase_stream_simulation_matches_real_longest_match_without_mutation(self):
        current = BoundaryAwarePhraseTokenizer([b"abcdef", b"ab"])
        phrase = b"abc"
        candidate = BoundaryAwarePhraseTokenizer([b"abcdef", b"ab", phrase])
        documents = ["abc abcdef xabc", "abcc abc", "xabcdefabc"]
        original_encodings = [
            current.encode(document, add_bos=False, add_eos=False)
            for document in documents
        ]
        for document in documents:
            simulated = _serialized_document_stream_size_with_candidate_phrase(
                document,
                current,
                phrase,
                consume_work=lambda amount=1: None,
            )
            actual = _serialized_document_stream_size(
                document,
                candidate,
                consume_work=lambda amount=1: None,
            )
            self.assertEqual(simulated, actual)
        self.assertEqual(
            original_encodings,
            [current.encode(document, add_bos=False, add_eos=False) for document in documents],
        )

    def test_candidate_token_count_fast_path_matches_encode(self):
        tokenizer = BoundaryAwarePhraseTokenizer(
            [b"abcdef", b"ab", "中文".encode("utf-8"), "🙂".encode("utf-8")]
        )
        for text in ("abc abcdef xabc", "中文文本🙂", "abcc abc", ""):
            data = text.encode("utf-8")
            self.assertEqual(
                _token_count_with_tokenizer_bytes(data, tokenizer),
                len(tokenizer.encode(text, add_bos=False, add_eos=False)),
            )

    def test_incremental_metadata_size_matches_canonical_child_snapshots(self):
        base = BoundaryAwarePhraseTokenizer()
        base_size = _canonical_tokenizer_metadata_size(base)
        for phrase in (b"abc", "中文短语".encode("utf-8"), b"a" * 100):
            predicted = _metadata_size_after_appending_phrase(base, phrase, base_size)
            actual = _canonical_tokenizer_metadata_size(
                BoundaryAwarePhraseTokenizer([phrase])
            )
            self.assertEqual(predicted, actual)

        parent = BoundaryAwarePhraseTokenizer([b"existing"])
        child_base = BoundaryAwarePhraseTokenizer(
            parent.phrases,
            parent_fingerprint=parent.fingerprint,
            lineage_fingerprints=(parent.fingerprint,),
        )
        child_base_size = _canonical_tokenizer_metadata_size(child_base)
        phrase = b"new-entry"
        predicted = _metadata_size_after_appending_phrase(
            child_base, phrase, child_base_size
        )
        actual = _canonical_tokenizer_metadata_size(
            BoundaryAwarePhraseTokenizer(
                (*parent.phrases, phrase),
                parent_fingerprint=parent.fingerprint,
                lineage_fingerprints=(parent.fingerprint,),
            )
        )
        self.assertEqual(predicted, actual)

        many_phrases = tuple(f"entry{index:04d}".encode() for index in range(739))
        boundary_base = BoundaryAwarePhraseTokenizer(many_phrases)
        self.assertEqual(boundary_base.vocab_size, 999)
        boundary_size = _canonical_tokenizer_metadata_size(boundary_base)
        boundary_phrase = b"vocab-boundary"
        predicted = _metadata_size_after_appending_phrase(
            boundary_base, boundary_phrase, boundary_size
        )
        actual = _canonical_tokenizer_metadata_size(
            BoundaryAwarePhraseTokenizer((*many_phrases, boundary_phrase))
        )
        self.assertEqual(predicted, actual)

    def test_candidate_pruning_uses_optimistic_savings_bound(self):
        current = BoundaryAwarePhraseTokenizer()
        candidate = BoundaryAwarePhraseTokenizer([b"ab"])
        work = [0]
        documents = [b"ab ab ab", "ab🙂ab".encode("utf-8")]
        metadata_delta = _canonical_tokenizer_metadata_size(candidate) - _canonical_tokenizer_metadata_size(current)
        upper_gain = _candidate_gain_upper_bound(
            b"ab",
            documents,
            current,
            metadata_delta,
            consume_work=lambda amount=1: work.__setitem__(0, work[0] + amount),
        )
        # The byte-length bound is deliberately optimistic; this candidate
        # cannot be safely pruned by its metadata delta.
        self.assertGreater(upper_gain, 0)
        self.assertGreater(work[0], 0)

    def test_candidate_pruning_rejects_expensive_extension_of_existing_phrase(self):
        long_phrase = b"a" * 1000
        current = BoundaryAwarePhraseTokenizer([long_phrase])
        candidate = BoundaryAwarePhraseTokenizer([long_phrase, long_phrase + b"!"])
        documents = [long_phrase + b"! " + long_phrase + b"!"]
        metadata_delta = _canonical_tokenizer_metadata_size(candidate) - _canonical_tokenizer_metadata_size(current)
        upper_gain = _candidate_gain_upper_bound(
            long_phrase + b"!",
            documents,
            current,
            metadata_delta,
            consume_work=lambda amount=1: None,
        )
        self.assertLess(upper_gain, 0)

    def test_pruning_counts_candidate_matches_inside_longer_lexical_spans(self):
        prefix = b"a" * 999
        phrase = prefix + b"a"
        current = BoundaryAwarePhraseTokenizer([prefix])
        proposed = BoundaryAwarePhraseTokenizer([prefix, phrase])
        documents = [phrase, phrase] + [phrase + b"z"] * 1000
        texts = [document.decode("utf-8") for document in documents]
        current_cost = _serialized_corpus_cost(
            texts, current, consume_work=lambda amount=1: None
        )
        proposed_cost = _serialized_corpus_cost(
            texts, proposed, consume_work=lambda amount=1: None
        )
        self.assertLess(proposed_cost, current_cost)
        # Only two occurrences are standalone lexical spans, but the encoder
        # also matches the phrase prefix inside 1,000 longer word spans.
        metadata_delta = _canonical_tokenizer_metadata_size(proposed) - _canonical_tokenizer_metadata_size(current)
        upper_gain = _candidate_gain_upper_bound(
            phrase,
            documents,
            current,
            metadata_delta,
            consume_work=lambda amount=1: None,
        )
        self.assertGreater(upper_gain, 0)

    def test_exact_marginal_cost_rejects_long_existing_phrase_extension(self):
        import json

        long_phrase = b"a" * 1000
        extension = long_phrase + b"!"
        corpus = [long_phrase.decode("utf-8") + "! " + long_phrase.decode("utf-8") + "!"]
        current = BoundaryAwarePhraseTokenizer([long_phrase])
        proposed = BoundaryAwarePhraseTokenizer([long_phrase, extension])

        # The old byte-length heuristic treats the 1001-byte candidate as
        # strongly beneficial, but the current tokenizer already emits the
        # 1000-byte prefix as one ID. The new phrase saves only one ID per
        # occurrence while adding a 2002-character hex dictionary entry.
        old_heuristic_gain = 2 * (len(extension) - 1) - (len(extension) + 8)
        self.assertGreater(old_heuristic_gain, 0)

        current_cost = _serialized_corpus_cost(
            corpus, current, consume_work=lambda amount=1: None
        )
        proposed_cost = _serialized_corpus_cost(
            corpus, proposed, consume_work=lambda amount=1: None
        )
        self.assertGreater(proposed_cost, current_cost)
        self.assertEqual(
            current.decode(current.encode(corpus[0], add_bos=False)),
            corpus[0],
        )
        self.assertEqual(
            proposed.decode(proposed.encode(corpus[0], add_bos=False)),
            corpus[0],
        )

    def test_document_stream_size_fast_path_matches_checked_id_serialization(self):
        from adgi.open_growth_tokenizer import _serialized_document_stream_size

        tokenizer = BoundaryAwarePhraseTokenizer([b"hello world", "员工".encode("utf-8")])
        for document in ("hello world🙂", "员工 hello", "unknown bytes"):
            token_ids = tokenizer.encode(document, add_bos=False, add_eos=False)
            expected = _fixed_width_token_id_stream_size(token_ids)
            actual = _serialized_document_stream_size(
                document, tokenizer, consume_work=lambda amount=1: None
            )
            self.assertEqual(actual, expected)

    def test_metadata_json_uses_canonical_compact_utf8_serialization(self):
        import json

        tokenizer = BoundaryAwarePhraseTokenizer(["员工🙂".encode("utf-8")])
        expected = json.dumps(
            tokenizer.to_metadata(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        self.assertEqual(_canonical_tokenizer_metadata_size(tokenizer), len(expected))
        # Phrase payloads are represented as hex, so current metadata fields
        # are ASCII-only; ensure_ascii=False remains explicit and deterministic.
        escaped = json.dumps(
            tokenizer.to_metadata(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        self.assertEqual(expected, escaped)

    def test_safe_candidate_pruning_matches_unpruned_greedy_oracle(self):
        corpora = [
            ["alpha beta alpha beta", "alpha beta gamma", "gamma alpha beta"] * 2,
            ["重复短语，重复短语。", "重复短语，其他内容。"] * 3,
            ["one two three one two three", "one two four one two four"] * 2,
            ["abc! abc! abc?", "abc! abc! xyz"] * 2,
            ["cat cat", "catapult catapult"] * 2,
        ]
        for corpus in corpora:
            pruned = _mine_phrases(
                corpus,
                max_mining_work=5_000_000,
                max_new_tokens=4,
                enable_pruning=True,
            )
            exhaustive = _mine_phrases(
                corpus,
                max_mining_work=5_000_000,
                max_new_tokens=4,
                enable_pruning=False,
            )
            self.assertEqual(pruned, exhaustive)

    def test_selected_phrase_retokenizes_embedded_longer_word_documents(self):
        corpus = (
            ["abcx abcx"] * 2
            + [f"abcx unique{index:03d}" for index in range(100)]
            + [f"abcxunique{index:03d}" for index in range(100)]
        )
        stats = {}
        phrases = _mine_phrases(
            corpus,
            max_mining_work=5_000_000,
            max_new_tokens=1,
            stats=stats,
        )
        self.assertIn(b"abcx", phrases)
        tokenizer = BoundaryAwarePhraseTokenizer(phrases)
        self.assertEqual(
            _tokenizer_mining_sequence("abcxunique000", tokenizer),
            (b"abcx", b"unique000"),
        )
        self.assertEqual(stats["selected_document_retokenizations"], len(corpus))
        self.assertGreater(stats["selected_document_bytes_retokenized"], 0)

    def test_local_boundary_scoring_matches_full_greedy_reencoding(self):
        tokenizer = BoundaryAwarePhraseTokenizer([
            b"abcdef", b"xy", "模型".encode("utf-8"), b"hello world",
        ])
        documents = [
            "abcdefabcdef",
            "abcdeZabcdef",
            "xyxyzxy",
            "模型根据模型",
            "hello world! hello world",
            "prefix-suffix-prefix",
        ]
        candidates = [
            b"abcdefg", b"abc", b"abcdeZ", b"xyz", "模型根".encode("utf-8"),
            b"hello", b"hello world!", b"prefix-suffix",
        ]
        for document in documents:
            data = document.encode("utf-8")
            boundaries = _token_stream_boundary_index(
                data, tokenizer, consume_work=lambda _: None
            )
            baseline = _serialized_document_stream_size(
                document, tokenizer, consume_work=lambda _: None
            )
            for phrase in candidates:
                optimized = _serialized_document_stream_size_with_candidate_boundaries(
                    baseline, data, boundaries, tokenizer, phrase,
                    consume_work=lambda _: None,
                )
                exact = _serialized_document_stream_size_with_candidate_phrase(
                    document, tokenizer, phrase, consume_work=lambda _: None
                )
                self.assertEqual(
                    optimized, exact,
                    msg=f"document={document!r}, phrase={phrase!r}",
                )

    def test_local_boundary_scoring_matches_full_reencoding_randomized(self):
        rng = random.Random(20261231)
        phrase_pool = ["ab", "abc", "bc", "你", "你好", "a b", "好a"]
        alphabet = ["a", "b", "c", "你", "好", " "]
        for case in range(120):
            selected = rng.sample(phrase_pool, k=rng.randrange(0, 5))
            tokenizer = BoundaryAwarePhraseTokenizer(
                [phrase.encode("utf-8") for phrase in selected]
            )
            document = "".join(
                rng.choice(alphabet) for _ in range(rng.randrange(1, 36))
            )
            phrase = "".join(
                rng.choice(alphabet) for _ in range(rng.randrange(1, 7))
            ).encode("utf-8")
            data = document.encode("utf-8")
            boundaries = _token_stream_boundary_index(
                data, tokenizer, consume_work=lambda _: None
            )
            baseline = _serialized_document_stream_size(
                document, tokenizer, consume_work=lambda _: None
            )
            optimized = _serialized_document_stream_size_with_candidate_boundaries(
                baseline, data, boundaries, tokenizer, phrase,
                consume_work=lambda _: None,
            )
            exact = _serialized_document_stream_size_with_candidate_phrase(
                document, tokenizer, phrase, consume_work=lambda _: None
            )
            self.assertEqual(
                optimized, exact,
                msg=f"case={case}, document={document!r}, phrase={phrase!r}",
            )

    def test_candidate_scoring_work_stats_are_deterministic(self):
        corpus = ["alpha beta gamma alpha beta gamma"] * 4
        first_stats = {}
        second_stats = {}
        first = _mine_phrases(
            corpus,
            max_mining_work=5_000_000,
            max_new_tokens=3,
            stats=first_stats,
        )
        second = _mine_phrases(
            reversed(corpus),
            max_mining_work=5_000_000,
            max_new_tokens=3,
            stats=second_stats,
        )
        self.assertEqual(first, second)
        self.assertEqual(first_stats, second_stats)
        self.assertGreater(first_stats["candidate_descriptors"], 0)
        self.assertGreater(first_stats["exact_candidate_evaluations"], 0)
        self.assertGreaterEqual(
            first_stats["candidate_descriptors"],
            first_stats["branch_bound_pruned_candidates"],
        )
        self.assertGreaterEqual(
            first_stats["candidate_document_reencodes"],
            first_stats["exact_candidate_evaluations"],
        )

    def test_incremental_scoring_reencodes_only_documents_with_candidate_bytes(self):
        documents = ["rare shared rare shared"] * 2 + [
            f"unique{index} other{index} third{index} fourth{index}"
            for index in range(38)
        ]
        stats = {}
        phrases = _mine_phrases(
            documents,
            max_mining_work=5_000_000,
            max_new_tokens=1,
            stats=stats,
        )
        self.assertTrue(phrases)
        self.assertGreater(stats["exact_candidate_evaluations"], 0)
        self.assertGreater(stats["branch_bound_pruned_candidates"], 0)
        self.assertEqual(stats["max_affected_documents_per_candidate"], 2)
        self.assertLess(stats["candidate_document_reencodes"], stats["exact_candidate_evaluations"] * len(documents))

    def test_incremental_scoring_finds_substring_inside_existing_phrase_id(self):
        existing = b"a" * 200
        repeated = "a" * 100
        documents = [(repeated + " ") * 20, existing.decode("utf-8")]
        parent = BoundaryAwarePhraseTokenizer([existing])
        stats = {}
        phrases = _mine_phrases(
            documents,
            max_mining_work=5_000_000,
            max_new_tokens=1,
            parent_tokenizer=parent,
            stats=stats,
        )
        self.assertTrue(phrases)
        self.assertIn(b"a" * 100 + b" ", phrases)
        # The shorter 100-byte substring also occurs inside an atomic existing
        # phrase ID in the second document, but exact re-encoding shows that
        # it cannot improve that document. The winning candidate includes the
        # trailing space and is profitable only on the first document.
        self.assertEqual(stats["max_affected_documents_per_candidate"], 2)

    def test_greedy_selection_matches_bruteforce_suffix_oracle(self):
        from adgi.open_growth_tokenizer import _candidate_occurrences, _lexical_spans

        prefix = "a" * 1000
        suffix = "b" * 100
        corpus = [prefix] * 12 + [f"{prefix} {suffix}"] * 2

        def brute_force_greedy(max_new_tokens):
            sequences = sorted(
                (list(_lexical_spans(text)) for text in corpus if text),
                key=lambda item: tuple(item),
            )
            selected = []
            selected_set = set()
            current_tokenizer = BoundaryAwarePhraseTokenizer()
            current_cost = _serialized_corpus_cost(
                corpus, current_tokenizer, consume_work=lambda amount=1: None
            )

            while len(selected) < max_new_tokens:
                best = None
                seen_phrases = set()
                for sequence in sequences:
                    for left in range(len(sequence)):
                        for right in range(left + 1, len(sequence) + 1):
                            candidate = tuple(sequence[left:right])
                            phrase = b"".join(candidate)
                            if phrase in selected_set or phrase in seen_phrases:
                                continue
                            seen_phrases.add(phrase)
                            occurrences = _candidate_occurrences(
                                candidate, sequences, lambda amount=1: None
                            )
                            accepted = {}
                            occurrence_count = 0
                            for doc_index, positions in occurrences.items():
                                last_end = -1
                                starts = []
                                for start in positions:
                                    if start >= last_end:
                                        starts.append(start)
                                        last_end = start + len(candidate)
                                if starts:
                                    accepted[doc_index] = starts
                                    occurrence_count += len(starts)
                            if occurrence_count < 2:
                                continue

                            proposed = BoundaryAwarePhraseTokenizer((*selected, phrase))
                            proposed_cost = _serialized_corpus_cost(
                                corpus, proposed, consume_work=lambda amount=1: None
                            )
                            if proposed_cost < current_cost:
                                rank = (proposed_cost - current_cost, phrase)
                                if best is None or rank < best[0]:
                                    best = (
                                        rank, phrase, candidate, accepted,
                                        proposed_cost, proposed,
                                    )
                if best is None:
                    break

                _, phrase, candidate, accepted, current_cost, current_tokenizer = best
                selected.append(phrase)
                selected_set.add(phrase)
                updated = []
                for doc_index, sequence in enumerate(sequences):
                    starts = set(accepted.get(doc_index, ()))
                    merged = []
                    index = 0
                    while index < len(sequence):
                        if index in starts:
                            merged.append(phrase)
                            index += len(candidate)
                        else:
                            merged.append(sequence[index])
                            index += 1
                    updated.append(merged)
                sequences = updated
            return tuple(selected)

        expected = brute_force_greedy(max_new_tokens=3)
        actual = _mine_phrases(
            corpus,
            max_mining_work=5_000_000,
            max_new_tokens=3,
            enable_pruning=False,
        )
        self.assertEqual(actual, expected)
        self.assertIn(prefix.encode("utf-8"), actual)
        self.assertIn((" " + suffix).encode("utf-8"), actual)
        self.assertNotIn((prefix + " " + suffix).encode("utf-8"), actual)

import unittest
import random

from adgi.open_growth_tokenizer import (
    BoundaryAwarePhraseTokenizer,
    _suffix_automaton_candidates,
    _fixed_width_token_id_stream_size,
    _canonical_tokenizer_metadata_size,
    _serialized_corpus_cost,
    _serialized_document_stream_size,
    _serialized_document_stream_size_with_candidate_phrase,
    _serialized_document_stream_size_with_candidate_boundaries,
    _token_stream_boundary_index,
    _metadata_size_after_appending_phrase,
    _token_count_with_tokenizer_bytes,
    _candidate_gain_upper_bound,
    _mine_phrases,
    _tokenizer_mining_sequence,
    _lexical_spans,
)


class BoundaryAwarePhraseTokenizerTests(unittest.TestCase):
    def test_fixed_width_token_id_stream_uses_eight_bytes_per_id(self):
        self.assertEqual(_fixed_width_token_id_stream_size([0, 127, 128, 16383, 16384]), 40)
        self.assertEqual(_fixed_width_token_id_stream_size([]), 0)
        with self.assertRaises(ValueError):
            _fixed_width_token_id_stream_size([1 << 64])
        with self.assertRaises(ValueError):
            _fixed_width_token_id_stream_size([-1])

    def test_serialized_cost_uses_exact_unicode_stream_and_metadata_bytes(self):
        import json

        corpus = ["员工当前部门", "员工当前部门🙂"]
        tokenizer = BoundaryAwarePhraseTokenizer([ "员工当前部门".encode("utf-8") ])
        expected_stream = sum(
            _fixed_width_token_id_stream_size(tokenizer.encode(text, add_bos=False))
            for text in corpus
        )
        expected_metadata = len(
            json.dumps(tokenizer.to_metadata(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        )
        actual = _serialized_corpus_cost(corpus, tokenizer, consume_work=lambda amount=1: None)
        self.assertEqual(actual, expected_stream + expected_metadata)
        self.assertEqual(_canonical_tokenizer_metadata_size(tokenizer), expected_metadata)

    def test_candidate_phrase_stream_simulation_matches_real_longest_match_without_mutation(self):
        current = BoundaryAwarePhraseTokenizer([b"abcdef", b"ab"])
        phrase = b"abc"
        candidate = BoundaryAwarePhraseTokenizer([b"abcdef", b"ab", phrase])
        documents = ["abc abcdef xabc", "abcc abc", "xabcdefabc"]
        original_encodings = [
            current.encode(document, add_bos=False, add_eos=False)
            for document in documents
        ]
        for document in documents:
            simulated = _serialized_document_stream_size_with_candidate_phrase(
                document,
                current,
                phrase,
                consume_work=lambda amount=1: None,
            )
            actual = _serialized_document_stream_size(
                document,
                candidate,
                consume_work=lambda amount=1: None,
            )
            self.assertEqual(simulated, actual)
        self.assertEqual(
            original_encodings,
            [current.encode(document, add_bos=False, add_eos=False) for document in documents],
        )

    def test_candidate_token_count_fast_path_matches_encode(self):
        tokenizer = BoundaryAwarePhraseTokenizer(
            [b"abcdef", b"ab", "中文".encode("utf-8"), "🙂".encode("utf-8")]
        )
        for text in ("abc abcdef xabc", "中文文本🙂", "abcc abc", ""):
            data = text.encode("utf-8")
            self.assertEqual(
                _token_count_with_tokenizer_bytes(data, tokenizer),
                len(tokenizer.encode(text, add_bos=False, add_eos=False)),
            )

    def test_incremental_metadata_size_matches_canonical_child_snapshots(self):
        base = BoundaryAwarePhraseTokenizer()
        base_size = _canonical_tokenizer_metadata_size(base)
        for phrase in (b"abc", "中文短语".encode("utf-8"), b"a" * 100):
            predicted = _metadata_size_after_appending_phrase(base, phrase, base_size)
            actual = _canonical_tokenizer_metadata_size(
                BoundaryAwarePhraseTokenizer([phrase])
            )
            self.assertEqual(predicted, actual)

        parent = BoundaryAwarePhraseTokenizer([b"existing"])
        child_base = BoundaryAwarePhraseTokenizer(
            parent.phrases,
            parent_fingerprint=parent.fingerprint,
            lineage_fingerprints=(parent.fingerprint,),
        )
        child_base_size = _canonical_tokenizer_metadata_size(child_base)
        phrase = b"new-entry"
        predicted = _metadata_size_after_appending_phrase(
            child_base, phrase, child_base_size
        )
        actual = _canonical_tokenizer_metadata_size(
            BoundaryAwarePhraseTokenizer(
                (*parent.phrases, phrase),
                parent_fingerprint=parent.fingerprint,
                lineage_fingerprints=(parent.fingerprint,),
            )
        )
        self.assertEqual(predicted, actual)

        many_phrases = tuple(f"entry{index:04d}".encode() for index in range(739))
        boundary_base = BoundaryAwarePhraseTokenizer(many_phrases)
        self.assertEqual(boundary_base.vocab_size, 999)
        boundary_size = _canonical_tokenizer_metadata_size(boundary_base)
        boundary_phrase = b"vocab-boundary"
        predicted = _metadata_size_after_appending_phrase(
            boundary_base, boundary_phrase, boundary_size
        )
        actual = _canonical_tokenizer_metadata_size(
            BoundaryAwarePhraseTokenizer((*many_phrases, boundary_phrase))
        )
        self.assertEqual(predicted, actual)

    def test_candidate_pruning_uses_optimistic_savings_bound(self):
        current = BoundaryAwarePhraseTokenizer()
        candidate = BoundaryAwarePhraseTokenizer([b"ab"])
        work = [0]
        documents = [b"ab ab ab", "ab🙂ab".encode("utf-8")]
        metadata_delta = _canonical_tokenizer_metadata_size(candidate) - _canonical_tokenizer_metadata_size(current)
        upper_gain = _candidate_gain_upper_bound(
            b"ab",
            documents,
            current,
            metadata_delta,
            consume_work=lambda amount=1: work.__setitem__(0, work[0] + amount),
        )
        # The byte-length bound is deliberately optimistic; this candidate
        # cannot be safely pruned by its metadata delta.
        self.assertGreater(upper_gain, 0)
        self.assertGreater(work[0], 0)

    def test_candidate_pruning_rejects_expensive_extension_of_existing_phrase(self):
        long_phrase = b"a" * 1000
        current = BoundaryAwarePhraseTokenizer([long_phrase])
        candidate = BoundaryAwarePhraseTokenizer([long_phrase, long_phrase + b"!"])
        documents = [long_phrase + b"! " + long_phrase + b"!"]
        metadata_delta = _canonical_tokenizer_metadata_size(candidate) - _canonical_tokenizer_metadata_size(current)
        upper_gain = _candidate_gain_upper_bound(
            long_phrase + b"!",
            documents,
            current,
            metadata_delta,
            consume_work=lambda amount=1: None,
        )
        self.assertLess(upper_gain, 0)

    def test_pruning_counts_candidate_matches_inside_longer_lexical_spans(self):
        prefix = b"a" * 999
        phrase = prefix + b"a"
        current = BoundaryAwarePhraseTokenizer([prefix])
        proposed = BoundaryAwarePhraseTokenizer([prefix, phrase])
        documents = [phrase, phrase] + [phrase + b"z"] * 1000
        texts = [document.decode("utf-8") for document in documents]
        current_cost = _serialized_corpus_cost(
            texts, current, consume_work=lambda amount=1: None
        )
        proposed_cost = _serialized_corpus_cost(
            texts, proposed, consume_work=lambda amount=1: None
        )
        self.assertLess(proposed_cost, current_cost)
        # Only two occurrences are standalone lexical spans, but the encoder
        # also matches the phrase prefix inside 1,000 longer word spans.
        metadata_delta = _canonical_tokenizer_metadata_size(proposed) - _canonical_tokenizer_metadata_size(current)
        upper_gain = _candidate_gain_upper_bound(
            phrase,
            documents,
            current,
            metadata_delta,
            consume_work=lambda amount=1: None,
        )
        self.assertGreater(upper_gain, 0)

    def test_exact_marginal_cost_rejects_long_existing_phrase_extension(self):
        import json

        long_phrase = b"a" * 1000
        extension = long_phrase + b"!"
        corpus = [long_phrase.decode("utf-8") + "! " + long_phrase.decode("utf-8") + "!"]
        current = BoundaryAwarePhraseTokenizer([long_phrase])
        proposed = BoundaryAwarePhraseTokenizer([long_phrase, extension])

        # The old byte-length heuristic treats the 1001-byte candidate as
        # strongly beneficial, but the current tokenizer already emits the
        # 1000-byte prefix as one ID. The new phrase saves only one ID per
        # occurrence while adding a 2002-character hex dictionary entry.
        old_heuristic_gain = 2 * (len(extension) - 1) - (len(extension) + 8)
        self.assertGreater(old_heuristic_gain, 0)

        current_cost = _serialized_corpus_cost(
            corpus, current, consume_work=lambda amount=1: None
        )
        proposed_cost = _serialized_corpus_cost(
            corpus, proposed, consume_work=lambda amount=1: None
        )
        self.assertGreater(proposed_cost, current_cost)
        self.assertEqual(
            current.decode(current.encode(corpus[0], add_bos=False)),
            corpus[0],
        )
        self.assertEqual(
            proposed.decode(proposed.encode(corpus[0], add_bos=False)),
            corpus[0],
        )

    def test_document_stream_size_fast_path_matches_checked_id_serialization(self):
        from adgi.open_growth_tokenizer import _serialized_document_stream_size

        tokenizer = BoundaryAwarePhraseTokenizer([b"hello world", "员工".encode("utf-8")])
        for document in ("hello world🙂", "员工 hello", "unknown bytes"):
            token_ids = tokenizer.encode(document, add_bos=False, add_eos=False)
            expected = _fixed_width_token_id_stream_size(token_ids)
            actual = _serialized_document_stream_size(
                document, tokenizer, consume_work=lambda amount=1: None
            )
            self.assertEqual(actual, expected)

    def test_metadata_json_uses_canonical_compact_utf8_serialization(self):
        import json

        tokenizer = BoundaryAwarePhraseTokenizer(["员工🙂".encode("utf-8")])
        expected = json.dumps(
            tokenizer.to_metadata(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        self.assertEqual(_canonical_tokenizer_metadata_size(tokenizer), len(expected))
        # Phrase payloads are represented as hex, so current metadata fields
        # are ASCII-only; ensure_ascii=False remains explicit and deterministic.
        escaped = json.dumps(
            tokenizer.to_metadata(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        self.assertEqual(expected, escaped)

    def test_safe_candidate_pruning_matches_unpruned_greedy_oracle(self):
        corpora = [
            ["alpha beta alpha beta", "alpha beta gamma", "gamma alpha beta"] * 2,
            ["重复短语，重复短语。", "重复短语，其他内容。"] * 3,
            ["one two three one two three", "one two four one two four"] * 2,
            ["abc! abc! abc?", "abc! abc! xyz"] * 2,
            ["cat cat", "catapult catapult"] * 2,
        ]
        for corpus in corpora:
            pruned = _mine_phrases(
                corpus,
                max_mining_work=5_000_000,
                max_new_tokens=4,
                enable_pruning=True,
            )
            exhaustive = _mine_phrases(
                corpus,
                max_mining_work=5_000_000,
                max_new_tokens=4,
                enable_pruning=False,
            )
            self.assertEqual(pruned, exhaustive)

    def test_selected_phrase_retokenizes_embedded_longer_word_documents(self):
        corpus = (
            ["abcx abcx"] * 2
            + [f"abcx unique{index:03d}" for index in range(100)]
            + [f"abcxunique{index:03d}" for index in range(100)]
        )
        stats = {}
        phrases = _mine_phrases(
            corpus,
            max_mining_work=5_000_000,
            max_new_tokens=1,
            stats=stats,
        )
        self.assertIn(b"abcx", phrases)
        tokenizer = BoundaryAwarePhraseTokenizer(phrases)
        self.assertEqual(
            _tokenizer_mining_sequence("abcxunique000", tokenizer),
            (b"abcx", b"unique000"),
        )
        self.assertEqual(stats["selected_document_retokenizations"], len(corpus))
        self.assertGreater(stats["selected_document_bytes_retokenized"], 0)

    def test_local_boundary_scoring_matches_full_greedy_reencoding(self):
        tokenizer = BoundaryAwarePhraseTokenizer([
            b"abcdef", b"xy", "模型".encode("utf-8"), b"hello world",
        ])
        documents = [
            "abcdefabcdef",
            "abcdeZabcdef",
            "xyxyzxy",
            "模型根据模型",
            "hello world! hello world",
            "prefix-suffix-prefix",
        ]
        candidates = [
            b"abcdefg", b"abc", b"abcdeZ", b"xyz", "模型根".encode("utf-8"),
            b"hello", b"hello world!", b"prefix-suffix",
        ]
        for document in documents:
            data = document.encode("utf-8")
            boundaries = _token_stream_boundary_index(
                data, tokenizer, consume_work=lambda _: None
            )
            baseline = _serialized_document_stream_size(
                document, tokenizer, consume_work=lambda _: None
            )
            for phrase in candidates:
                optimized = _serialized_document_stream_size_with_candidate_boundaries(
                    baseline, data, boundaries, tokenizer, phrase,
                    consume_work=lambda _: None,
                )
                exact = _serialized_document_stream_size_with_candidate_phrase(
                    document, tokenizer, phrase, consume_work=lambda _: None
                )
                self.assertEqual(
                    optimized, exact,
                    msg=f"document={document!r}, phrase={phrase!r}",
                )

    def test_local_boundary_scoring_matches_full_reencoding_randomized(self):
        rng = random.Random(20261231)
        phrase_pool = ["ab", "abc", "bc", "你", "你好", "a b", "好a"]
        alphabet = ["a", "b", "c", "你", "好", " "]
        for case in range(120):
            selected = rng.sample(phrase_pool, k=rng.randrange(0, 5))
            tokenizer = BoundaryAwarePhraseTokenizer(
                [phrase.encode("utf-8") for phrase in selected]
            )
            document = "".join(
                rng.choice(alphabet) for _ in range(rng.randrange(1, 36))
            )
            phrase = "".join(
                rng.choice(alphabet) for _ in range(rng.randrange(1, 7))
            ).encode("utf-8")
            data = document.encode("utf-8")
            boundaries = _token_stream_boundary_index(
                data, tokenizer, consume_work=lambda _: None
            )
            baseline = _serialized_document_stream_size(
                document, tokenizer, consume_work=lambda _: None
            )
            optimized = _serialized_document_stream_size_with_candidate_boundaries(
                baseline, data, boundaries, tokenizer, phrase,
                consume_work=lambda _: None,
            )
            exact = _serialized_document_stream_size_with_candidate_phrase(
                document, tokenizer, phrase, consume_work=lambda _: None
            )
            self.assertEqual(
                optimized, exact,
                msg=f"case={case}, document={document!r}, phrase={phrase!r}",
            )

    def test_candidate_scoring_work_stats_are_deterministic(self):
        corpus = ["alpha beta gamma alpha beta gamma"] * 4
        first_stats = {}
        second_stats = {}
        first = _mine_phrases(
            corpus,
            max_mining_work=5_000_000,
            max_new_tokens=3,
            stats=first_stats,
        )
        second = _mine_phrases(
            reversed(corpus),
            max_mining_work=5_000_000,
            max_new_tokens=3,
            stats=second_stats,
        )
        self.assertEqual(first, second)
        self.assertEqual(first_stats, second_stats)
        self.assertGreater(first_stats["candidate_descriptors"], 0)
        self.assertGreater(first_stats["exact_candidate_evaluations"], 0)
        self.assertGreaterEqual(
            first_stats["candidate_descriptors"],
            first_stats["branch_bound_pruned_candidates"],
        )
        self.assertGreaterEqual(
            first_stats["candidate_document_reencodes"],
            first_stats["exact_candidate_evaluations"],
        )

    def test_incremental_scoring_reencodes_only_documents_with_candidate_bytes(self):
        documents = ["rare shared rare shared"] * 2 + [
            f"unique{index} other{index} third{index} fourth{index}"
            for index in range(38)
        ]
        stats = {}
        phrases = _mine_phrases(
            documents,
            max_mining_work=5_000_000,
            max_new_tokens=1,
            stats=stats,
        )
        self.assertTrue(phrases)
        self.assertGreater(stats["exact_candidate_evaluations"], 0)
        self.assertGreater(stats["branch_bound_pruned_candidates"], 0)
        self.assertEqual(stats["max_affected_documents_per_candidate"], 2)
        self.assertLess(stats["candidate_document_reencodes"], stats["exact_candidate_evaluations"] * len(documents))

    def test_incremental_scoring_finds_substring_inside_existing_phrase_id(self):
        existing = b"a" * 200
        repeated = "a" * 100
        documents = [(repeated + " ") * 20, existing.decode("utf-8")]
        parent = BoundaryAwarePhraseTokenizer([existing])
        stats = {}
        phrases = _mine_phrases(
            documents,
            max_mining_work=5_000_000,
            max_new_tokens=1,
            parent_tokenizer=parent,
            stats=stats,
        )
        self.assertTrue(phrases)
        self.assertIn(b"a" * 100 + b" ", phrases)
        # The shorter 100-byte substring also occurs inside an atomic existing
        # phrase ID in the second document, but exact re-encoding shows that
        # it cannot improve that document. The winning candidate includes the
        # trailing space and is profitable only on the first document.
        self.assertEqual(stats["max_affected_documents_per_candidate"], 2)

    def test_greedy_selection_matches_bruteforce_suffix_oracle(self):
        from adgi.open_growth_tokenizer import _candidate_occurrences, _lexical_spans

        prefix = "a" * 1000
        suffix = "b" * 100
        corpus = [prefix] * 12 + [f"{prefix} {suffix}"] * 2

        def brute_force_greedy(max_new_tokens):
            sequences = sorted(
                (list(_lexical_spans(text)) for text in corpus if text),
                key=lambda item: tuple(item),
            )
            selected = []
            selected_set = set()
            current_tokenizer = BoundaryAwarePhraseTokenizer()
            current_cost = _serialized_corpus_cost(
                corpus, current_tokenizer, consume_work=lambda amount=1: None
            )

            while len(selected) < max_new_tokens:
                best = None
                seen_phrases = set()
                for sequence in sequences:
                    for left in range(len(sequence)):
                        for right in range(left + 1, len(sequence) + 1):
                            candidate = tuple(sequence[left:right])
                            phrase = b"".join(candidate)
                            if phrase in selected_set or phrase in seen_phrases:
                                continue
                            seen_phrases.add(phrase)
                            occurrences = _candidate_occurrences(
                                candidate, sequences, lambda amount=1: None
                            )
                            accepted = {}
                            occurrence_count = 0
                            for doc_index, positions in occurrences.items():
                                last_end = -1
                                starts = []
                                for start in positions:
                                    if start >= last_end:
                                        starts.append(start)
                                        last_end = start + len(candidate)
                                if starts:
                                    accepted[doc_index] = starts
                                    occurrence_count += len(starts)
                            if occurrence_count < 2:
                                continue

                            proposed = BoundaryAwarePhraseTokenizer((*selected, phrase))
                            proposed_cost = _serialized_corpus_cost(
                                corpus, proposed, consume_work=lambda amount=1: None
                            )
                            if proposed_cost < current_cost:
                                rank = (proposed_cost - current_cost, phrase)
                                if best is None or rank < best[0]:
                                    best = (
                                        rank, phrase, candidate, accepted,
                                        proposed_cost, proposed,
                                    )
                if best is None:
                    break

                _, phrase, candidate, accepted, current_cost, current_tokenizer = best
                selected.append(phrase)
                selected_set.add(phrase)
                updated = []
                for doc_index, sequence in enumerate(sequences):
                    starts = set(accepted.get(doc_index, ()))
                    merged = []
                    index = 0
                    while index < len(sequence):
                        if index in starts:
                            merged.append(phrase)
                            index += len(candidate)
                        else:
                            merged.append(sequence[index])
                            index += 1
                    updated.append(merged)
                sequences = updated
            return tuple(selected)

        expected = brute_force_greedy(max_new_tokens=3)
        actual = _mine_phrases(
            corpus,
            max_mining_work=5_000_000,
            max_new_tokens=3,
            enable_pruning=False,
        )
        self.assertEqual(actual, expected)
        self.assertIn(prefix.encode("utf-8"), actual)
        self.assertIn((" " + suffix).encode("utf-8"), actual)
        self.assertNotIn((prefix + " " + suffix).encode("utf-8"), actual)


        corpus = [
            "模型 根据 上下文 预测 结果",
            "模型 根据 上下文 预测 结果",
            "模型 根据 上下文 判断 变化",
            "模型 根据 上下文 判断 变化",
        ]
        tokenizer = BoundaryAwarePhraseTokenizer.train(
            corpus, max_mining_work=500_000, max_new_tokens=12,
            max_phrase_units=2,
        )
        self.assertTrue(tokenizer.phrases)
        for phrase in tokenizer.phrases:
            text = phrase.decode("utf-8")
            self.assertLessEqual(len(_lexical_spans(text)), 2, msg=f"phrase={text!r} spans={_lexical_spans(text)!r}")
        with self.assertRaises(ValueError):
            BoundaryAwarePhraseTokenizer.train(corpus, max_phrase_units=0)
        with self.assertRaises(TypeError):
            BoundaryAwarePhraseTokenizer.train(corpus, max_phrase_units=True)

    def test_max_phrase_units_preserves_short_compositional_units(self):
        corpus = [
            "模型 根据 上下文 预测 结果",
            "模型 根据 上下文 预测 结果",
            "模型 根据 上下文 判断 变化",
            "模型 根据 上下文 判断 变化",
        ]
        tokenizer = BoundaryAwarePhraseTokenizer.train(
            corpus, max_mining_work=500_000, max_new_tokens=12,
            max_phrase_units=2,
        )
        self.assertTrue(tokenizer.phrases)
        for phrase in tokenizer.phrases:
            text = phrase.decode("utf-8")
            self.assertLessEqual(len(_lexical_spans(text)), 2, msg=f"phrase={text!r} spans={_lexical_spans(text)!r}")
        with self.assertRaises(ValueError):
            BoundaryAwarePhraseTokenizer.train(corpus, max_phrase_units=0)
        with self.assertRaises(TypeError):
            BoundaryAwarePhraseTokenizer.train(corpus, max_phrase_units=True)

        extended = BoundaryAwarePhraseTokenizer().extend(
            corpus, max_mining_work=500_000, max_new_tokens=12,
            max_phrase_units=2,
        )
        self.assertTrue(extended.phrases)
        for phrase in extended.phrases:
            self.assertLessEqual(
                len(_lexical_spans(phrase.decode("utf-8"))), 2,
                msg=f"extended phrase={phrase.decode('utf-8')!r}",
            )
        with self.assertRaises(ValueError):
            BoundaryAwarePhraseTokenizer().extend(corpus, max_phrase_units=0)

    def test_phrase_discovery_reduces_repeated_english_and_chinese_text(self):
        corpus = [
            "hello world, hello world!",
            "员工当前部门，员工当前部门。",
            "hello world and 员工当前部门",
        ] * 3
        tokenizer = BoundaryAwarePhraseTokenizer.train(corpus, max_mining_work=5_000_000)
        self.assertGreater(tokenizer.vocab_size, tokenizer.BASE_VOCAB_SIZE)
        for text in corpus:
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        sample = "hello world"
        self.assertLess(
            len(tokenizer.encode(sample, add_bos=False)),
            len(sample.encode("utf-8")),
        )

    def test_unseen_mixed_script_whitespace_punctuation_and_emoji_are_lossless(self):
        tokenizer = BoundaryAwarePhraseTokenizer.train(["known phrase known phrase"] * 3)
        text = "未知🙂\t mixed  中英, e\u0301!"
        ids = tokenizer.encode(text)
        self.assertEqual(tokenizer.decode(ids), text)
        self.assertEqual(tokenizer.decode(tokenizer.encode(text, add_bos=False, add_eos=True)), text)

    def test_longest_match_wins_and_byte_fallback_completes_text(self):
        tokenizer = BoundaryAwarePhraseTokenizer([b"abc", b"abcd"])
        ids = tokenizer.encode("abcdX", add_bos=False)
        self.assertEqual(ids[0], tokenizer.BASE_VOCAB_SIZE + 1)
        self.assertEqual(ids[1], ord("X") + 4)
        self.assertEqual(tokenizer.decode(ids), "abcdX")

    def test_training_and_metadata_are_deterministic(self):
        corpus = ["alpha beta alpha beta", "alpha beta gamma"] * 4
        first = BoundaryAwarePhraseTokenizer.train(corpus)
        second = BoundaryAwarePhraseTokenizer.train(reversed(corpus))
        self.assertEqual(first.to_metadata(), second.to_metadata())
        restored = BoundaryAwarePhraseTokenizer.from_metadata(first.to_metadata())
        self.assertEqual(restored.fingerprint, first.fingerprint)
        self.assertEqual(restored.encode("alpha beta"), first.encode("alpha beta"))

    def test_extension_appends_ids_and_preserves_old_decode_meanings(self):
        base = BoundaryAwarePhraseTokenizer.train(["alpha beta alpha beta"] * 4)
        old_phrases = base.phrases
        old_fingerprint = base.fingerprint
        extended = base.extend(["novel expression novel expression"] * 5)
        self.assertGreater(extended.vocab_size, base.vocab_size)
        self.assertEqual(extended.phrases[:len(old_phrases)], old_phrases)
        self.assertEqual(extended.parent_fingerprint, old_fingerprint)
        self.assertEqual(extended.lineage_fingerprints, (old_fingerprint,))
        for token_id in range(base.BASE_VOCAB_SIZE, base.vocab_size):
            self.assertEqual(
                extended.decode([token_id]),
                base.decode([token_id]),
            )
        self.assertEqual(
            BoundaryAwarePhraseTokenizer.from_metadata(extended.to_metadata()).fingerprint,
            extended.fingerprint,
        )

    def test_extension_must_pay_parent_lineage_overhead_from_actual_base_snapshot(self):
        base = BoundaryAwarePhraseTokenizer()
        corpus = ["abc abc abc abc"]

        child_without_new_phrase = BoundaryAwarePhraseTokenizer(
            base.phrases,
            parent_fingerprint=base.fingerprint,
            lineage_fingerprints=(base.fingerprint,),
        )
        child_with_phrase = BoundaryAwarePhraseTokenizer(
            [b"abc abc"],
            parent_fingerprint=base.fingerprint,
            lineage_fingerprints=(base.fingerprint,),
        )
        base_cost = _serialized_corpus_cost(
            corpus, base, consume_work=lambda amount=1: None
        )
        empty_child_cost = _serialized_corpus_cost(
            corpus, child_without_new_phrase, consume_work=lambda amount=1: None
        )
        phrase_child_cost = _serialized_corpus_cost(
            corpus, child_with_phrase, consume_work=lambda amount=1: None
        )
        self.assertGreater(empty_child_cost, base_cost)
        self.assertGreater(phrase_child_cost, base_cost)

        # The phrase alone looks profitable relative to an already-created
        # child snapshot, but it cannot pay for the child lineage plus phrase
        # metadata when compared with the actual parent snapshot.
        self.assertLess(phrase_child_cost, empty_child_cost)
        extended = base.extend(
            corpus, max_new_tokens=1, max_mining_work=5_000_000
        )
        self.assertIs(extended, base)

    def test_extension_scoring_includes_parent_dictionary_and_full_lineage(self):
        base = BoundaryAwarePhraseTokenizer(
            [b"alpha beta"],
            parent_fingerprint="a" * 64,
            lineage_fingerprints=("a" * 64,),
        )
        corpus = ["alpha beta gamma alpha beta gamma"] * 3
        extended = base.extend(
            corpus, max_new_tokens=1, max_mining_work=5_000_000
        )
        self.assertGreater(len(extended.phrases), len(base.phrases))
        self.assertEqual(extended.phrases[:len(base.phrases)], base.phrases)
        self.assertEqual(extended.parent_fingerprint, base.fingerprint)
        self.assertEqual(
            extended.lineage_fingerprints,
            (*base.lineage_fingerprints, base.fingerprint),
        )

        prospective_child = BoundaryAwarePhraseTokenizer(
            base.phrases,
            parent_fingerprint=base.fingerprint,
            lineage_fingerprints=(*base.lineage_fingerprints, base.fingerprint),
        )
        baseline_cost = _serialized_corpus_cost(
            corpus, prospective_child, consume_work=lambda amount=1: None
        )
        extended_cost = _serialized_corpus_cost(
            corpus, extended, consume_work=lambda amount=1: None
        )
        self.assertLess(extended_cost, baseline_cost)
        self.assertEqual(
            BoundaryAwarePhraseTokenizer.from_metadata(extended.to_metadata()).fingerprint,
            extended.fingerprint,
        )

        second = extended.extend(
            ["a second unusually long expression repeated exactly"] * 4,
            max_new_tokens=1,
            max_mining_work=5_000_000,
        )
        self.assertEqual(second.parent_fingerprint, extended.fingerprint)
        self.assertEqual(
            second.lineage_fingerprints,
            (*extended.lineage_fingerprints, extended.fingerprint),
        )
        self.assertEqual(second.phrases[:len(extended.phrases)], extended.phrases)

    def test_extension_rejects_expensive_phrase_extending_existing_token(self):
        long_phrase = b"a" * 1000
        base = BoundaryAwarePhraseTokenizer([long_phrase])
        corpus = [long_phrase.decode("utf-8") + "!"] * 2
        extended = base.extend(
            corpus,
            max_new_tokens=1,
            max_mining_work=5_000_000,
        )
        # The current phrase is one atomic ID. Adding punctuation can save
        # only one ID per occurrence, which cannot pay the 1001-byte entry.
        self.assertIs(extended, base)
        self.assertEqual(extended.phrases, base.phrases)

    def test_no_growth_for_empty_or_zero_limit(self):
        base = BoundaryAwarePhraseTokenizer.train(["repeated words repeated words"] * 3)
        self.assertIs(base.extend([]), base)
        self.assertIs(base.extend(["another repeated phrase"] * 4, max_new_tokens=0), base)


    def test_suffix_automaton_discovers_repeats_within_and_across_documents(self):
        sequences = [
            [b"alpha", b" ", b"beta", b" ", b"alpha", b" ", b"beta"],
            [b"alpha", b" ", b"beta"],
            [b"gamma", b" ", b"delta"],
        ]
        work = [0]

        def consume(amount=1):
            work[0] += amount

        descriptors = _suffix_automaton_candidates(sequences, consume_work=consume)
        candidates = {
            tuple(sequences[doc][end - length + 1:end + 1])
            for doc, end, length in descriptors
        }
        self.assertIn((b"alpha", b" ", b"beta"), candidates)
        self.assertNotIn((b"gamma", b" ", b"delta"), candidates)
        self.assertGreater(work[0], 0)

    def test_suffix_automaton_never_creates_cross_document_phrases(self):
        sequences = [[b"left", b" boundary"], [b"boundary", b" right"]]
        work = [0]
        descriptors = _suffix_automaton_candidates(
            sequences, consume_work=lambda amount=1: work.__setitem__(0, work[0] + amount)
        )
        candidates = {
            tuple(sequences[doc][end - length + 1:end + 1])
            for doc, end, length in descriptors
        }
        self.assertNotIn((b" boundary", b"boundary"), candidates)
        self.assertNotIn((b"left", b" boundary", b"boundary"), candidates)

    def test_suffix_automaton_work_is_nlogn_bounded_on_unique_adversarial_input(self):
        sequence = [f"unique-{index}".encode("ascii") for index in range(1200)]
        work = [0]

        def consume(amount=1):
            work[0] += amount

        candidates = _suffix_automaton_candidates([sequence], consume_work=consume)
        self.assertEqual(candidates, ())
        self.assertLess(work[0], 3 * len(sequence) * len(sequence).bit_length())


    def test_suffix_automaton_matches_randomized_multidocument_bruteforce_oracle(self):
        import random

        rng = random.Random(20261231)

        def brute_force_counts(documents):
            counts = {}
            for document in documents:
                for start in range(len(document)):
                    for end in range(start + 1, len(document) + 1):
                        phrase = tuple(document[start:end])
                        counts[phrase] = counts.get(phrase, 0) + 1
            return counts

        for case_index in range(120):
            documents = [
                [bytes([97 + rng.randrange(4)]) for _ in range(rng.randrange(1, 9))]
                for _ in range(rng.randrange(1, 5))
            ]
            oracle = brute_force_counts(documents)
            work = [0]
            descriptors = _suffix_automaton_candidates(
                documents,
                consume_work=lambda amount=1: work.__setitem__(0, work[0] + amount),
                include_all_lengths=True,
            )
            actual = {
                tuple(documents[doc][end - length + 1:end + 1])
                for doc, end, length in descriptors
            }
            expected = {
                phrase for phrase, occurrence_count in oracle.items()
                if occurrence_count >= 2
            }
            self.assertEqual(
                actual,
                expected,
                msg=f"case {case_index}: SAM did not enumerate every repeated substring",
            )
            self.assertGreater(work[0], 0)

    def test_work_guard_rejects_large_quadratic_mining_request(self):
        with self.assertRaisesRegex(ValueError, "max_mining_work"):
            BoundaryAwarePhraseTokenizer.train(
                [" ".join(["word"] * 40)] * 3,
                max_mining_work=100,
            )

    def test_invalid_inputs_and_metadata_are_rejected(self):
        with self.assertRaises(TypeError):
            BoundaryAwarePhraseTokenizer.train("not a document iterable")
        with self.assertRaises(TypeError):
            BoundaryAwarePhraseTokenizer.train(["text"], max_mining_work=True)
        with self.assertRaises(ValueError):
            BoundaryAwarePhraseTokenizer.train(["text"], max_mining_work=0)
        with self.assertRaises(ValueError):
            BoundaryAwarePhraseTokenizer([b"\xff"])
        with self.assertRaises(ValueError):
            BoundaryAwarePhraseTokenizer([b"same", b"same"])
        tokenizer = BoundaryAwarePhraseTokenizer.train(["one phrase one phrase"] * 3)
        metadata = tokenizer.to_metadata()
        metadata["fingerprint"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            BoundaryAwarePhraseTokenizer.from_metadata(metadata)

    def test_reserved_tokens_are_ignored_and_out_of_range_ids_rejected(self):
        tokenizer = BoundaryAwarePhraseTokenizer.train(["repeat phrase repeat phrase"] * 3)
        self.assertEqual(tokenizer.decode([tokenizer.BOS, tokenizer.EOS]), "")
        with self.assertRaises(ValueError):
            tokenizer.decode([tokenizer.vocab_size])


if __name__ == "__main__":
    unittest.main()
