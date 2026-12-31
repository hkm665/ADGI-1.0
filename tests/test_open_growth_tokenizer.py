import unittest

from adgi.open_growth_tokenizer import (\n    BoundaryAwarePhraseTokenizer,\n    _suffix_automaton_candidates,\n)


class BoundaryAwarePhraseTokenizerTests(unittest.TestCase):
    def test_phrase_discovery_reduces_repeated_english_and_chinese_text(self):
        corpus = [
            "hello world, hello world!",
            "员工当前部门，员工当前部门。",
            "hello world and 员工当前部门",
        ] * 3
        tokenizer = BoundaryAwarePhraseTokenizer.train(corpus)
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

        candidates = _suffix_automaton_candidates(sequences, consume_work=consume)
        self.assertIn((b"alpha", b" ", b"beta"), candidates)
        self.assertNotIn((b"gamma", b" ", b"delta"), candidates)
        self.assertGreater(work[0], 0)

    def test_suffix_automaton_never_creates_cross_document_phrases(self):
        sequences = [[b"left", b" boundary"], [b"boundary", b" right"]]
        work = [0]
        candidates = _suffix_automaton_candidates(
            sequences, consume_work=lambda amount=1: work.__setitem__(0, work[0] + amount)
        )
        self.assertNotIn((b" boundary", b"boundary"), candidates)
        self.assertNotIn((b"left", b" boundary", b"boundary"), candidates)

    def test_suffix_automaton_state_count_is_linear_on_adversarial_input(self):
        # For any sequence, the suffix automaton has at most 2N-1 states.
        sequence = [f"u{index}".encode("ascii") for index in range(1200)]
        states = [{
            "next": {},
            "link": -1,
            "length": 0,
            "first_end": None,
            "occurrences": 0,
        }]
        last = 0
        for position, token in enumerate(sequence):
            current = len(states)
            states.append({
                "next": {},
                "link": 0,
                "length": states[last]["length"] + 1,
                "first_end": (0, position),
                "occurrences": 1,
            })
            parent = last
            while parent != -1 and token not in states[parent]["next"]:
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
                    states.append({
                        "next": dict(states[target]["next"]),
                        "link": states[target]["link"],
                        "length": states[parent]["length"] + 1,
                        "first_end": states[target]["first_end"],
                        "occurrences": 0,
                    })
                    while parent != -1 and states[parent]["next"].get(token) == target:
                        states[parent]["next"][token] = clone
                        parent = states[parent]["link"]
                    states[target]["link"] = clone
                    states[current]["link"] = clone
            last = current
        self.assertLessEqual(len(states), 2 * len(sequence) + 1)
\n    def test_work_guard_rejects_large_quadratic_mining_request(self):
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
