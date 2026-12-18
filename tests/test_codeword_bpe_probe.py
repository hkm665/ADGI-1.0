import random
import unittest
from collections import Counter
from pathlib import Path

from scripts.run_codeword_bpe_probe import (
    apply_merges, expand_merges, run_probe, train_pair_bpe,
)


class CodewordBpeProbeTests(unittest.TestCase):
    @staticmethod
    def _reference_train(sequences, *, base_vocab_size, max_merges, min_frequency):
        """Slow, intentionally obvious BPE oracle for randomized differential tests."""
        current = [list(sequence) for sequence in sequences]
        merges = []
        next_id = base_vocab_size
        while len(merges) < max_merges:
            counts = Counter(
                pair
                for sequence in current
                for pair in zip(sequence, sequence[1:])
            )
            eligible = [pair for pair, count in counts.items() if count >= min_frequency]
            if not eligible:
                break
            selected = min(eligible, key=lambda pair: (-counts[pair], pair[0], pair[1]))
            left, right = selected
            updated = []
            for sequence in current:
                output = []
                index = 0
                while index < len(sequence):
                    if (
                        index + 1 < len(sequence)
                        and sequence[index] == left
                        and sequence[index + 1] == right
                    ):
                        output.append(next_id)
                        index += 2
                    else:
                        output.append(sequence[index])
                        index += 1
                updated.append(output)
            merges.append((left, right, next_id))
            current = updated
            next_id += 1
        return merges, current

    def test_optimized_trainer_matches_reference_on_seeded_random_corpora(self):
        for seed in range(100):
            rng = random.Random(seed)
            sequences = [
                [rng.randrange(6) for _ in range(rng.randrange(0, 18))]
                for _ in range(rng.randrange(1, 10))
            ]
            max_merges = rng.randrange(0, 12)
            min_frequency = rng.choice((2, 3, 4))
            expected_merges, expected_sequences = self._reference_train(
                sequences,
                base_vocab_size=6,
                max_merges=max_merges,
                min_frequency=min_frequency,
            )
            actual_merges = train_pair_bpe(
                sequences,
                base_vocab_size=6,
                max_merges=max_merges,
                min_frequency=min_frequency,
            )
            self.assertEqual(actual_merges, expected_merges, msg=f"seed={seed}")
            for original, expected in zip(sequences, expected_sequences):
                actual = apply_merges(original, actual_merges)
                self.assertEqual(actual, expected, msg=f"seed={seed}")
                self.assertEqual(expand_merges(actual, actual_merges), original, msg=f"seed={seed}")

    def test_run_probe_rejects_invalid_vocabulary_budget_before_reading_dataset(self):
        missing = Path("this-dataset-does-not-exist.json")
        with self.assertRaisesRegex(ValueError, "first_layer_vocab_size must be an integer >= 260"):
            run_probe(missing, first_layer_vocab_size=259)
        with self.assertRaisesRegex(ValueError, "total_vocab_size must be an integer >= first_layer_vocab_size"):
            run_probe(missing, first_layer_vocab_size=260, total_vocab_size=259)
        with self.assertRaisesRegex(ValueError, "repeats must be a positive integer"):
            run_probe(missing, repeats=0)

    def test_pair_merges_are_deterministic_and_lossless(self):
        sequences = [[1, 2, 1, 2, 3], [1, 2, 3], [1, 2, 1, 2]]
        merges = train_pair_bpe(
            sequences, base_vocab_size=10, max_merges=4, min_frequency=2,
        )
        self.assertEqual(merges, train_pair_bpe(
            sequences, base_vocab_size=10, max_merges=4, min_frequency=2,
        ))
        for sequence in sequences:
            merged = apply_merges(sequence, merges)
            self.assertEqual(expand_merges(merged, merges), sequence)

    def test_overlapping_pair_counts_merge_left_to_right(self):
        merges = train_pair_bpe([[1, 1, 1]], base_vocab_size=4,
                                max_merges=1, min_frequency=2)
        self.assertEqual(merges, [(1, 1, 4)])
        self.assertEqual(apply_merges([1, 1, 1], merges), [4, 1])

    def test_pairs_never_cross_document_boundaries(self):
        self.assertEqual(
            train_pair_bpe([[1], [2]], base_vocab_size=3,
                           max_merges=5, min_frequency=2),
            [],
        )

    def test_rejects_ids_outside_base_vocabulary(self):
        with self.assertRaises(ValueError):
            train_pair_bpe([[1, 4]], base_vocab_size=4,
                           max_merges=1, min_frequency=2)

    def test_no_merge_below_frequency_threshold(self):
        self.assertEqual(
            train_pair_bpe([[1, 2], [3, 4]], base_vocab_size=5,
                           max_merges=10, min_frequency=2),
            [],
        )

    def test_deep_merge_chain_expands_without_recursion(self):
        merges = [(0, 1, 3)]
        previous = 3
        for merged_id in range(4, 1504):
            merges.append((previous, 2, merged_id))
            previous = merged_id
        self.assertEqual(expand_merges([previous], merges), [0, 1] + [2] * 1500)

    def test_merges_do_not_mutate_input(self):
        sequence = [1, 2, 1, 2]
        merged = apply_merges(sequence, [(1, 2, 5)])
        self.assertEqual(sequence, [1, 2, 1, 2])
        self.assertEqual(merged, [5, 5])


if __name__ == "__main__":
    unittest.main()
