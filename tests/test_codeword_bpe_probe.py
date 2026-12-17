import unittest

from scripts.run_codeword_bpe_probe import (
    apply_merges, expand_merges, train_pair_bpe,
)


class CodewordBpeProbeTests(unittest.TestCase):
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
