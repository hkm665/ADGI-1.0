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

    def test_no_merge_below_frequency_threshold(self):
        self.assertEqual(
            train_pair_bpe([[1, 2], [3, 4]], base_vocab_size=5,
                           max_merges=10, min_frequency=2),
            [],
        )

    def test_merges_do_not_mutate_input(self):
        sequence = [1, 2, 1, 2]
        merged = apply_merges(sequence, [(1, 2, 5)])
        self.assertEqual(sequence, [1, 2, 1, 2])
        self.assertEqual(merged, [5, 5])


if __name__ == "__main__":
    unittest.main()
