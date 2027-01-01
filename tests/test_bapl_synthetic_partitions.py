import unittest

from scripts.bapl_synthetic_partitions import build_synthetic_bapl_partitions


class SyntheticBAPLPartitionTests(unittest.TestCase):
    def test_partitions_are_nonempty_and_document_disjoint(self):
        parts = build_synthetic_bapl_partitions(31415)
        groups = [set(group) for group in parts]
        self.assertTrue(all(groups))
        for i, left in enumerate(groups):
            for right in groups[i + 1:]:
                self.assertFalse(left & right)

    def test_seed_is_deterministic_and_changes_assignment(self):
        self.assertEqual(
            build_synthetic_bapl_partitions(1729),
            build_synthetic_bapl_partitions(1729),
        )
        self.assertNotEqual(
            build_synthetic_bapl_partitions(1729),
            build_synthetic_bapl_partitions(2718),
        )

    def test_partition_sizes_cover_full_cartesian_corpus(self):
        parts = build_synthetic_bapl_partitions()
        self.assertEqual([len(group) for group in parts], [768, 245, 261, 262])
        self.assertEqual(len(set(text for group in parts for text in group)), 1536)


if __name__ == "__main__":
    unittest.main()
