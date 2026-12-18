import unittest

from scripts.context_heldout_composition_experiment import (
    COMBINATIONS, HELDOUT_BY_SEED, encode_rows, split_factor_combinations,
)


class HeldoutFactorCompositionSplitTests(unittest.TestCase):
    def test_each_heldout_split_is_disjoint_and_preserves_factor_values(self):
        for heldout in COMBINATIONS:
            train, test = split_factor_combinations(heldout)
            self.assertEqual(len(train), 3)
            self.assertEqual(test, (heldout,))
            self.assertTrue(set(train).isdisjoint(test))
            self.assertEqual({pair[0] for pair in train}, {0, 1})
            self.assertEqual({pair[1] for pair in train}, {0, 1})

    def test_seed_schedule_covers_all_four_heldout_combinations(self):
        self.assertEqual(set(HELDOUT_BY_SEED), set(COMBINATIONS))

    def test_content_and_channel_are_separately_supervised_queries(self):
        rows = [(0, 1, "content"), (0, 1, "channel")]
        x, labels, context_ids, context_types, tasks = encode_rows(rows)
        self.assertEqual(tasks, ["content", "channel"])
        self.assertEqual(x.tolist(), [[1, 10, 2], [1, 11, 2]])
        self.assertEqual(labels.tolist(), [[-100, -100, 20], [-100, -100, 23]])
        self.assertEqual(context_ids.tolist(), [[40], [40]])
        self.assertEqual(context_types.tolist(), [[3], [3]])


if __name__ == "__main__":
    unittest.main()
