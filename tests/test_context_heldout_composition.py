import unittest

import torch

from scripts.context_heldout_composition_experiment import (
    COMBINATIONS, HELDOUT_BY_SEED, encode_rows, make_training_batch, split_factor_combinations,
    select_target_prediction_logits, tensor_fingerprint,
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

    def test_training_batch_excludes_heldout_pair_and_preserves_each_task(self):
        heldout = (0, 0)
        batch = make_training_batch(heldout, torch.Generator().manual_seed(7))
        _, labels, context_ids, context_types, tasks = batch
        observed = {
            (int(context_ids[index, 0].item()) - 40,
             int(context_types[index, 0].item()) == 3)
            for index in range(len(tasks))
        }
        observed = {(content, int(channel)) for content, channel in observed}
        expected_train, _ = split_factor_combinations(heldout)
        self.assertEqual(observed, set(expected_train))
        self.assertNotIn(heldout, observed)
        for index, (content_bit, channel_bit) in enumerate(
            ( (int(context_ids[i, 0].item()) - 40,
               int(context_types[i, 0].item()) == 3) for i in range(len(tasks)) )
        ):
            channel_bit = int(channel_bit)
            expected = 20 + content_bit if tasks[index] == "content" else 22 + channel_bit
            self.assertEqual(int(labels[index, 2].item()), expected)

    def test_target_logits_follow_causal_shift_and_context_prefix(self):
        # Without a context prefix, text target position 2 is predicted at 1.
        logits = torch.zeros((1, 3, 5))
        logits[0, 1, 3] = 9.0
        logits[0, 2, 4] = 10.0
        selected = select_target_prediction_logits(
            logits, context_length=0, target_position=2,
        )
        self.assertEqual(selected.argmax(dim=-1).tolist(), [3])

        # With one prepended cognitive-context token, all text positions move
        # right by one; the same target is now predicted at combined position 2.
        prefixed_logits = torch.zeros((1, 4, 5))
        prefixed_logits[0, 1, 3] = 8.0
        prefixed_logits[0, 2, 4] = 9.0
        prefixed_logits[0, 3, 2] = 10.0
        selected = select_target_prediction_logits(
            prefixed_logits, context_length=1, target_position=2,
        )
        self.assertEqual(selected.argmax(dim=-1).tolist(), [4])

    def test_tensor_fingerprint_does_not_require_numpy(self):
        value = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(tensor_fingerprint(value), tensor_fingerprint(value.clone()))
        self.assertNotEqual(tensor_fingerprint(value), tensor_fingerprint(value + 1))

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
