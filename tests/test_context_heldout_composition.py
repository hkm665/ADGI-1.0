import unittest

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.context_heldout_composition_experiment import (
    BOS_ID, CHANNEL_CONTEXT_IDS, EVIDENCE_RECORD_CHANNEL_ID, CHANNEL_TARGET_IDS,
    COMBINATIONS, CONTENT_CONTEXT_IDS, TASK_RECORD_CHANNEL_ID, CONTENT_TARGET_IDS,
    HELDOUT_BY_SEED, PROMPT, encode_rows, make_training_batch, score_generated_sequence,
    slice_generated_tokens, split_factor_combinations, tensor_fingerprint,
)


class HeldoutJointAutoregressiveTests(unittest.TestCase):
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

    def test_each_training_example_contains_both_typed_records_and_no_heldout_pair(self):
        heldout = (0, 0)
        (x, labels, context_ids, context_types), rows = make_training_batch(
            heldout, torch.Generator().manual_seed(7),
        )
        self.assertEqual(x.shape[1], 5)
        self.assertEqual(context_ids.shape[1], 2)
        self.assertEqual(context_types.shape[1], 2)
        self.assertEqual(context_types.tolist()[0], [
            TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID,
        ])
        observed = set()
        for content_id, channel_id in context_ids.tolist():
            self.assertIn(content_id, CONTENT_CONTEXT_IDS)
            self.assertIn(channel_id, CHANNEL_CONTEXT_IDS)
            observed.add((
                CONTENT_CONTEXT_IDS.index(content_id),
                CHANNEL_CONTEXT_IDS.index(channel_id),
            ))
        expected_train, _ = split_factor_combinations(heldout)
        self.assertEqual(observed, set(expected_train))
        self.assertNotIn(heldout, observed)
        self.assertEqual(set(rows), set(expected_train))
        for index, (content_bit, channel_bit) in enumerate(rows):
            self.assertEqual(
                labels[index].tolist(),
                [-100, -100, -100, CONTENT_TARGET_IDS[content_bit], CHANNEL_TARGET_IDS[channel_bit]],
            )
            self.assertEqual(x[index].tolist(), [
                BOS_ID, PROMPT[1], PROMPT[2], CONTENT_TARGET_IDS[content_bit], CHANNEL_TARGET_IDS[channel_bit],
            ])

    def test_teacher_forcing_targets_are_causally_aligned_after_two_record_prefix(self):
        (x, labels, context_ids, context_types), rows = make_training_batch(
            (1, 1), torch.Generator().manual_seed(11),
        )
        config = NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0,
            context_types=6, tie_embeddings=True,
        )
        model = build_model(config)
        output = model(
            x, labels=labels, context_input_ids=context_ids,
            context_type_ids=context_types,
        )
        # Two context records are prepended. The separator predicts the first
        # output at combined logit 4; the first output predicts the second at 5.
        self.assertEqual(output["logits"].shape[1], 7)
        combined_labels = torch.cat((
            torch.full((len(rows), 2), -100, dtype=torch.long), labels,
        ), dim=1)
        shifted = combined_labels[:, 1:]
        manual = torch.nn.functional.cross_entropy(
            output["logits"][:, :-1, :].contiguous().view(-1, 64),
            shifted.contiguous().view(-1), ignore_index=-100,
        )
        self.assertTrue(torch.allclose(output["loss"], manual, atol=1e-7, rtol=1e-6))

    def test_second_gold_token_cannot_leak_into_its_own_predictor(self):
        rows = [(1, 0)]
        x, labels, context_ids, context_types = encode_rows(rows)
        alternate = x.clone()
        alternate[0, -1] = 31 if int(x[0, -1].item()) != 31 else 32
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0,
            context_types=6, tie_embeddings=True,
        ))
        model.eval()
        with torch.no_grad():
            original_logits = model(
                x, context_input_ids=context_ids, context_type_ids=context_types,
            )["logits"]
            alternate_logits = model(
                alternate, context_input_ids=context_ids, context_type_ids=context_types,
            )["logits"]
        # The second gold token sits at combined input position 6. The logit
        # at position 5 predicts it and must not depend on that future input.
        self.assertTrue(torch.allclose(
            original_logits[:, :6, :], alternate_logits[:, :6, :],
            atol=1e-6, rtol=1e-6,
        ))

    def test_value_and_cognitive_channel_embeddings_receive_gradients(self):
        rows = [(0, 1), (1, 0), (1, 1)]
        x, labels, context_ids, context_types = encode_rows(rows)
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0,
            context_types=6, tie_embeddings=True,
        ))
        model(x, labels=labels, context_input_ids=context_ids,
              context_type_ids=context_types)["loss"].backward()
        token_grad = model.token_embedding.weight.grad
        type_grad = model.context_type_embedding.weight.grad
        self.assertGreater(torch.count_nonzero(token_grad[40:42]).item(), 0)
        self.assertGreater(torch.count_nonzero(token_grad[42:44]).item(), 0)
        self.assertGreater(torch.count_nonzero(type_grad[TASK_RECORD_CHANNEL_ID]).item(), 0)
        self.assertGreater(torch.count_nonzero(type_grad[EVIDENCE_RECORD_CHANNEL_ID]).item(), 0)

    def test_generate_returns_prompt_plus_two_tokens_and_slice_excludes_prompt(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0,
            context_types=6, tie_embeddings=True,
        ))
        prompt = torch.tensor([PROMPT, PROMPT], dtype=torch.long)
        context_ids = torch.tensor([
            [CONTENT_CONTEXT_IDS[0], CHANNEL_CONTEXT_IDS[1]],
            [CONTENT_CONTEXT_IDS[1], CHANNEL_CONTEXT_IDS[0]],
        ], dtype=torch.long)
        context_types = torch.tensor([
            [TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID],
            [TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID],
        ], dtype=torch.long)
        generated = model.generate(
            prompt, max_new_tokens=2,
            context_input_ids=context_ids, context_type_ids=context_types,
        )
        self.assertEqual(generated.shape, (2, len(PROMPT) + 2))
        self.assertTrue(torch.equal(generated[:, :len(PROMPT)], prompt))
        new_tokens = slice_generated_tokens(generated, len(PROMPT))
        self.assertEqual(new_tokens.shape, (2, 2))

    def test_joint_exact_match_uses_both_positions_from_one_sequence(self):
        good = score_generated_sequence(
            [CONTENT_TARGET_IDS[1], CHANNEL_TARGET_IDS[0]], 1, 0,
        )
        self.assertTrue(good["first_correct"])
        self.assertTrue(good["second_correct"])
        self.assertTrue(good["joint_correct"])
        wrong_second = score_generated_sequence(
            [CONTENT_TARGET_IDS[1], CHANNEL_TARGET_IDS[1]], 1, 0,
        )
        self.assertTrue(wrong_second["first_correct"])
        self.assertFalse(wrong_second["second_correct"])
        self.assertFalse(wrong_second["joint_correct"])

    def test_invalid_tokens_and_wrong_length_are_not_counted_as_correct(self):
        invalid = score_generated_sequence([CONTENT_TARGET_IDS[0], 63], 0, 0)
        self.assertTrue(invalid["first_correct"])
        self.assertFalse(invalid["second_valid"])
        self.assertFalse(invalid["joint_correct"])
        short = score_generated_sequence([CONTENT_TARGET_IDS[0]], 0, 0)
        self.assertFalse(short["length_ok"])
        self.assertFalse(short["joint_correct"])

    def test_tensor_fingerprint_does_not_require_numpy(self):
        value = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(tensor_fingerprint(value), tensor_fingerprint(value.clone()))
        self.assertNotEqual(tensor_fingerprint(value), tensor_fingerprint(value + 1))


if __name__ == "__main__":
    unittest.main()
