import unittest

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.context_heldout_composition_experiment import (
    BOS_ID, COMBINATIONS, EVIDENCE_RECORD_CHANNEL_ID, HELDOUT_BY_SEED,
    INPUT_VALUE_IDS, OUTPUT_VALUE_IDS, PROMPT, TASK_RECORD_CHANNEL_ID,
    encode_context_records, encode_rows, evaluate, make_training_batch,
    score_generated_sequence, slice_generated_tokens, split_factor_combinations,
    tensor_fingerprint,
)


class SharedValueHeldoutTests(unittest.TestCase):
    def test_splits_are_disjoint_and_preserve_both_factor_values(self):
        for heldout in COMBINATIONS:
            train, test = split_factor_combinations(heldout)
            self.assertEqual(len(train), 3)
            self.assertEqual(test, (heldout,))
            self.assertTrue(set(train).isdisjoint(test))
            self.assertEqual({pair[0] for pair in train}, {0, 1})
            self.assertEqual({pair[1] for pair in train}, {0, 1})

    def test_seed_schedule_covers_all_four_heldout_pairs(self):
        self.assertEqual(set(HELDOUT_BY_SEED), set(COMBINATIONS))

    def test_input_value_ids_are_shared_between_fields(self):
        for bit in (0, 1):
            ids, types = encode_context_records(bit, bit, 0)
            self.assertEqual(ids, (INPUT_VALUE_IDS[bit], INPUT_VALUE_IDS[bit]))
            self.assertEqual(types, (TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID))

    def test_only_whole_typed_record_pairs_are_permuted(self):
        ids0, types0 = encode_context_records(0, 1, 0)
        ids1, types1 = encode_context_records(0, 1, 1)
        self.assertEqual(ids1, tuple(reversed(ids0)))
        self.assertEqual(types1, tuple(reversed(types0)))
        self.assertEqual(set(zip(ids0, types0)), set(zip(ids1, types1)))
        self.assertNotEqual(set(zip(tuple(reversed(ids0)), types0)), set(zip(ids0, types0)))
        self.assertNotEqual(set(zip(ids0, tuple(reversed(types0)))), set(zip(ids0, types0)))

    def test_training_batch_balances_permutations_for_every_seen_pair(self):
        (_, _, context_ids, context_types), rows = make_training_batch(
            (0, 0), torch.Generator().manual_seed(7)
        )
        self.assertEqual(len(rows), 30)
        for pair in split_factor_combinations((0, 0))[0]:
            permutations = [p for c, h, p in rows if (c, h) == pair]
            self.assertEqual(permutations.count(0), 5)
            self.assertEqual(permutations.count(1), 5)
        for (content, channel, permutation), ids, types in zip(
            rows, context_ids.tolist(), context_types.tolist()
        ):
            expected_ids, expected_types = encode_context_records(content, channel, permutation)
            self.assertEqual(tuple(ids), expected_ids)
            self.assertEqual(tuple(types), expected_types)

    def test_training_excludes_heldout_and_uses_shared_output_ids(self):
        (inputs, labels, _, _), rows = make_training_batch(
            (1, 1), torch.Generator().manual_seed(9)
        )
        self.assertNotIn((1, 1), {(c, h) for c, h, _ in rows})
        self.assertEqual({(c, h) for c, h, _ in rows}, set(split_factor_combinations((1, 1))[0]))
        for index, (content, channel, _) in enumerate(rows):
            self.assertEqual(
                labels[index].tolist(),
                [-100, -100, -100, OUTPUT_VALUE_IDS[content], OUTPUT_VALUE_IDS[channel]],
            )
            self.assertEqual(
                inputs[index].tolist(),
                [BOS_ID, PROMPT[1], PROMPT[2], OUTPUT_VALUE_IDS[content], OUTPUT_VALUE_IDS[channel]],
            )

    def test_teacher_forcing_targets_are_causally_aligned(self):
        (inputs, labels, context_ids, context_types), rows = make_training_batch(
            (1, 1), torch.Generator().manual_seed(11)
        )
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=8, dropout=0.0, context_types=6, tie_embeddings=True,
        ))
        output = model(
            inputs, labels=labels, context_input_ids=context_ids, context_type_ids=context_types
        )
        combined_labels = torch.cat((
            torch.full((len(rows), 2), -100, dtype=torch.long), labels
        ), dim=1)
        manual_loss = torch.nn.functional.cross_entropy(
            output["logits"][:, :-1, :].contiguous().view(-1, 64),
            combined_labels[:, 1:].contiguous().view(-1),
            ignore_index=-100,
        )
        self.assertTrue(torch.allclose(output["loss"], manual_loss, atol=1e-7, rtol=1e-6))

    def test_future_gold_token_does_not_leak_into_its_predictor(self):
        inputs, _, context_ids, context_types = encode_rows([(1, 0, 1)])
        alternate = inputs.clone()
        alternate[0, -1] = 31
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=8, dropout=0.0, context_types=6, tie_embeddings=True,
        ))
        model.eval()
        with torch.no_grad():
            original = model(
                inputs, context_input_ids=context_ids, context_type_ids=context_types
            )["logits"]
            changed = model(
                alternate, context_input_ids=context_ids, context_type_ids=context_types
            )["logits"]
        self.assertTrue(torch.allclose(original[:, :6], changed[:, :6], atol=1e-6, rtol=1e-6))

    def test_shared_input_output_value_and_both_type_embeddings_receive_gradients(self):
        inputs, labels, context_ids, context_types = encode_rows([
            (0, 1, 0), (1, 0, 1), (1, 1, 0)
        ])
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=8, dropout=0.0, context_types=6, tie_embeddings=True,
        ))
        model(
            inputs, labels=labels, context_input_ids=context_ids, context_type_ids=context_types
        )["loss"].backward()
        token_grad = model.token_embedding.weight.grad
        type_grad = model.context_type_embedding.weight.grad
        self.assertGreater(torch.count_nonzero(token_grad[40:42]).item(), 0)
        self.assertGreater(torch.count_nonzero(token_grad[20:22]).item(), 0)
        self.assertGreater(torch.count_nonzero(type_grad[TASK_RECORD_CHANNEL_ID]).item(), 0)
        self.assertGreater(torch.count_nonzero(type_grad[EVIDENCE_RECORD_CHANNEL_ID]).item(), 0)

    def test_output_values_are_shared_and_position_defines_field(self):
        self.assertEqual(OUTPUT_VALUE_IDS, (20, 21))
        good = score_generated_sequence([OUTPUT_VALUE_IDS[1], OUTPUT_VALUE_IDS[0]], 1, 0)
        self.assertTrue(good["joint_correct"])
        wrong = score_generated_sequence([OUTPUT_VALUE_IDS[1], OUTPUT_VALUE_IDS[1]], 1, 0)
        self.assertFalse(wrong["joint_correct"])

    def test_evaluation_calls_generate_for_both_context_permutations(self):
        class DeterministicTypedModel:
            def eval(self):
                return self

            def generate(self, input_ids, *, max_new_tokens, context_input_ids, context_type_ids):
                self.assert_two_tokens = max_new_tokens == 2
                outputs = []
                for values, types in zip(context_input_ids.tolist(), context_type_ids.tolist()):
                    by_type = dict(zip(types, values))
                    content_bit = INPUT_VALUE_IDS.index(by_type[TASK_RECORD_CHANNEL_ID])
                    channel_bit = INPUT_VALUE_IDS.index(by_type[EVIDENCE_RECORD_CHANNEL_ID])
                    outputs.append(input_ids[0].tolist() + [
                        OUTPUT_VALUE_IDS[content_bit], OUTPUT_VALUE_IDS[channel_bit]
                    ])
                return torch.tensor(outputs, dtype=torch.long)

        result = evaluate(DeterministicTypedModel(), ((0, 1),))
        self.assertEqual(result["generation_api_calls"], 2)
        self.assertEqual(result["evaluated_examples"], 2)
        self.assertEqual(set(result["per_combination"]["01"]["permutation"]), {"0", "1"})
        self.assertEqual(result["joint_accuracy"], 1.0)

    def test_generate_prefix_slice_and_same_sequence_joint_metric(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=8, dropout=0.0, context_types=6, tie_embeddings=True,
        ))
        prompt = torch.tensor([PROMPT], dtype=torch.long)
        ids, types = encode_context_records(1, 0, 1)
        generated = model.generate(
            prompt, max_new_tokens=2,
            context_input_ids=torch.tensor([ids]), context_type_ids=torch.tensor([types]),
        )
        self.assertEqual(generated.shape, (1, len(PROMPT) + 2))
        self.assertTrue(torch.equal(generated[:, :len(PROMPT)], prompt))
        self.assertEqual(slice_generated_tokens(generated, len(PROMPT)).shape, (1, 2))
        self.assertTrue(score_generated_sequence(
            [OUTPUT_VALUE_IDS[1], OUTPUT_VALUE_IDS[0]], 1, 0
        )["joint_correct"])

    def test_invalid_tokens_and_wrong_length_are_not_correct(self):
        self.assertFalse(score_generated_sequence([OUTPUT_VALUE_IDS[0], 63], 0, 0)["joint_correct"])
        self.assertFalse(score_generated_sequence([OUTPUT_VALUE_IDS[0]], 0, 0)["joint_correct"])

    def test_tensor_fingerprint_does_not_require_numpy(self):
        value = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(tensor_fingerprint(value), tensor_fingerprint(value.clone()))
        self.assertNotEqual(tensor_fingerprint(value), tensor_fingerprint(value + 1))


if __name__ == "__main__":
    unittest.main()
