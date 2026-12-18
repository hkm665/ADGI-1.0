import unittest

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.context_heldout_composition_experiment import (
    BOS_ID, CHANNEL_CONTEXT_IDS, EVIDENCE_RECORD_CHANNEL_ID, CHANNEL_TARGET_IDS,
    COMBINATIONS, CONTENT_CONTEXT_IDS, TASK_RECORD_CHANNEL_ID, CONTENT_TARGET_IDS,
    HELDOUT_BY_SEED, OUTPUT_VALUE_IDS, PROMPT, VALUE_CONTEXT_IDS,
    decode_context_records, encode_context_records, encode_rows, evaluate,
    make_training_batch, score_generated_sequence, slice_generated_tokens,
    split_factor_combinations, tensor_fingerprint, _has_both_pair_permutations,
)


def tiny_model():
    return build_model(NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4,
        n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0,
        context_types=6, tie_embeddings=False,
    ))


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

    def test_input_value_ids_are_shared_between_fields(self):
        self.assertEqual(CONTENT_CONTEXT_IDS, CHANNEL_CONTEXT_IDS)
        self.assertEqual(CONTENT_CONTEXT_IDS, VALUE_CONTEXT_IDS)

    def test_output_value_ids_are_shared_between_positions(self):
        self.assertEqual(CONTENT_TARGET_IDS, CHANNEL_TARGET_IDS)
        self.assertEqual(CONTENT_TARGET_IDS, OUTPUT_VALUE_IDS)

    def test_complete_record_pair_swap_preserves_decoded_semantics(self):
        ids0, types0 = encode_context_records(0, 1, permutation=0)
        ids1, types1 = encode_context_records(0, 1, permutation=1)
        self.assertEqual(decode_context_records(ids0, types0), (0, 1))
        self.assertEqual(decode_context_records(ids1, types1), (0, 1))
        self.assertEqual(ids1, list(reversed(ids0)))
        self.assertEqual(types1, list(reversed(types0)))

    def test_value_only_or_type_only_swap_changes_field_binding(self):
        ids, types = encode_context_records(0, 1, permutation=0)
        value_only_swap = list(reversed(ids))
        type_only_swap = list(reversed(types))
        self.assertNotEqual(decode_context_records(value_only_swap, types), (0, 1))
        self.assertNotEqual(decode_context_records(ids, type_only_swap), (0, 1))

    def test_training_batch_is_leakage_safe_and_balances_each_pair_permutation(self):
        heldout = (0, 0)
        (x, labels, context_ids, context_types), rows, permutations = make_training_batch(
            heldout, torch.Generator().manual_seed(7),
        )
        self.assertEqual(x.shape[1], 5)
        self.assertEqual(context_ids.shape[1], 2)
        self.assertEqual(context_types.shape[1], 2)
        observed = set()
        counts = {}
        for (content_bit, channel_bit), permutation, ids, types in zip(
            rows, permutations, context_ids.tolist(), context_types.tolist(),
        ):
            observed.add((content_bit, channel_bit))
            counts.setdefault((content_bit, channel_bit), {0: 0, 1: 0})[permutation] += 1
            self.assertEqual(decode_context_records(ids, types), (content_bit, channel_bit))
        expected_train, _ = split_factor_combinations(heldout)
        self.assertEqual(observed, set(expected_train))
        self.assertNotIn(heldout, observed)
        self.assertEqual(set(rows), set(expected_train))
        self.assertTrue(all(value == {0: 5, 1: 5} for value in counts.values()))
        for index, (content_bit, channel_bit) in enumerate(rows):
            self.assertEqual(
                labels[index].tolist(),
                [-100, -100, -100, OUTPUT_VALUE_IDS[content_bit], OUTPUT_VALUE_IDS[channel_bit]],
            )
            self.assertEqual(x[index].tolist(), [
                BOS_ID, PROMPT[1], PROMPT[2],
                OUTPUT_VALUE_IDS[content_bit], OUTPUT_VALUE_IDS[channel_bit],
            ])

    def test_teacher_forcing_targets_are_causally_aligned(self):
        (x, labels, context_ids, context_types), rows = encode_rows(
            [(0, 1), (1, 0)], permutations=[0, 1],
        ), [(0, 1), (1, 0)]
        model = tiny_model()
        output = model(
            x, labels=labels, context_input_ids=context_ids,
            context_type_ids=context_types,
        )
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
        x, _, context_ids, context_types = encode_rows([(1, 0)], permutations=[1])
        alternate = x.clone()
        alternate[0, -1] = 31 if int(x[0, -1].item()) != 31 else 32
        model = tiny_model()
        model.eval()
        with torch.no_grad():
            original_logits = model(
                x, context_input_ids=context_ids, context_type_ids=context_types,
            )["logits"]
            alternate_logits = model(
                alternate, context_input_ids=context_ids, context_type_ids=context_types,
            )["logits"]
        self.assertTrue(torch.allclose(
            original_logits[:, :6, :], alternate_logits[:, :6, :],
            atol=1e-6, rtol=1e-6,
        ))

    def test_shared_input_output_and_both_type_embeddings_receive_gradients(self):
        x, labels, context_ids, context_types = encode_rows(
            [(0, 1), (1, 0), (1, 1), (0, 0)], permutations=[0, 1, 0, 1],
        )
        model = tiny_model()
        model(x, labels=labels, context_input_ids=context_ids,
              context_type_ids=context_types)["loss"].backward()
        self.assertGreater(torch.count_nonzero(model.token_embedding.weight.grad[40:42]).item(), 0)
        self.assertGreater(torch.count_nonzero(model.lm_head.weight.grad[20:22]).item(), 0)
        self.assertGreater(torch.count_nonzero(
            model.context_type_embedding.weight.grad[TASK_RECORD_CHANNEL_ID],
        ).item(), 0)
        self.assertGreater(torch.count_nonzero(
            model.context_type_embedding.weight.grad[EVIDENCE_RECORD_CHANNEL_ID],
        ).item(), 0)
        self.assertNotEqual(
            model.token_embedding.weight.data_ptr(), model.lm_head.weight.data_ptr(),
        )

    def test_evaluation_runs_both_permutations_and_keeps_canonical_output_schema(self):
        model = tiny_model()
        result = evaluate(model, ((0, 1),))
        self.assertEqual(result["generation_api_calls"], 2)
        self.assertEqual(result["evaluated_examples"], 2)
        self.assertEqual(set(result["per_combination_permutation"]["01"]), {"0", "1"})
        self.assertEqual(
            result["per_combination"]["01"]["joint_total"], 2,
        )
        self.assertEqual(
            result["per_combination_permutation"]["01"]["0"]["joint_total"], 1,
        )
        self.assertEqual(
            result["per_combination_permutation"]["01"]["1"]["joint_total"], 1,
        )
        self.assertIn(
            "content_confusion_matrix_rows_gold_cols_predicted",
            result["per_combination_permutation"]["01"]["0"],
        )
        self.assertIn(
            "channel_confusion_matrix_rows_gold_cols_predicted",
            result["per_combination_permutation"]["01"]["1"],
        )

    def test_permutation_coverage_gate_does_not_require_correct_predictions(self):
        evaluation = {
            "per_combination_permutation": {
                "00": {
                    "0": {"joint_total": 1, "joint_accuracy": 0.0},
                    "1": {"joint_total": 1, "joint_accuracy": 0.0},
                },
            },
        }
        self.assertTrue(_has_both_pair_permutations(evaluation))
        evaluation["per_combination_permutation"]["00"].pop("1")
        self.assertFalse(_has_both_pair_permutations(evaluation))
        evaluation["per_combination_permutation"]["00"]["1"] = {"joint_total": 0}
        self.assertFalse(_has_both_pair_permutations(evaluation))

    def test_generate_returns_prompt_plus_two_tokens_and_slice_excludes_prompt(self):
        model = tiny_model()
        prompt = torch.tensor([PROMPT, PROMPT], dtype=torch.long)
        context_ids = torch.tensor([
            [VALUE_CONTEXT_IDS[0], VALUE_CONTEXT_IDS[1]],
            [VALUE_CONTEXT_IDS[1], VALUE_CONTEXT_IDS[0]],
        ], dtype=torch.long)
        context_types = torch.tensor([
            [TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID],
            [EVIDENCE_RECORD_CHANNEL_ID, TASK_RECORD_CHANNEL_ID],
        ], dtype=torch.long)
        generated = model.generate(
            prompt, max_new_tokens=2,
            context_input_ids=context_ids, context_type_ids=context_types,
        )
        self.assertEqual(generated.shape, (2, len(PROMPT) + 2))
        self.assertTrue(torch.equal(generated[:, :len(PROMPT)], prompt))
        self.assertEqual(slice_generated_tokens(generated, len(PROMPT)).shape, (2, 2))

    def test_joint_exact_match_uses_shared_ids_in_both_positions(self):
        good = score_generated_sequence([OUTPUT_VALUE_IDS[1], OUTPUT_VALUE_IDS[0]], 1, 0)
        self.assertTrue(good["first_correct"])
        self.assertTrue(good["second_correct"])
        self.assertTrue(good["joint_correct"])
        wrong_second = score_generated_sequence(
            [OUTPUT_VALUE_IDS[1], OUTPUT_VALUE_IDS[1]], 1, 0,
        )
        self.assertTrue(wrong_second["first_correct"])
        self.assertFalse(wrong_second["second_correct"])
        self.assertFalse(wrong_second["joint_correct"])

    def test_invalid_tokens_and_wrong_length_are_not_counted_as_correct(self):
        invalid = score_generated_sequence([OUTPUT_VALUE_IDS[0], 63], 0, 0)
        self.assertTrue(invalid["first_correct"])
        self.assertFalse(invalid["second_valid"])
        self.assertFalse(invalid["joint_correct"])
        short = score_generated_sequence([OUTPUT_VALUE_IDS[0]], 0, 0)
        self.assertFalse(short["length_ok"])
        self.assertFalse(short["joint_correct"])

    def test_tensor_fingerprint_does_not_require_numpy(self):
        value = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(tensor_fingerprint(value), tensor_fingerprint(value.clone()))
        self.assertNotEqual(tensor_fingerprint(value), tensor_fingerprint(value + 1))


if __name__ == "__main__":
    unittest.main()
