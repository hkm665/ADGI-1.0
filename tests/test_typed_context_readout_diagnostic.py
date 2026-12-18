import unittest

import torch

from scripts.context_heldout_composition_experiment import HELDOUT_BY_SEED as BASELINE_HELDOUT_BY_SEED
from scripts.typed_context_readout_diagnostic import (
    COMBINATIONS, FACTOR_VALUES, HELDOUT_BY_SEED, OUTPUT_IDS,
    FactorizedTypedReadout, ReadoutConfig, copy_oracle, decode_records,
    encode_records, make_records, split_for_seed, evaluate_pairs,
)


class TypedContextReadoutDiagnosticTests(unittest.TestCase):
    def test_copy_oracle_covers_all_sixteen_pairs_and_both_orders(self):
        for pair in COMBINATIONS:
            expected = [OUTPUT_IDS[pair[0]], OUTPUT_IDS[pair[1]]]
            for permutation in (0, 1):
                records = encode_records(*pair, permutation)
                self.assertEqual(copy_oracle(records), expected)
                self.assertEqual(decode_records(records), pair)

    def test_copy_oracle_rejects_missing_duplicate_or_unknown_types(self):
        with self.assertRaises(ValueError):
            decode_records([(40, 0)])
        with self.assertRaises(ValueError):
            decode_records([(40, 0), (41, 0)])
        with self.assertRaises(ValueError):
            decode_records([(40, 0), (41, 7)])
        with self.assertRaises(ValueError):
            decode_records([(99, 0), (41, 1)])

    def test_record_value_and_type_move_as_an_indivisible_pair(self):
        original = encode_records(0, 3, 0)
        swapped = encode_records(0, 3, 1)
        self.assertEqual(swapped, list(reversed(original)))
        self.assertEqual(decode_records(original), decode_records(swapped))
        value_only = [(original[1][0], original[0][1]), (original[0][0], original[1][1])]
        self.assertNotEqual(decode_records(value_only), (0, 3))

    def test_all_seed_splits_are_perfect_matchings_with_three_training_partners(self):
        covered = set()
        for heldout in HELDOUT_BY_SEED:
            train, test = split_for_seed(heldout)
            self.assertEqual(len(train), 12)
            self.assertEqual(len(test), 4)
            self.assertTrue(set(train).isdisjoint(test))
            for value in FACTOR_VALUES:
                self.assertEqual(len({h for c, h in train if c == value}), 3)
                self.assertEqual(len({c for c, h in train if h == value}), 3)
            covered.update(test)
        self.assertEqual(covered, set(COMBINATIONS))

    def test_matching_schedule_is_unique_and_exactly_matches_baseline(self):
        self.assertEqual(len({frozenset(m) for m in HELDOUT_BY_SEED}), len(HELDOUT_BY_SEED))
        self.assertEqual(HELDOUT_BY_SEED, BASELINE_HELDOUT_BY_SEED)

    def test_neural_readout_generation_is_permutation_invariant(self):
        torch.manual_seed(7)
        model = FactorizedTypedReadout(ReadoutConfig(d_model=16, n_heads=4))
        model.eval()
        records0 = make_records([(0, 3)], [0])
        records1 = make_records([(0, 3)], [1])
        with torch.no_grad():
            logits0 = model(records0)["logits"]
            logits1 = model(records1)["logits"]
            out0 = model.generate(records0)
            out1 = model.generate(records1)
        self.assertTrue(torch.allclose(logits0, logits1, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.equal(out0, out1))
        self.assertEqual(out0.shape, (1, 2))

    def test_teacher_forced_and_incremental_second_step_logits_match(self):
        torch.manual_seed(17)
        model = FactorizedTypedReadout(ReadoutConfig(d_model=16, n_heads=4))
        model.eval()
        records = make_records([(0, 3), (2, 1)], [0, 1])
        targets = torch.tensor([[0, 3], [2, 1]], dtype=torch.long)
        with torch.no_grad():
            memory = model.encode(records)
            first_logits = model.step_logits(memory, 0)
            first_generated = first_logits.argmax(dim=-1)
            second_incremental = model.step_logits(memory, 1, first_generated)
            second_teacher_forced = model.step_logits(memory, 1, targets[:, 0])
            teacher_forced_logits = model(records, targets)["logits"]
            inference_logits = model(records)["logits"]
        self.assertTrue(torch.allclose(
            teacher_forced_logits[:, 0], first_logits, atol=1e-7, rtol=1e-6,
        ))
        self.assertTrue(torch.allclose(
            teacher_forced_logits[:, 1], second_teacher_forced, atol=1e-7, rtol=1e-6,
        ))
        self.assertTrue(torch.allclose(
            inference_logits[:, 1], second_incremental, atol=1e-7, rtol=1e-6,
        ))
        self.assertTrue(torch.equal(model.generate(records), inference_logits.argmax(dim=-1)))

    def test_shared_four_value_inventory_and_gradient_flow(self):
        torch.manual_seed(9)
        model = FactorizedTypedReadout(ReadoutConfig(d_model=16, n_heads=4))
        records = make_records([(0, 3), (2, 1)], [0, 1])
        targets = torch.tensor([[0, 3], [2, 1]], dtype=torch.long)
        output = model(records, targets)
        self.assertEqual(output["logits"].shape, (2, 2, 4))
        self.assertTrue(torch.isfinite(output["loss"]))
        output["loss"].backward()
        self.assertIsNotNone(model.query.grad)
        self.assertGreater(torch.count_nonzero(model.type_embedding.weight.grad).item(), 0)
        self.assertGreater(torch.count_nonzero(model.value_embedding.weight.grad).item(), 0)
        self.assertGreater(torch.count_nonzero(model.output.weight.grad).item(), 0)

    def test_heldout_evaluator_calls_both_orders_for_every_pair(self):
        torch.manual_seed(11)
        model = FactorizedTypedReadout(ReadoutConfig(d_model=16, n_heads=4))
        rows = evaluate_pairs(model, ((0, 0), (1, 2), (3, 3), (2, 1)))
        self.assertEqual(len(rows), 8)
        self.assertEqual({r["permutation"] for r in rows}, {0, 1})
        self.assertTrue(all(len(r["predicted_class_indices"]) == 2 for r in rows))
        self.assertTrue(all(len(r["predicted_token_ids"]) == 2 for r in rows))
        self.assertTrue(all(r["predicted_token_ids"] == [
            OUTPUT_IDS[index] for index in r["predicted_class_indices"]
        ] for r in rows))
        self.assertTrue(all("second_correct_given_gold_first" in r for r in rows))
        self.assertTrue(all("second_correct_given_predicted_first" in r for r in rows))


if __name__ == "__main__":
    unittest.main()
