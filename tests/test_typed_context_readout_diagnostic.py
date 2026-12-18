import unittest

import torch

from scripts.typed_context_readout_diagnostic import (
    FactorizedTypedReadout, ReadoutConfig, PAIRS, VALUE_IDS, OUTPUT_IDS,
    TYPE_TASK, TYPE_EVIDENCE, encode_records, decode_records, copy_oracle,
    make_records, evaluate_seed,
)


class TypedContextReadoutDiagnosticTests(unittest.TestCase):
    def test_copy_oracle_covers_all_combinations_and_record_orders(self):
        for pair in PAIRS:
            expected = [OUTPUT_IDS[pair[0]], OUTPUT_IDS[pair[1]]]
            for permutation in (0, 1):
                records = encode_records(*pair, permutation)
                self.assertEqual(copy_oracle(records), expected)
                self.assertEqual(decode_records(records), pair)

    def test_record_value_and_type_move_as_an_indivisible_pair(self):
        original = encode_records(0, 1, 0)
        swapped = encode_records(0, 1, 1)
        self.assertEqual(swapped, list(reversed(original)))
        self.assertEqual(decode_records(original), decode_records(swapped))
        value_only = [(original[1][0], original[0][1]), (original[0][0], original[1][1])]
        self.assertNotEqual(decode_records(value_only), (0, 1))

    def test_neural_readout_generation_is_permutation_invariant(self):
        torch.manual_seed(7)
        model = FactorizedTypedReadout(ReadoutConfig(d_model=16, n_heads=4))
        model.eval()
        records0 = make_records([(0, 1)], [0])
        records1 = make_records([(0, 1)], [1])
        with torch.no_grad():
            out0 = model.generate(records0)
            out1 = model.generate(records1)
        # Exact equality is expected because attention is over the same two
        # key/value vectors; record order only permutes the memory sequence.
        self.assertTrue(torch.equal(out0, out1))
        self.assertEqual(out0.shape, (1, 2))

    def test_shared_value_inventory_and_distinct_type_inventory(self):
        records = make_records([(0, 1), (1, 0)], [0, 1])
        self.assertEqual(records.shape, (2, 2, 2))
        self.assertEqual(set(records[:, :, 0].flatten().tolist()), {0, 1})
        self.assertEqual(set(records[:, :, 1].flatten().tolist()), {0, 1})
        self.assertEqual(VALUE_IDS, (40, 41))
        self.assertEqual((TYPE_TASK, TYPE_EVIDENCE), (1, 2))

    def test_training_forward_and_autoregressive_generation_shapes(self):
        torch.manual_seed(9)
        model = FactorizedTypedReadout(ReadoutConfig(d_model=16, n_heads=4))
        records = make_records([(0, 1), (1, 0)], [0, 1])
        targets = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        output = model(records, targets)
        self.assertEqual(output["logits"].shape, (2, 2, 2))
        self.assertTrue(torch.isfinite(output["loss"]))
        output["loss"].backward()
        self.assertIsNotNone(model.query.grad)
        self.assertIsNotNone(model.type_embedding.weight.grad)
        generated = model.generate(records)
        self.assertEqual(generated.shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
