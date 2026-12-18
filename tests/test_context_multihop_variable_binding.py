import unittest
import random

import torch

from scripts.context_multihop_variable_binding_experiment import (
    ASSIGN_ID, CONSTANT_IDS, EVAL_DEPTHS, MAX_RECORDS, SEEDS,
    build_model_for_seed, encode_batch, make_program, resolve_program,
    train_seed,
)


class MultiHopVariableBindingTests(unittest.TestCase):
    def test_generated_programs_resolve_exact_reference_depth(self):
        for depth in EVAL_DEPTHS:
            program = make_program(random.Random(100 + depth), depth)
            value, hops = resolve_program(program)
            self.assertEqual(value, program["target"])
            self.assertEqual(hops, depth)
            self.assertEqual(len(program["records"]), MAX_RECORDS)
            self.assertEqual(len({row[0] for row in program["records"]}), MAX_RECORDS)

    def test_distractors_are_disjoint_and_record_order_does_not_change_oracle(self):
        program = make_program(random.Random(77), 4, distractors=True)
        expected = resolve_program(program)
        reversed_program = dict(program)
        shuffled = dict(program)
        shuffled["records"] = list(program["records"])
        random.Random(901).shuffle(shuffled["records"])
        reversed_program = dict(program)
        reversed_program["records"] = list(reversed(shuffled["records"]))
        self.assertEqual(resolve_program(reversed_program), expected)
        self.assertEqual(reversed_program["records"], list(reversed(shuffled["records"])))
        self.assertEqual(expected[0], program["target"])

    def test_encoder_keeps_record_tokens_and_types_aligned(self):
        program = make_program(random.Random(19), 3)
        x, labels, ids, types, mask = encode_batch([program], [0])
        self.assertEqual(x.shape, (1, 5))
        self.assertEqual(labels.shape, (1, 5))
        self.assertEqual(ids.shape, (1, MAX_RECORDS, 3))
        self.assertEqual(types.shape, ids.shape)
        self.assertEqual(mask.shape, ids.shape)
        self.assertTrue(torch.all(types == 2))
        self.assertTrue(torch.all(mask == 1))
        self.assertTrue(torch.all(ids[:, :, 1] == ASSIGN_ID))

    def test_short_fit_updates_native_lcsi_model(self):
        model, evidence = train_seed(SEEDS[0], steps=2)
        self.assertTrue(evidence["initialization_changed"])
        self.assertGreater(evidence["changed_parameter_count"], 0)
        self.assertFalse(model.config.enable_lcsi_role_output_readout)
        program = make_program(random.Random(31), 2)
        _, _, ids, types, mask = encode_batch([program], [0])
        generated = model.generate(
            torch.tensor([[1, 2, program["query_variable"], 3]], dtype=torch.long),
            max_new_tokens=1,
            cognitive_state_input_ids=ids,
            cognitive_state_type_ids=types,
            cognitive_state_attention_mask=mask,
            cognitive_state_mode="cross_attention",
        )
        self.assertEqual(generated.shape, (1, 5))
        self.assertIn(int(generated[0, 4]), range(64))


if __name__ == "__main__":
    unittest.main()
