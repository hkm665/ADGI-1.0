import random
import unittest

import torch

from scripts.context_multihop_variable_binding_experiment import (
    CONSTANT_IDS, EVAL_DEPTHS, SEEDS, make_program, resolve_program,
)
from scripts.context_recurrent_depth_variable_binding import (
    build_recurrent_model, counterfactual_program, rename_program,
    github_provenance, predict_pairs, train_seed, all_training_arms_updated,
)


class RecurrentDepthVariableBindingTests(unittest.TestCase):
    def test_all_seed_depth_arms_must_update_parameters(self):
        passed = [
            {"training": {"initialization_changed": True, "changed_parameter_count": 3}}
            for _ in range(20)
        ]
        failed_update = list(passed)
        failed_update[7] = {
            "training": {"initialization_changed": False, "changed_parameter_count": 0}
        }
        self.assertTrue(all_training_arms_updated(passed))
        self.assertFalse(all_training_arms_updated(failed_update))
        self.assertFalse(all_training_arms_updated(passed[:19]))


    def test_artifact_provenance_contains_exact_source_hashes(self):
        provenance = github_provenance()
        self.assertEqual(len(provenance["source_sha256"]), 64)
        self.assertEqual(len(provenance["base_generator_sha256"]), 64)
        self.assertTrue(all(c in "0123456789abcdef" for c in provenance["source_sha256"]))
        self.assertTrue(all(c in "0123456789abcdef" for c in provenance["base_generator_sha256"]))

    def test_recurrent_depth_reuses_one_block_and_constant_parameter_count(self):
        counts = []
        for depth in (1, 2, 4, 8):
            model = build_recurrent_model(1729, depth)
            self.assertEqual(len(model.layers), depth)
            self.assertTrue(all(layer is model.layers[0] for layer in model.layers))
            counts.append(sum(parameter.numel() for parameter in model.parameters()))
        self.assertEqual(len(set(counts)), 1)

    def test_initial_parameters_match_across_recurrent_depths(self):
        shallow = build_recurrent_model(2718, 1)
        deep = build_recurrent_model(2718, 8)
        shallow_parameters = dict(shallow.named_parameters())
        deep_parameters = dict(deep.named_parameters())
        self.assertEqual(shallow_parameters.keys(), deep_parameters.keys())
        for name in shallow_parameters:
            self.assertTrue(
                torch.equal(shallow_parameters[name], deep_parameters[name]),
                msg=f"initial parameter differs across recurrent depths: {name}",
            )
        self.assertEqual(shallow.config.n_layers, 1)
        self.assertEqual(deep.config.n_layers, 8)

    def test_variable_bijection_preserves_oracle_answer(self):
        for depth in EVAL_DEPTHS:
            program = make_program(random.Random(300 + depth), depth)
            renamed = rename_program(program, random.Random(700 + depth))
            self.assertEqual(resolve_program(renamed), resolve_program(program))
            self.assertEqual(renamed["target"], program["target"])
            self.assertIn(renamed["query_variable"], range(10, 22))

    def test_terminal_counterfactual_changes_only_target_constant(self):
        program = make_program(random.Random(99), 5)
        changed = counterfactual_program(program)
        self.assertNotEqual(changed["target"], program["target"])
        self.assertEqual(changed["query_variable"], program["query_variable"])
        self.assertEqual(changed["depth"], program["depth"])
        self.assertEqual(
            [row[0] for row in changed["records"]],
            [row[0] for row in program["records"]],
        )
        self.assertEqual(resolve_program(changed)[0], changed["target"])
        self.assertEqual(resolve_program(changed)[1], program["depth"])

    def test_terminal_counterfactual_rotates_all_constant_classes_without_bias(self):
        for index, constant in enumerate(CONSTANT_IDS):
            program = make_program(random.Random(150 + index), 4)
            terminal = program["path"][-1]
            program["records"] = [
                (left, op, constant if left == terminal else right)
                for left, op, right in program["records"]
            ]
            program["target"] = constant
            changed = counterfactual_program(program)
            expected = CONSTANT_IDS[(index + 1) % len(CONSTANT_IDS)]
            self.assertEqual(changed["target"], expected)
            self.assertEqual(resolve_program(changed)[0], expected)

    def test_training_schedule_is_paired_across_recurrent_depths(self):
        _, shallow = train_seed(SEEDS[0], 1, steps=1)
        _, deep = train_seed(SEEDS[0], 4, steps=1)
        self.assertEqual(
            shallow["training_batch_schedule_sha256"],
            deep["training_batch_schedule_sha256"],
        )

    def test_counterfactual_conditions_share_exact_record_permutation_schedule(self):
        program = make_program(random.Random(81), 4)
        renamed = rename_program(program, random.Random(901))
        changed = counterfactual_program(program)
        model = build_recurrent_model(SEEDS[0], 1)
        original_result = predict_pairs(model, [program], seed=12345)
        renamed_result = predict_pairs(model, [renamed], seed=12345)
        changed_result = predict_pairs(model, [changed], seed=12345)
        self.assertEqual(
            original_result["record_order_schedule_sha256"],
            renamed_result["record_order_schedule_sha256"],
        )
        self.assertEqual(
            original_result["record_order_schedule_sha256"],
            changed_result["record_order_schedule_sha256"],
        )

    def test_short_recurrent_fit_and_generation(self):
        model, evidence = train_seed(SEEDS[0], 2, steps=2)
        self.assertTrue(evidence["initialization_changed"])
        self.assertEqual(evidence["unique_parameter_count"], sum(
            parameter.numel() for parameter in model.parameters()
        ))
        self.assertTrue(all(layer is model.layers[0] for layer in model.layers))
        prompt = torch.tensor([[1, 2, 10, 3]], dtype=torch.long)
        records = torch.tensor([[[10, 6, 30], [11, 6, 31]]], dtype=torch.long)
        types = torch.full_like(records, 2)
        mask = torch.ones_like(records)
        generated = model.generate(
            prompt, max_new_tokens=2,
            cognitive_state_input_ids=records,
            cognitive_state_type_ids=types,
            cognitive_state_attention_mask=mask,
            cognitive_state_mode="cross_attention",
        )
        self.assertEqual(generated.shape, (1, 6))
        self.assertTrue(torch.equal(generated[:, :4], prompt))
        self.assertIn(int(generated[0, 4]), range(64))
        self.assertIn(int(generated[0, 5]), range(64))

        # Independently execute prefill plus one cached decode step. This
        # specifically verifies that tied ModuleList entries keep distinct
        # per-layer KV-cache slots despite sharing the same block parameters.
        model.eval()
        with torch.no_grad():
            state_vectors, state_mask = model.encode_cognitive_state_records(
                records, types, mask,
            )
            prefill = model(
                prompt, use_cache=True,
                cognitive_state_vectors=state_vectors,
                cognitive_state_mask=state_mask,
                cognitive_state_mode="cross_attention",
            )
            self.assertEqual(len(prefill["past_key_values"]), 2)
            self.assertTrue(all(cache[0].shape[2] == 4 for cache in prefill["past_key_values"]))
            first = prefill["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
            cache_mask = torch.ones((1, 5), dtype=torch.long)
            incremental = model(
                first, past_key_values=prefill["past_key_values"],
                attention_mask=cache_mask, use_cache=True,
                cognitive_state_vectors=state_vectors,
                cognitive_state_mask=state_mask,
                cognitive_state_mode="cross_attention",
            )
            second = incremental["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
            manual = torch.cat((prompt, first, second), dim=1)
        self.assertTrue(torch.equal(generated, manual))


if __name__ == "__main__":
    unittest.main()
