import random
import unittest

import torch
from torch import nn

from scripts.context_multihop_variable_binding_experiment import (
    SEEDS, make_program,
)
from scripts.context_recurrent_depth_variable_binding import (
    build_recurrent_model, counterfactual_program, rename_program,
)
from scripts.context_lcsi_slot_role_ablation import (
    acceptance_exit_code, encode_slot_records, make_schedule, predict_pairs, provenance, train_arm, module_digest,
)


class LCSISlotRoleAblationTests(unittest.TestCase):
    def test_parameter_digest_supports_zero_dimensional_scalar_parameters(self):
        class ScalarModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = nn.Parameter(torch.tensor(1.25))
        self.assertEqual(len(module_digest(ScalarModule())), 64)

    def test_scientific_gate_exit_code_fails_closed(self):
        self.assertEqual(acceptance_exit_code({"failed_acceptance_gates": []}), 0)
        self.assertEqual(
            acceptance_exit_code({"failed_acceptance_gates": ["candidate_min_accuracy"]}),
            1,
        )
        with self.assertRaises(ValueError):
            acceptance_exit_code({"acceptance_gates": {"all_pass": False}})

    def test_artifact_provenance_contains_exact_source_hashes(self):
        details = provenance()
        for key in ("source_sha256", "recurrent_model_script_sha256", "base_generator_sha256"):
            self.assertEqual(len(details[key]), 64)
            self.assertTrue(all(char in "0123456789abcdef" for char in details[key]))

    def setUp(self):
        torch.manual_seed(123)
        self.model = build_recurrent_model(SEEDS[0], 1)
        torch.manual_seed(2027)
        self.slots = nn.Embedding(3, self.model.config.d_model)
        nn.init.normal_(self.slots.weight, mean=0.0, std=0.02)
        self.ids = torch.tensor([[[10, 6, 30], [11, 6, 31]]], dtype=torch.long)
        self.types = torch.full_like(self.ids, 2)
        self.mask = torch.ones_like(self.ids)

    def test_disabled_slot_adapter_exactly_matches_native_encoder(self):
        expected = self.model.encode_cognitive_state_records(
            self.ids, self.types, self.mask,
        )
        actual = encode_slot_records(
            self.model, self.slots, self.ids, self.types, self.mask,
            enabled=False,
        )
        self.assertTrue(torch.allclose(actual[0], expected[0], atol=1e-7, rtol=1e-6))
        self.assertTrue(torch.equal(actual[1], expected[1]))

    def test_enabled_slot_roles_change_record_vectors(self):
        native = self.model.encode_cognitive_state_records(
            self.ids, self.types, self.mask,
        )
        role_aware = encode_slot_records(
            self.model, self.slots, self.ids, self.types, self.mask,
            enabled=True,
        )
        self.assertFalse(torch.allclose(native[0], role_aware[0]))

    def test_schedule_is_reproducible_and_hashes_post_shuffle_records(self):
        first, first_sha = make_schedule(1729, steps=2)
        second, second_sha = make_schedule(1729, steps=2)
        self.assertEqual(first_sha, second_sha)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)

    def test_control_and_candidate_have_identical_initialization_and_parameters(self):
        schedule, _ = make_schedule(1729, steps=4)
        _, control = train_arm(1729, schedule, enabled=False)
        _, candidate = train_arm(1729, schedule, enabled=True)
        self.assertEqual(
            control["initial_parameter_sha256"],
            candidate["initial_parameter_sha256"],
        )
        self.assertEqual(
            control["unique_parameter_count"],
            candidate["unique_parameter_count"],
        )
        self.assertFalse(control["slot_embedding_changed"])
        self.assertTrue(candidate["slot_embedding_changed"])
        self.assertFalse(control["slot_embedding_gradient_nonzero_seen"])
        self.assertTrue(candidate["slot_embedding_gradient_nonzero_seen"])

    def test_original_renamed_and_counterfactual_share_permutation_schedule(self):
        program = make_program(random.Random(81), 4)
        renamed = rename_program(program, random.Random(901))
        changed = counterfactual_program(program)
        result = []
        for enabled in (False, True):
            model = build_recurrent_model(SEEDS[0], 1)
            torch.manual_seed(2027)
            slots = nn.Embedding(3, model.config.d_model)
            nn.init.normal_(slots.weight, mean=0.0, std=0.02)
            result.append([
                predict_pairs(model, slots, [item], seed=12345, enabled=enabled)
                for item in (program, renamed, changed)
            ])
        for arm in result:
            self.assertEqual(
                arm[0]["permutation_sha256"],
                arm[1]["permutation_sha256"],
            )
            self.assertEqual(
                arm[0]["permutation_sha256"],
                arm[2]["permutation_sha256"],
            )


if __name__ == "__main__":
    unittest.main()
