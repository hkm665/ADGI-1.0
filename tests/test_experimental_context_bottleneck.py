import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("context bottleneck tests require PyTorch")

from adgi.experimental_context_bottleneck import LearnedContextBottleneck


class LearnedContextBottleneckTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1729)
        self.module = LearnedContextBottleneck(
            d_model=16, num_slots=3, n_heads=4
        )
        self.module.eval()

    def test_compresses_each_row_to_fixed_number_of_slots(self):
        states = torch.randn(2, 11, 16)
        result = self.module(states)
        self.assertEqual(tuple(result.shape), (2, 3, 16))
        self.assertTrue(torch.isfinite(result).all())

    def test_masked_positions_cannot_change_compressed_memory(self):
        states = torch.randn(2, 7, 16)
        mask = torch.tensor([
            [True, True, True, False, False, False, False],
            [True, True, False, False, False, False, False],
        ])
        changed = states.clone()
        changed[~mask] = torch.randn_like(changed[~mask]) * 1000
        with torch.no_grad():
            first = self.module(states, valid_mask=mask)
            second = self.module(changed, valid_mask=mask)
        self.assertTrue(torch.allclose(first, second, atol=1e-6, rtol=1e-6))

    def test_batch_rows_are_independent(self):
        states = torch.randn(2, 6, 16)
        changed = states.clone()
        changed[1] = torch.randn_like(changed[1]) * 100
        with torch.no_grad():
            first = self.module(states)
            second = self.module(changed)
        self.assertTrue(torch.allclose(first[0], second[0], atol=1e-6, rtol=1e-6))
        self.assertFalse(torch.allclose(first[1], second[1]))

    def test_gradients_reach_context_and_compressor_parameters(self):
        states = torch.randn(2, 8, 16, requires_grad=True)
        memory = self.module(states)
        memory.square().mean().backward()
        self.assertIsNotNone(states.grad)
        self.assertGreater(states.grad.abs().sum().item(), 0.0)
        for name, parameter in self.module.named_parameters():
            if name.startswith("memory_update_gate."):
                # This update-only gate is intentionally inactive in one-shot forward.
                self.assertIsNone(parameter.grad)
                continue
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_strict_state_dict_roundtrip(self):
        states = torch.randn(2, 5, 16)
        first = self.module(states)
        restored = LearnedContextBottleneck(d_model=16, num_slots=3, n_heads=4)
        restored.load_state_dict(self.module.state_dict(), strict=True)
        restored.eval()
        second = restored(states)
        self.assertTrue(torch.equal(first, second))

    def test_recursive_updates_keep_a_fixed_memory_shape(self):
        memory = torch.randn(2, 3, 16)
        with torch.no_grad():
            for _ in range(4):
                new_context = torch.randn(2, 5, 16)
                memory = self.module.update_memory(memory, new_context)
                self.assertEqual(tuple(memory.shape), (2, 3, 16))
                self.assertTrue(torch.isfinite(memory).all())

    def test_recursive_update_respects_new_context_mask(self):
        memory = torch.randn(1, 3, 16)
        new_context = torch.randn(1, 4, 16)
        changed = new_context.clone()
        mask = torch.tensor([[True, True, False, False]])
        changed[:, 2:] = torch.randn_like(changed[:, 2:]) * 1000
        with torch.no_grad():
            first = self.module.update_memory(memory, new_context, valid_mask=mask)
            second = self.module.update_memory(memory, changed, valid_mask=mask)
        self.assertTrue(torch.allclose(first, second, atol=1e-6, rtol=1e-6))

    def test_recursive_update_keeps_batch_rows_independent(self):
        memory = torch.randn(2, 3, 16)
        context = torch.randn(2, 4, 16)
        changed = context.clone()
        changed[1] = torch.randn_like(changed[1]) * 100
        with torch.no_grad():
            first = self.module.update_memory(memory, context)
            second = self.module.update_memory(memory, changed)
        self.assertTrue(torch.allclose(first[0], second[0], atol=1e-6, rtol=1e-6))
        self.assertFalse(torch.allclose(first[1], second[1]))

    def test_recursive_update_gradients_reach_old_and_new_state(self):
        memory = torch.randn(2, 3, 16, requires_grad=True)
        context = torch.randn(2, 4, 16, requires_grad=True)
        updated = self.module.update_memory(memory, context)
        updated.square().mean().backward()
        self.assertIsNotNone(memory.grad)
        self.assertGreater(memory.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(context.grad)
        self.assertGreater(context.grad.abs().sum().item(), 0.0)

    def test_memory_conditioned_query_mode_uses_prior_memory_as_slot_queries(self):
        memory = torch.randn(2, 3, 16)
        context = torch.randn(2, 4, 16)
        with torch.no_grad():
            static = self.module.update_memory(memory, context, query_mode="static")
            conditioned = self.module.update_memory(
                memory, context, query_mode="memory_conditioned"
            )
        self.assertEqual(tuple(conditioned.shape), (2, 3, 16))
        self.assertTrue(torch.isfinite(conditioned).all())
        self.assertFalse(torch.allclose(static, conditioned))

    def test_memory_conditioned_query_mode_preserves_gradient_to_query_state(self):
        memory = torch.randn(1, 3, 16, requires_grad=True)
        context = torch.randn(1, 4, 16, requires_grad=True)
        updated = self.module.update_memory(
            memory, context, query_mode="memory_conditioned"
        )
        updated.square().mean().backward()
        self.assertIsNotNone(memory.grad)
        self.assertGreater(memory.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(context.grad)
        self.assertGreater(context.grad.abs().sum().item(), 0.0)

    def test_memory_gated_update_blends_old_and_candidate_memory(self):
        memory = torch.randn(2, 3, 16)
        context = torch.randn(2, 4, 16)
        with torch.no_grad():
            candidate = self.module.update_memory(
                memory, context, query_mode="memory_conditioned"
            )
            gated = self.module.update_memory(
                memory, context, query_mode="memory_gated"
            )
        self.assertEqual(tuple(gated.shape), (2, 3, 16))
        self.assertTrue(torch.isfinite(gated).all())
        self.assertFalse(torch.allclose(candidate, gated))

    def test_memory_gated_update_trains_gate_and_both_memory_sources(self):
        memory = torch.randn(1, 3, 16, requires_grad=True)
        context = torch.randn(1, 4, 16, requires_grad=True)
        updated = self.module.update_memory(
            memory, context, query_mode="memory_gated"
        )
        updated.square().mean().backward()
        self.assertIsNotNone(memory.grad)
        self.assertGreater(memory.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(context.grad)
        self.assertGreater(context.grad.abs().sum().item(), 0.0)
        for parameter in self.module.memory_update_gate.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0.0)

    def test_update_modes_have_identical_parameter_counts(self):
        # Modes are runtime choices on one module; the gate exists in every
        # instance, avoiding a parameter-count confound in architecture studies.
        other = LearnedContextBottleneck(d_model=16, num_slots=3, n_heads=4)
        self.assertEqual(
            sum(p.numel() for p in self.module.parameters()),
            sum(p.numel() for p in other.parameters()),
        )

    def test_update_modes_expose_different_active_parameter_sets(self):
        memory = torch.randn(1, 3, 16)
        context = torch.randn(1, 4, 16)
        expected = {
            "static": (True, False),
            "memory_conditioned": (False, False),
            "memory_gated": (False, True),
        }
        for mode, (uses_slot_queries, uses_gate) in expected.items():
            self.module.zero_grad(set_to_none=True)
            updated = self.module.update_memory(memory, context, query_mode=mode)
            updated.square().mean().backward()
            self.assertEqual(self.module.slot_queries.grad is not None, uses_slot_queries)
            gate_has_grad = any(
                parameter.grad is not None
                for parameter in self.module.memory_update_gate.parameters()
            )
            self.assertEqual(gate_has_grad, uses_gate)

    def test_recursive_update_rejects_unknown_query_mode(self):
        memory = torch.randn(1, 3, 16)
        context = torch.randn(1, 4, 16)
        with self.assertRaisesRegex(ValueError, "query_mode"):
            self.module.update_memory(memory, context, query_mode="future-aware")

    def test_recursive_update_rejects_incompatible_state(self):
        memory = torch.randn(2, 4, 16)
        context = torch.randn(2, 4, 16)
        with self.assertRaisesRegex(ValueError, "slot count"):
            self.module.update_memory(memory, context)
        with self.assertRaisesRegex(ValueError, "batch sizes"):
            self.module.update_memory(torch.randn(1, 3, 16), context)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.module.update_memory(memory[:, :3], torch.empty(2, 0, 16))

    def test_rejects_invalid_masks_and_empty_context_rows(self):
        states = torch.randn(2, 5, 16)
        with self.assertRaisesRegex(TypeError, "boolean tensor"):
            self.module(states, valid_mask=torch.ones(2, 5))
        with self.assertRaisesRegex(ValueError, "shape"):
            self.module(states, valid_mask=torch.ones(2, 4, dtype=torch.bool))
        empty = torch.tensor([
            [True, True, False, False, False],
            [False, False, False, False, False],
        ])
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.module(states, valid_mask=empty)

    def test_rejects_invalid_dimensions(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            LearnedContextBottleneck(d_model=15, num_slots=3, n_heads=4)
        with self.assertRaisesRegex(ValueError, "d_model"):
            LearnedContextBottleneck(d_model=0, num_slots=3, n_heads=1)


if __name__ == "__main__":
    unittest.main()
