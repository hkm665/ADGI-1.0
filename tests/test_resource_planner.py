import unittest

from adgi.resource_planner import (
    HardwareBudget,
    ResourcePlannerError,
    WorkloadMemoryEstimate,
    plan_resource_usage,
)


GIB = 1024 ** 3


def hardware(gib, *, free_fraction=0.95, reserve_fraction=0.10):
    total = gib * GIB
    return HardwareBudget(
        backend="cuda",
        device_count=1,
        total_vram_bytes=total,
        free_vram_bytes=int(total * free_fraction),
        host_total_bytes=32 * GIB,
        host_available_bytes=24 * GIB,
        vram_reserve_fraction=reserve_fraction,
        host_reserve_fraction=0.10,
    )


def workload(**overrides):
    values = dict(
        workload_type="full_pretraining",
        parameter_bytes=GIB,
        gradient_bytes=GIB // 2,
        optimizer_state_bytes=GIB // 2,
        activation_bytes_per_sequence=GIB // 4,
        active_window_tokens=4096,
        requested_micro_batch=8,
        requested_gradient_accumulation_steps=2,
        kv_cache_bytes_per_token_per_sequence=4096,
        workspace_bytes=GIB // 4,
        fragmentation_allowance_bytes=GIB // 4,
        activation_checkpointing_enabled=False,
        allow_activation_checkpointing=True,
        activation_checkpointed_bytes_per_sequence=GIB // 10,
        target_tokens_per_update=32768,
        precision_policy="fp32",
    )
    values.update(overrides)
    return WorkloadMemoryEstimate(**values)


class ResourcePlannerTests(unittest.TestCase):
    def test_synthetic_vram_tiers_scale_microbatch_without_hardcoded_tier_branches(self):
        tiers = (4, 8, 12, 16, 24, 32, 48, 80)
        plans = [plan_resource_usage(hardware(tier), workload()) for tier in tiers]
        self.assertTrue(all(plan.feasible for plan in plans))
        micro_batches = [plan.micro_batch for plan in plans]
        self.assertEqual(micro_batches, sorted(micro_batches))
        self.assertEqual(micro_batches[0], 2)
        self.assertEqual(micro_batches[-1], 8)
        for plan in plans:
            self.assertEqual(
                plan.micro_batch * plan.gradient_accumulation_steps,
                plan.effective_sequences_per_optimizer_step,
            )
            self.assertEqual(plan.precision_policy, "fp32")

    def test_plan_id_is_deterministic_for_identical_inputs(self):
        budget = hardware(16)
        estimate = workload()
        first = plan_resource_usage(budget, estimate)
        second = plan_resource_usage(budget, estimate)
        self.assertEqual(first.plan_id, second.plan_id)

    def test_exact_available_memory_boundary_is_admissible(self):
        estimate = workload(
            requested_micro_batch=1,
            requested_gradient_accumulation_steps=1,
            allow_activation_checkpointing=False,
        )
        required = (
            estimate.parameter_bytes + estimate.gradient_bytes
            + estimate.optimizer_state_bytes + estimate.activation_bytes_per_sequence
            + estimate.kv_cache_bytes_per_token_per_sequence * estimate.active_window_tokens
            + estimate.workspace_bytes + estimate.workspace_bytes_per_sequence
            + estimate.fragmentation_allowance_bytes
        )
        total = 8 * GIB
        reserve = GIB
        budget = HardwareBudget(
            backend="cuda", device_count=1, total_vram_bytes=total,
            free_vram_bytes=required + reserve, host_total_bytes=8 * GIB,
            host_available_bytes=6 * GIB, vram_reserve_bytes=reserve,
            vram_reserve_fraction=0.0, host_reserve_fraction=0.0,
        )
        plan = plan_resource_usage(budget, estimate)
        self.assertTrue(plan.feasible)
        self.assertEqual(plan.estimated_peak_vram_bytes, plan.available_for_adgi_bytes)

    def test_one_byte_over_budget_fails_closed(self):
        estimate = workload(
            requested_micro_batch=1,
            requested_gradient_accumulation_steps=1,
            allow_activation_checkpointing=False,
        )
        required = (
            estimate.parameter_bytes + estimate.gradient_bytes
            + estimate.optimizer_state_bytes + estimate.activation_bytes_per_sequence
            + estimate.kv_cache_bytes_per_token_per_sequence * estimate.active_window_tokens
            + estimate.workspace_bytes + estimate.workspace_bytes_per_sequence
            + estimate.fragmentation_allowance_bytes
        )
        total = 8 * GIB
        reserve = GIB
        budget = HardwareBudget(
            backend="cuda", device_count=1, total_vram_bytes=total,
            free_vram_bytes=required + reserve - 1, host_total_bytes=8 * GIB,
            host_available_bytes=6 * GIB, vram_reserve_bytes=reserve,
            vram_reserve_fraction=0.0, host_reserve_fraction=0.0,
        )
        plan = plan_resource_usage(budget, estimate)
        self.assertFalse(plan.feasible)
        self.assertIn("minimum estimated peak exceeds available accelerator memory", plan.reasons)

    def test_activation_checkpointing_is_opt_in_and_never_changes_precision(self):
        estimate = workload(
            parameter_bytes=GIB,
            gradient_bytes=GIB // 2,
            optimizer_state_bytes=GIB // 2,
            activation_bytes_per_sequence=GIB,
            activation_checkpointed_bytes_per_sequence=GIB // 10,
            requested_micro_batch=4,
            requested_gradient_accumulation_steps=1,
            workspace_bytes=GIB // 4,
            fragmentation_allowance_bytes=GIB // 4,
            allow_activation_checkpointing=True,
            precision_policy="fp32",
        )
        plan = plan_resource_usage(hardware(4), estimate)
        self.assertTrue(plan.feasible)
        self.assertTrue(plan.activation_checkpointing)
        self.assertEqual(plan.micro_batch, 4)
        self.assertEqual(plan.precision_policy, "fp32")

    def test_offload_categories_are_separate_and_explicit(self):
        estimate = workload(
            parameter_bytes=2 * GIB,
            gradient_bytes=GIB,
            optimizer_state_bytes=GIB,
            parameter_offload_bytes=GIB // 2,
            gradient_offload_bytes=GIB // 4,
            optimizer_state_offload_bytes=GIB // 2,
            host_staging_bytes=GIB // 10,
            max_host_offload_bytes=2 * GIB,
            requested_micro_batch=1,
            requested_gradient_accumulation_steps=1,
            allow_activation_checkpointing=False,
            activation_checkpointed_bytes_per_sequence=None,
            activation_bytes_per_sequence=GIB // 10,
            kv_cache_bytes_per_token_per_sequence=0,
            workspace_bytes=GIB // 10,
            fragmentation_allowance_bytes=GIB // 10,
        )
        plan = plan_resource_usage(hardware(4), estimate)
        self.assertTrue(plan.feasible)
        self.assertEqual(plan.parameter_offload_bytes, GIB // 2)
        self.assertEqual(plan.gradient_offload_bytes, GIB // 4)
        self.assertEqual(plan.optimizer_state_offload_bytes, GIB // 2)
        self.assertEqual(plan.estimated_host_bytes, GIB // 2 + GIB // 4 + GIB // 2 + GIB // 10)

    def test_host_reserve_and_max_offload_limit_are_enforced(self):
        estimate = workload(
            parameter_offload_bytes=GIB,
            max_host_offload_bytes=GIB // 2,
            requested_micro_batch=1,
            requested_gradient_accumulation_steps=1,
        )
        plan = plan_resource_usage(hardware(16), estimate)
        self.assertFalse(plan.feasible)
        self.assertIn("explicit host-offload amount exceeds max_host_offload_bytes", plan.reasons)

    def test_inference_cannot_reserve_training_state(self):
        with self.assertRaisesRegex(ResourcePlannerError, "inference workload"):
            workload(
                workload_type="inference",
                gradient_bytes=1,
                optimizer_state_bytes=0,
            ).validate()

    def test_invalid_budget_and_precision_policy_are_rejected(self):
        with self.assertRaises(ResourcePlannerError):
            HardwareBudget(
                backend="cuda", device_count=1, total_vram_bytes=GIB,
                free_vram_bytes=2 * GIB, host_total_bytes=GIB,
                host_available_bytes=GIB,
            ).validate()
        with self.assertRaises(ResourcePlannerError):
            workload(precision_policy=" ").validate()


if __name__ == "__main__":
    unittest.main()
