import pytest

from adgi.native_resource_planner import (
    ResourceBudget,
    ResourceCandidate,
    select_resource_plan,
    usable_vram_budget,
)


def budget(free=4_000, reserve=500, margin=0.10, transient=100):
    return ResourceBudget(
        total_vram_bytes=free + 1_000,
        free_vram_bytes=free,
        absolute_reserve_bytes=reserve,
        fragmentation_margin=margin,
        transient_workspace_reserve_bytes=transient,
    )


def candidate(name, micro, window, required, precision="fp32"):
    return ResourceCandidate(
        name=name,
        micro_batch_size=micro,
        active_window_tokens=window,
        concurrency=1,
        precision_policy=precision,
        parameter_bytes=required,
        gradient_bytes=0,
        optimizer_state_bytes=0,
        activation_bytes=0,
    )


def test_usable_budget_subtracts_absolute_fragmentation_and_workspace_reserves():
    assert usable_vram_budget(budget()) == 3_000


def test_planner_selects_largest_micro_batch_that_fits():
    plan = select_resource_plan(
        budget(),
        [candidate("small", 1, 512, 2_000), candidate("large", 2, 512, 2_900)],
        requested_precision_policy="fp32",
    )
    assert plan.candidate.name == "large"
    assert plan.estimated_device_bytes <= plan.usable_vram_bytes


def test_planner_is_deterministic():
    candidates = [candidate("a", 1, 512, 1_000), candidate("b", 2, 512, 2_000)]
    assert select_resource_plan(budget(), candidates, requested_precision_policy="fp32") == (
        select_resource_plan(budget(), candidates, requested_precision_policy="fp32")
    )


def test_planner_rejects_when_no_candidate_fits():
    with pytest.raises(MemoryError, match="no candidate fits"):
        select_resource_plan(
            budget(), [candidate("too-large", 1, 512, 3_001)],
            requested_precision_policy="fp32",
        )


def test_planner_never_silently_changes_precision():
    with pytest.raises(ValueError, match="no implicit downgrade"):
        select_resource_plan(
            budget(), [candidate("bf16", 1, 512, 1_000, "bf16")],
            requested_precision_policy="fp32",
        )


def test_offload_categories_are_separately_accounted():
    item = ResourceCandidate(
        name="offloaded", micro_batch_size=1, active_window_tokens=512,
        concurrency=1, precision_policy="fp32",
        parameter_bytes=1_000, gradient_bytes=500, optimizer_state_bytes=1_000,
        activation_bytes=500, parameter_offload_bytes=200,
        gradient_offload_bytes=100, optimizer_state_offload_bytes=400,
    )
    assert item.device_resident_bytes == 2_300


def test_invalid_allocator_accounting_is_rejected():
    with pytest.raises(ValueError, match="cannot exceed"):
        ResourceBudget(8_000, 4_000, 100, allocator_allocated_bytes=2_000,
                       allocator_reserved_bytes=1_000)


@pytest.mark.parametrize("gib", [4, 8, 12, 16, 24, 32, 48, 80])
def test_planner_accepts_synthetic_vram_tiers_without_hardcoded_device_lookup(gib):
    total = gib * 1024**3
    budget_value = ResourceBudget(
        total_vram_bytes=total,
        free_vram_bytes=total,
        absolute_reserve_bytes=total // 20,
        fragmentation_margin=0.10,
    )
    small = candidate("minimum", 1, 512, 1_000)
    plan = select_resource_plan(
        budget_value, [small], requested_precision_policy="fp32"
    )
    assert plan.candidate == small
    assert plan.usable_vram_bytes > 0


def test_planner_rejects_parameter_offload_above_parameter_storage():
    with pytest.raises(ValueError, match="parameter offload"):
        ResourceCandidate(
            name="invalid", micro_batch_size=1, active_window_tokens=512,
            concurrency=1, precision_policy="fp32",
            parameter_bytes=100, gradient_bytes=0, optimizer_state_bytes=0,
            activation_bytes=0, parameter_offload_bytes=101,
        )


def test_planner_rejects_optimizer_offload_above_optimizer_state():
    with pytest.raises(ValueError, match="optimizer-state offload"):
        ResourceCandidate(
            name="invalid", micro_batch_size=1, active_window_tokens=512,
            concurrency=1, precision_policy="fp32",
            parameter_bytes=0, gradient_bytes=0, optimizer_state_bytes=100,
            activation_bytes=0, optimizer_state_offload_bytes=101,
        )


def test_cpu_offload_requires_host_memory_budget():
    item = ResourceCandidate(
        name="cpu-offload", micro_batch_size=1, active_window_tokens=512,
        concurrency=1, precision_policy="fp32", parameter_bytes=1_000,
        gradient_bytes=0, optimizer_state_bytes=0, activation_bytes=0,
        parameter_offload_bytes=500,
    )
    with pytest.raises(ValueError, match="host memory budget is required"):
        select_resource_plan(budget(), [item], requested_precision_policy="fp32")


def test_missing_host_budget_filters_offload_candidate_but_keeps_device_candidate():
    offloaded = ResourceCandidate(
        name="higher-capacity-offload", micro_batch_size=4, active_window_tokens=4096,
        concurrency=1, precision_policy="fp32", parameter_bytes=1_000,
        gradient_bytes=0, optimizer_state_bytes=0, activation_bytes=0,
        parameter_offload_bytes=500,
    )
    device_only = ResourceCandidate(
        name="device-only", micro_batch_size=1, active_window_tokens=512,
        concurrency=1, precision_policy="fp32", parameter_bytes=1_000,
        gradient_bytes=0, optimizer_state_bytes=0, activation_bytes=0,
    )
    plan = select_resource_plan(
        budget(), [offloaded, device_only], requested_precision_policy="fp32"
    )
    assert plan.candidate == device_only
    assert plan.estimated_host_bytes == 0
    assert plan.usable_host_bytes is None


def test_cpu_offload_must_fit_host_free_memory_after_reserve():
    item = ResourceCandidate(
        name="cpu-offload", micro_batch_size=1, active_window_tokens=512,
        concurrency=1, precision_policy="fp32", parameter_bytes=1_000,
        gradient_bytes=0, optimizer_state_bytes=0, activation_bytes=0,
        parameter_offload_bytes=500,
    )
    host_budget = ResourceBudget(
        total_vram_bytes=5_000, free_vram_bytes=4_000, absolute_reserve_bytes=500,
        host_total_bytes=2_000, host_free_bytes=600, host_absolute_reserve_bytes=200,
    )
    with pytest.raises(MemoryError, match="no candidate fits"):
        select_resource_plan(host_budget, [item], requested_precision_policy="fp32")


def test_plan_reports_host_memory_for_offloaded_candidate():
    item = ResourceCandidate(
        name="cpu-offload", micro_batch_size=1, active_window_tokens=512,
        concurrency=1, precision_policy="fp32", parameter_bytes=1_000,
        gradient_bytes=0, optimizer_state_bytes=0, activation_bytes=0,
        parameter_offload_bytes=500,
    )
    host_budget = ResourceBudget(
        total_vram_bytes=5_000, free_vram_bytes=4_000, absolute_reserve_bytes=500,
        host_total_bytes=4_000, host_free_bytes=2_000, host_absolute_reserve_bytes=200,
    )
    plan = select_resource_plan(host_budget, [item], requested_precision_policy="fp32")
    assert plan.estimated_host_bytes == 500
    assert plan.usable_host_bytes == 1_600


def test_negative_host_staging_bytes_are_rejected():
    with pytest.raises(ValueError, match="non-negative integers"):
        ResourceCandidate(
            name="invalid", micro_batch_size=1, active_window_tokens=512,
            concurrency=1, precision_policy="fp32", parameter_bytes=0,
            gradient_bytes=0, optimizer_state_bytes=0, activation_bytes=0,
            host_staging_bytes=-1,
        )



def test_host_fragmentation_margin_is_subtracted():
    value = ResourceBudget(
        total_vram_bytes=8_000, free_vram_bytes=4_000, absolute_reserve_bytes=500,
        host_total_bytes=8_000, host_free_bytes=8_000,
        host_absolute_reserve_bytes=1_000, host_fragmentation_margin=0.125,
    )
    item = ResourceCandidate(
        name="cpu-offload", micro_batch_size=1, active_window_tokens=512,
        concurrency=1, precision_policy="fp32", parameter_bytes=1_000,
        gradient_bytes=0, optimizer_state_bytes=0, activation_bytes=0,
        parameter_offload_bytes=500,
    )
    plan = select_resource_plan(value, [item], requested_precision_policy="fp32")
    assert plan.usable_host_bytes == 6_000


def test_planner_rejects_bool_and_non_integer_memory_values():
    with pytest.raises(ValueError, match="memory byte fields"):
        ResourceBudget(
            total_vram_bytes=8_000, free_vram_bytes=4_000,
            absolute_reserve_bytes=True,
        )


def test_planner_selects_by_effective_token_capacity():
    microbatch_first = ResourceCandidate(
        name="microbatch-first", micro_batch_size=4, active_window_tokens=512,
        concurrency=1, precision_policy="fp32", parameter_bytes=1_000,
        gradient_bytes=0, optimizer_state_bytes=0, activation_bytes=0,
    )
    wider_window = ResourceCandidate(
        name="wider-window", micro_batch_size=2, active_window_tokens=4096,
        concurrency=1, precision_policy="fp32", parameter_bytes=1_000,
        gradient_bytes=0, optimizer_state_bytes=0, activation_bytes=0,
    )
    plan = select_resource_plan(
        budget(), [microbatch_first, wider_window], requested_precision_policy="fp32"
    )
    assert plan.candidate == wider_window


@pytest.mark.parametrize("bad_margin", [float("nan"), float("inf"), -0.1, 1.0])
def test_planner_rejects_invalid_host_fragmentation_margin(bad_margin):
    with pytest.raises(ValueError, match="host_fragmentation_margin"):
        ResourceBudget(
            total_vram_bytes=8_000, free_vram_bytes=4_000,
            absolute_reserve_bytes=500, host_total_bytes=8_000,
            host_free_bytes=4_000, host_fragmentation_margin=bad_margin,
        )


@pytest.mark.parametrize("field", ["fragmentation_margin", "host_fragmentation_margin"])
def test_planner_rejects_boolean_fragmentation_margin(field):
    with pytest.raises(ValueError, match=field):
        ResourceBudget(
            total_vram_bytes=8_000, free_vram_bytes=4_000,
            absolute_reserve_bytes=500, **{field: True},
        )
