import pytest

from adgi.native_resource_planner import (
    ResourceBudget,
    ResourceCandidate,
    select_resource_plan,
    usable_vram_budget,
    usable_host_memory_budget,
)


def budget(free=4_000, reserve=500, margin=0.10, transient=100, host_free=8_000, host_reserve=500):
    return ResourceBudget(
        total_vram_bytes=free + 1_000,
        free_vram_bytes=free,
        absolute_reserve_bytes=reserve,
        fragmentation_margin=margin,
        transient_workspace_reserve_bytes=transient,
        free_host_ram_bytes=host_free,
        host_memory_reserve_bytes=host_reserve,
        host_fragmentation_margin=0.10,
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
        host_staging_bytes=50,
    )
    plan = select_resource_plan(
        budget(), [item], requested_precision_policy="fp32"
    )
    assert item.device_resident_bytes == 2_300
    assert item.host_resident_bytes == 750
    assert plan.estimated_host_bytes == 750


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



def test_planner_rejects_offload_when_host_ram_budget_is_insufficient():
    item = ResourceCandidate(
        name="cpu-offload", micro_batch_size=1, active_window_tokens=512,
        concurrency=1, precision_policy="fp32",
        parameter_bytes=1_000, gradient_bytes=1_000, optimizer_state_bytes=1_000,
        activation_bytes=500, optimizer_state_offload_bytes=900,
    )
    with pytest.raises(MemoryError, match="usable host RAM"):
        select_resource_plan(
            budget(host_free=1_000, host_reserve=500),
            [item],
            requested_precision_policy="fp32",
        )


def test_host_budget_subtracts_reserve_and_fragmentation():
    value = ResourceBudget(
        total_vram_bytes=8_000, free_vram_bytes=4_000, absolute_reserve_bytes=500,
        free_host_ram_bytes=8_000, host_memory_reserve_bytes=1_000,
        host_fragmentation_margin=0.125,
    )
    assert usable_host_memory_budget(value) == 6_000


@pytest.mark.parametrize("bad", [True, -1, 1.5])
def test_resource_budget_rejects_invalid_host_byte_values(bad):
    with pytest.raises(ValueError):
        ResourceBudget(
            total_vram_bytes=8_000, free_vram_bytes=4_000, absolute_reserve_bytes=500,
            free_host_ram_bytes=bad,
        )



def test_planner_prefers_larger_effective_token_capacity_not_microbatch_alone():
    narrow = ResourceCandidate(
        name="larger-microbatch-narrow-window", micro_batch_size=4,
        active_window_tokens=512, concurrency=1, precision_policy="fp32",
        parameter_bytes=1_000, gradient_bytes=0, optimizer_state_bytes=0,
        activation_bytes=0,
    )
    wide = ResourceCandidate(
        name="smaller-microbatch-wide-window", micro_batch_size=2,
        active_window_tokens=4096, concurrency=1, precision_policy="fp32",
        parameter_bytes=1_000, gradient_bytes=0, optimizer_state_bytes=0,
        activation_bytes=0,
    )
    plan = select_resource_plan(
        budget(), [narrow, wide], requested_precision_policy="fp32"
    )
    assert plan.candidate == wide
