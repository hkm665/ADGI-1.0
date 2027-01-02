"""Runtime GPU dimension-window autotuning and memory-safe chunk planning.

This module chooses an execution width; it never changes the model's logical
representation width. Benchmark callbacks must replay an equivalent,
side-effect-free training step (or restore model/optimizer/RNG state per trial).
"""
from __future__ import annotations

from dataclasses import dataclass
import statistics
import time
from typing import Callable, Iterable, Optional, Sequence


@dataclass(frozen=True)
class CandidateMeasurement:
    parallel_windows: int
    median_seconds: float
    windows_per_second: float
    peak_allocated_bytes: Optional[int]
    peak_reserved_bytes: Optional[int]
    feasible: bool
    error: Optional[str] = None


@dataclass(frozen=True)
class DimensionExecutionPlan:
    logical_windows: int
    largest_tested_feasible_parallel_windows: int
    selected_parallel_windows: int
    chunks: int
    estimated_windows_per_second: float
    memory_budget_bytes: Optional[int]
    measurements: tuple[CandidateMeasurement, ...]

    def iter_slices(self) -> Iterable[slice]:
        """Yield contiguous logical-window slices; no optimizer step is implied."""
        for start in range(0, self.logical_windows, self.selected_parallel_windows):
            yield slice(start, min(start + self.selected_parallel_windows, self.logical_windows))


def _cuda_memory_snapshot(device) -> tuple[Optional[int], Optional[int], Optional[int]]:
    try:
        import torch
    except ImportError:
        return None, None, None
    if not torch.cuda.is_available() or str(device) == "cpu":
        return None, None, None
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return int(free_bytes), int(total_bytes), int(torch.cuda.max_memory_allocated(device))


def _synchronize(device) -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available() and str(device) != "cpu":
        torch.cuda.synchronize(device)


def autotune_dimension_windows(
    logical_windows: int,
    run_trial: Callable[[int], None],
    *,
    candidates: Optional[Sequence[int]] = None,
    device="cuda",
    warmup: int = 2,
    repeats: int = 5,
    reserve_fraction: float = 0.15,
    minimum_free_bytes: int = 256 * 1024 * 1024,
    work_windows_per_trial: Optional[int] = None,
) -> DimensionExecutionPlan:
    """Profile candidate parallel widths and select max measured throughput.

    run_trial(k) must execute a representative workload for candidate width k
    and restore all mutated state between trials. By default, throughput counts
    k windows per trial. Set work_windows_per_trial when every candidate runs
    the same fixed-size logical workload (for example, one full model step).
    CUDA OOM marks a candidate infeasible; other exceptions are propagated.
    """
    if not isinstance(logical_windows, int) or logical_windows <= 0:
        raise ValueError("logical_windows must be a positive integer")
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats positive")
    if not 0.0 <= reserve_fraction < 1.0:
        raise ValueError("reserve_fraction must be in [0, 1)")
    if candidates is None:
        candidates = tuple(sorted({1, 2, 4, 8, 16, 32, logical_windows}))
    if work_windows_per_trial is not None and (
        isinstance(work_windows_per_trial, bool)
        or not isinstance(work_windows_per_trial, int)
        or work_windows_per_trial <= 0
    ):
        raise ValueError("work_windows_per_trial must be a positive integer when supplied")
    measured_work = logical_windows if work_windows_per_trial is None else work_windows_per_trial
    normalized = sorted({int(k) for k in candidates if 0 < int(k) <= logical_windows})
    if not normalized:
        raise ValueError("at least one candidate in [1, logical_windows] is required")

    try:
        import torch
        cuda_active = torch.cuda.is_available() and str(device) != "cpu"
    except ImportError:
        torch = None
        cuda_active = False

    free_bytes = total_bytes = None
    if cuda_active:
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    budget = None
    if free_bytes is not None:
        budget = max(0, int(free_bytes * (1.0 - reserve_fraction)) - minimum_free_bytes)

    measurements = []
    for width in normalized:
        durations = []
        feasible = True
        error = None
        peak_alloc = peak_reserved = None
        try:
            for _ in range(warmup):
                run_trial(width)
            _synchronize(device)
            if cuda_active:
                torch.cuda.synchronize(device)
                baseline_alloc = int(torch.cuda.memory_allocated(device))
                torch.cuda.reset_peak_memory_stats(device)
            for _ in range(repeats):
                start = time.perf_counter()
                run_trial(width)
                _synchronize(device)
                durations.append(time.perf_counter() - start)
            if cuda_active:
                peak_alloc = int(torch.cuda.max_memory_allocated(device))
                peak_reserved = int(torch.cuda.max_memory_reserved(device))
                # Compare the candidate's incremental peak against free memory;
                # absolute process allocation includes model weights already resident.
                incremental_peak = max(0, peak_alloc - baseline_alloc)
                if budget is not None and incremental_peak > budget:
                    feasible = False
                    error = "incremental peak allocation exceeds reserved free-memory budget"
        except Exception as exc:
            is_oom = cuda_active and (
                isinstance(exc, torch.cuda.OutOfMemoryError)
                or (isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower())
            )
            if not is_oom:
                raise
            feasible = False
            error = "CUDA out of memory"
            torch.cuda.empty_cache()
        median = statistics.median(durations) if durations else float("inf")
        rate = (measured_work / median) if feasible and median > 0 else 0.0
        measurements.append(CandidateMeasurement(
            parallel_windows=width,
            median_seconds=median,
            windows_per_second=rate,
            peak_allocated_bytes=peak_alloc,
            peak_reserved_bytes=peak_reserved,
            feasible=feasible,
            error=error,
        ))

    viable = [m for m in measurements if m.feasible and m.windows_per_second > 0]
    if not viable:
        raise RuntimeError("no candidate execution width passed the memory/measurement gate")
    max_feasible = max(m.parallel_windows for m in viable)
    best = max(viable, key=lambda m: (m.windows_per_second, -m.parallel_windows))
    selected = min(best.parallel_windows, logical_windows)
    return DimensionExecutionPlan(
        logical_windows=logical_windows,
        largest_tested_feasible_parallel_windows=max_feasible,
        selected_parallel_windows=selected,
        chunks=(logical_windows + selected - 1) // selected,
        estimated_windows_per_second=best.windows_per_second,
        memory_budget_bytes=budget,
        measurements=tuple(measurements),
    )


def accumulate_chunk_gradients(losses, *, optimizer=None, scaler=None) -> None:
    """Backpropagate micro-chunk losses without stepping between chunks.

    Each loss must already be normalized by the *whole logical batch/window
    count*. Call optimizer.step() exactly once after all chunks. This helper
    intentionally does not own the optimizer step or clear gradients.
    """
    for loss in losses:
        if scaler is None:
            loss.backward()
        else:
            scaler.scale(loss).backward()


__all__ = [
    "CandidateMeasurement",
    "DimensionExecutionPlan",
    "autotune_dimension_windows",
    "accumulate_chunk_gradients",
]
