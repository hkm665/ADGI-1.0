"""Auditable MAC and data-movement accounting for capacity-allocation pilots.

This is an analytical counter, not a profiler. It distinguishes dense masked
execution from compact execution and reports router cost separately.
"""
from __future__ import annotations

from typing import Iterable


def estimate_capacity_budget(
    active_counts: Iterable[int],
    *,
    valid_tokens: int,
    residual_width: int,
    representation_width: int,
    ffn_hidden_width: int,
    execution: str,
    router_input_width: int | None = None,
    router_enabled: bool = False,
    element_size_bytes: int = 4,
) -> dict[str, int | float | str]:
    """Return transparent operation and traffic estimates for one batch.

    SwiGLU linear MACs count gate, up, and down projections (3*H*k per
    token). Elementwise SiLU/multiply, sorting, softmax, and allocator/runtime
    overhead are intentionally reported as uncounted rather than hidden.
    """
    if execution not in ("dense_masked", "compact"):
        raise ValueError("execution must be 'dense_masked' or 'compact'")
    integer_values = {
        "valid_tokens": valid_tokens,
        "residual_width": residual_width,
        "representation_width": representation_width,
        "ffn_hidden_width": ffn_hidden_width,
        "element_size_bytes": element_size_bytes,
    }
    for name, value in integer_values.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if representation_width % 4:
        raise ValueError("representation_width must be divisible by four")
    if residual_width != representation_width:
        raise ValueError("this pilot reference requires residual_width == representation_width")
    if router_enabled:
        if (isinstance(router_input_width, bool) or not isinstance(router_input_width, int)
                or router_input_width <= 0):
            raise ValueError("router_input_width is required when router_enabled")
    elif router_input_width is not None:
        raise ValueError("router_input_width must be omitted when router is disabled")

    counts = list(active_counts)
    if len(counts) != valid_tokens:
        raise ValueError("active_counts length must equal valid_tokens")
    for count in counts:
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("active coordinate counts must be integers")
        if count < 0 or count > representation_width:
            raise ValueError("active coordinate count is outside representation width")

    active_total = sum(counts)
    dense_total = valid_tokens * representation_width
    ffn_macs = 3 * ffn_hidden_width * (dense_total if execution == "dense_masked" else active_total)
    router_macs = 3 * router_input_width * valid_tokens if router_enabled else 0
    gather_scatter_bytes = 2 * active_total * element_size_bytes if execution == "compact" else 0
    return {
        "execution": execution,
        "valid_tokens": valid_tokens,
        "active_coordinates_total": active_total,
        "mean_active_coordinates": active_total / valid_tokens,
        "active_fraction": active_total / dense_total,
        "ffn_linear_macs": ffn_macs,
        "router_linear_macs": router_macs,
        "total_counted_macs": ffn_macs + router_macs,
        "gather_scatter_min_bytes": gather_scatter_bytes,
        "uncounted_sort_comparisons": valid_tokens * valid_tokens.bit_length() if router_enabled else 0,
        "uncounted_elementwise_ops": "SiLU, gate*up, softmax, mask and indexing",
    }
