"""Mechanics-only learned position-dependent capacity router.

This module is deliberately isolated from NativeTransformer. It creates exact
hard capacity assignments with a straight-through soft mask for gradient tests.
The mask is intended for dense masked mechanics pilots, not sparse execution.
"""
from __future__ import annotations

try:
    import torch
except ImportError as exc:  # pragma: no cover
    torch = None
    _TORCH_IMPORT_ERROR = exc


def route_capacity_levels(router_logits, valid_mask, *, representation_width: int, temperature: float = 1.0):
    """Route valid [B,T] positions to R/4, R/2, or 3R/4 nested-prefix capacity.

    Per batch, low and high receive floor(N/2) positions each; for odd N, the
    single remaining middle-ranked position receives R/2. Thus mean capacity
    is exactly R/2 over valid positions. Padding receives level -1 and an
    all-zero mask.

    Returns (hard_levels, hard_mask, straight_through_mask, probabilities).
    hard_levels is [B,T] int64; hard_mask and straight_through_mask are [B,T,R].
    The forward value of straight_through_mask is exactly hard_mask, while its
    backward path uses the softmax-weighted prefix mask.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for the capacity router") from _TORCH_IMPORT_ERROR
    if not isinstance(router_logits, torch.Tensor) or router_logits.ndim != 3:
        raise ValueError("router_logits must have shape [batch, sequence, 3]")
    if not router_logits.is_floating_point():
        raise TypeError("router_logits must be floating point")
    if router_logits.shape[-1] != 3:
        raise ValueError("router_logits must contain exactly three capacity levels")
    if not torch.isfinite(router_logits).all().item():
        raise ValueError("router_logits must be finite")
    if not isinstance(valid_mask, torch.Tensor) or valid_mask.shape != router_logits.shape[:2]:
        raise ValueError("valid_mask must have shape [batch, sequence]")
    if valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must have bool dtype")
    if valid_mask.device != router_logits.device:
        raise ValueError("valid_mask and router_logits must share a device")
    if isinstance(representation_width, bool) or not isinstance(representation_width, int):
        raise ValueError("representation_width must be a positive integer divisible by four")
    if representation_width <= 0 or representation_width % 4:
        raise ValueError("representation_width must be a positive integer divisible by four")
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not torch.isfinite(torch.tensor(float(temperature))).item() or temperature <= 0):
        raise ValueError("temperature must be finite and positive")

    batch, sequence, _ = router_logits.shape
    device = router_logits.device
    probabilities = torch.softmax(router_logits / float(temperature), dim=-1)
    normalized_levels = router_logits.new_tensor([0.25, 0.5, 0.75])
    scores = (probabilities * normalized_levels).sum(dim=-1)

    hard_levels = torch.full((batch, sequence), -1, dtype=torch.long, device=device)
    for batch_index in range(batch):
        valid_indices = valid_mask[batch_index].nonzero(as_tuple=False).flatten()
        count = int(valid_indices.numel())
        half = count // 2
        if count == 0:
            continue
        # Stable ascending sort: ties preserve original sequence index.
        ordered = valid_indices[torch.argsort(scores[batch_index, valid_indices], stable=True)]
        if half:
            hard_levels[batch_index, ordered[:half]] = 0
            hard_levels[batch_index, ordered[count - half:]] = 2
        if count % 2:
            hard_levels[batch_index, ordered[half]] = 1

    coordinate = torch.arange(representation_width, device=device)
    capacities = (representation_width // 4, representation_width // 2, 3 * representation_width // 4)
    prefixes = torch.stack([coordinate < capacity for capacity in capacities], dim=0)
    safe_levels = hard_levels.clamp_min(0)
    hard_mask = prefixes.index_select(0, safe_levels.reshape(-1)).reshape(batch, sequence, representation_width)
    hard_mask = hard_mask & valid_mask.unsqueeze(-1)

    soft_mask = torch.einsum("btl,lr->btr", probabilities, prefixes.to(probabilities.dtype))
    soft_mask = soft_mask * valid_mask.unsqueeze(-1).to(soft_mask.dtype)
    straight_through_mask = hard_mask.to(soft_mask.dtype) - soft_mask.detach() + soft_mask
    return hard_levels, hard_mask, straight_through_mask, probabilities
