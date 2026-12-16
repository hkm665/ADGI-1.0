"""Experimental top-k sparse MoE feed-forward layer for ADGI Native Transformer."""
from __future__ import annotations
import math
from typing import Any
try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:
    torch = nn = F = None
    _TORCH_IMPORT_ERROR = exc

def _require_torch():
    if torch is None:
        raise RuntimeError("PyTorch is required for Native sparse MoE") from _TORCH_IMPORT_ERROR

def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value

if torch is not None:
    class SwiGLUExpert(nn.Module):
        def __init__(self, d_model: int, d_ff: int):
            super().__init__()
            self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
            self.up_proj = nn.Linear(d_model, d_ff, bias=False)
            self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        def forward(self, hidden_states):
            return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))

    class NativeTopKMoE(nn.Module):
        """Sparse top-k router. Valid tokens are never dropped; dispatch is bounded."""
        def __init__(self, d_model: int, d_ff: int, *, num_experts: int = 4,
                     top_k: int = 2, aux_loss_coefficient: float = 0.01,
                     max_routed_tokens: int = 16384):
            super().__init__()
            self.d_model = _positive_int(d_model, "d_model")
            self.d_ff = _positive_int(d_ff, "d_ff")
            self.num_experts = _positive_int(num_experts, "num_experts")
            self.top_k = _positive_int(top_k, "top_k")
            if self.top_k > self.num_experts:
                raise ValueError("top_k cannot exceed num_experts")
            if (isinstance(aux_loss_coefficient, bool)
                    or not isinstance(aux_loss_coefficient, (int, float))
                    or not math.isfinite(float(aux_loss_coefficient))
                    or aux_loss_coefficient < 0):
                raise ValueError("aux_loss_coefficient must be finite and non-negative")
            self.aux_loss_coefficient = float(aux_loss_coefficient)
            self.max_routed_tokens = _positive_int(max_routed_tokens, "max_routed_tokens")
            self.router = nn.Linear(self.d_model, self.num_experts, bias=False)
            self.experts = nn.ModuleList([
                SwiGLUExpert(self.d_model, self.d_ff) for _ in range(self.num_experts)
            ])

        def forward(self, hidden_states, *, attention_mask=None):
            _require_torch()
            if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 3:
                raise ValueError("hidden_states must be [batch, sequence, d_model]")
            batch_size, sequence_length, width = hidden_states.shape
            if width != self.d_model:
                raise ValueError("hidden_states last dimension does not match d_model")
            if not hidden_states.is_floating_point():
                raise TypeError("hidden_states must use a floating-point dtype")
            if hidden_states.device != self.router.weight.device:
                raise ValueError("hidden_states must be on the MoE parameter device")
            if hidden_states.dtype != self.router.weight.dtype:
                raise ValueError("hidden_states dtype must match the MoE parameter dtype")
            if not torch.isfinite(hidden_states).all().item():
                raise ValueError("hidden_states must contain only finite values")
            if attention_mask is None:
                valid = torch.ones((batch_size, sequence_length), device=hidden_states.device, dtype=torch.bool)
            else:
                if not isinstance(attention_mask, torch.Tensor) or attention_mask.shape != (batch_size, sequence_length):
                    raise ValueError("attention_mask must match [batch, sequence]")
                if attention_mask.device != hidden_states.device:
                    raise ValueError("attention_mask must be on the hidden_states device")
                if not torch.all((attention_mask == 0) | (attention_mask == 1)).item():
                    raise ValueError("attention_mask must contain only zero/one values")
                valid = attention_mask.bool()

            flat = hidden_states.reshape(-1, width)
            token_indices = torch.nonzero(valid.reshape(-1), as_tuple=False).flatten()
            output = torch.zeros_like(flat)
            zero_loss = hidden_states.sum() * 0.0
            counts = torch.zeros(self.num_experts, device=hidden_states.device, dtype=torch.long)
            importance = torch.zeros(self.num_experts, device=hidden_states.device, dtype=torch.float32)
            entropy = zero_loss.detach().float()
            if token_indices.numel() == 0:
                return {"hidden_states": output.view(batch_size, sequence_length, width),
                        "aux_loss": zero_loss,
                        "router_stats": {"expert_token_counts": counts,
                                         "expert_assignment_counts": counts,
                                         "expert_token_fraction": counts.float(),
                                         "expert_importance": importance,
                                         "router_entropy": entropy,
                                         "active_expert_count": 0,
                                         "load_concentration": zero_loss.detach().float(),
                                         "max_expert_load_fraction": zero_loss.detach().float(),
                                         "min_expert_load_fraction": zero_loss.detach().float(),
                                         "routed_token_count": 0}}
            if token_indices.numel() > self.max_routed_tokens:
                raise ValueError("valid token count exceeds max_routed_tokens")

            routed_inputs = flat.index_select(0, token_indices)
            router_logits = self.router(routed_inputs).float()
            if not torch.isfinite(router_logits).all().item():
                raise FloatingPointError("MoE router produced non-finite logits")
            probabilities = F.softmax(router_logits, dim=-1)
            if not torch.isfinite(probabilities).all().item():
                raise FloatingPointError("MoE router produced non-finite probabilities")
            top_weights, top_indices = torch.topk(probabilities, self.top_k, dim=-1)
            # Top-1 must retain its router probability as the gate weight.
            # Renormalizing a single selected weight to 1 would sever the task-loss
            # gradient to the router; top-k>1 uses normalized selected weights.
            if self.top_k > 1:
                top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True).clamp_min(
                    torch.finfo(top_weights.dtype).tiny)
            routed_output = torch.zeros_like(routed_inputs)
            for expert_index, expert in enumerate(self.experts):
                token_rows, route_slots = torch.where(top_indices == expert_index)
                if token_rows.numel() == 0:
                    continue
                expert_output = expert(routed_inputs.index_select(0, token_rows))
                if not torch.isfinite(expert_output).all().item():
                    raise FloatingPointError(f"MoE expert {expert_index} produced non-finite outputs")
                weights = top_weights[token_rows, route_slots].to(expert_output.dtype).unsqueeze(-1)
                # Accumulate in the input dtype; autocast may produce expert
                # outputs in a lower precision than the routing buffer.
                weighted_output = (expert_output * weights).to(routed_output.dtype)
                routed_output.index_add_(0, token_rows, weighted_output)
            output.index_copy_(0, token_indices, routed_output)
            counts = torch.bincount(top_indices.reshape(-1), minlength=self.num_experts)
            importance = probabilities.mean(dim=0)
            load_fraction = counts.float() / float(token_indices.numel() * self.top_k)
            # Concentration is telemetry, not an extra loss term: it exposes
            # hard top-k collapse even when router probabilities are uniform.
            load_concentration = self.num_experts * load_fraction.square().sum()
            active_expert_count = int((counts > 0).sum().item())
            balance_loss = self.num_experts * torch.sum(importance * load_fraction)
            aux_loss = balance_loss * self.aux_loss_coefficient
            if not torch.isfinite(aux_loss).item():
                raise FloatingPointError("MoE auxiliary loss is non-finite")
            entropy = -(probabilities * probabilities.clamp_min(1e-9).log()).sum(-1).mean()
            return {"hidden_states": output.view(batch_size, sequence_length, width),
                    "aux_loss": aux_loss,
                    "router_stats": {"expert_token_counts": counts,
                                     "expert_assignment_counts": counts,
                                     "expert_token_fraction": load_fraction,
                                     "expert_importance": importance,
                                     "router_entropy": entropy,
                                     "active_expert_count": active_expert_count,
                                     "load_concentration": load_concentration,
                                     "max_expert_load_fraction": load_fraction.max(),
                                     "min_expert_load_fraction": load_fraction.min(),
                                     "routed_token_count": int(token_indices.numel())}}
else:
    class NativeTopKMoE:
        def __init__(self, *args, **kwargs):
            _require_torch()
