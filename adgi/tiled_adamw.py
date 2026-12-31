"""Experimental tile-wise AdamW update with bounded temporary tensors.

This optimizer preserves AdamW's per-parameter update equations while applying
them to flattened parameter slices. Moment tensors remain full-sized; only
per-step arithmetic temporaries are bounded by tile_size. It is not a
drop-in replacement for every torch.optim.AdamW option.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch.optim import Optimizer


class TiledAdamW(Optimizer):
    """AdamW research optimizer whose elementwise update is performed by tiles.

    Supported: dense gradients, decoupled weight decay, scalar step per tensor,
    optional maximize=False. AMSGrad, capturable/fused/foreach modes, sparse
    gradients, differentiable steps, and closures are intentionally unsupported.
    By default, state tensors use the parameter dtype. An explicit state_dtype
    can store moments separately from FP32 parameters; in that mixed regime,
    moment updates and denominator arithmetic are performed in FP32 per tile,
    then moments are rounded back to the selected storage dtype. This is an
    experimental quantized-state policy, not stock AdamW equivalence.
    """

    def __init__(
        self,
        params: Iterable,
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        tile_size: int = 65536,
        state_dtype: torch.dtype | None = None,
        second_moment_error_feedback: bool = False,
        first_moment_error_feedback: bool = False,
    ) -> None:
        for name, value in (("lr", lr), ("eps", eps), ("weight_decay", weight_decay)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} must be a finite number")
        if lr < 0:
            raise ValueError("lr must be non-negative")
        if eps < 0:
            raise ValueError("eps must be non-negative")
        if weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size <= 0:
            raise ValueError("tile_size must be a positive integer")
        if (
            not isinstance(betas, (tuple, list)) or len(betas) != 2
            or any(
                isinstance(beta, bool) or not isinstance(beta, (int, float))
                or not math.isfinite(float(beta)) or not 0 <= beta < 1
                for beta in betas
            )
        ):
            raise ValueError("betas must contain two finite values in [0, 1)")
        if state_dtype is not None and state_dtype not in (
            torch.float16, torch.bfloat16, torch.float32, torch.float64
        ):
            raise TypeError("state_dtype must be a supported floating-point dtype")
        if not isinstance(second_moment_error_feedback, bool):
            raise TypeError("second_moment_error_feedback must be a bool")
        if not isinstance(first_moment_error_feedback, bool):
            raise TypeError("first_moment_error_feedback must be a bool")
        if (second_moment_error_feedback or first_moment_error_feedback) and (
            state_dtype != torch.bfloat16
        ):
            raise ValueError(
                "moment error feedback requires state_dtype=torch.bfloat16"
            )
        defaults = dict(
            lr=float(lr), betas=tuple(float(b) for b in betas),
            eps=float(eps), weight_decay=float(weight_decay),
            tile_size=tile_size, state_dtype=state_dtype,
            second_moment_error_feedback=second_moment_error_feedback,
            first_moment_error_feedback=first_moment_error_feedback,
        )
        super().__init__(params, defaults)

    def load_state_dict(self, state_dict):
        """Restore optimizer state without losing the configured moment dtype.

        PyTorch's generic optimizer loader may cast floating state to the
        parameter dtype. Re-apply the explicit state_dtype policy after loading.
        """
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            configured_dtype = group.get("state_dtype")
            for parameter in group["params"]:
                state = self.state.get(parameter, {})
                if not state:
                    continue
                target_dtype = parameter.dtype if configured_dtype is None else configured_dtype
                for name in ("exp_avg", "exp_avg_sq"):
                    value = state.get(name)
                    if isinstance(value, torch.Tensor) and value.dtype != target_dtype:
                        state[name] = value.to(dtype=target_dtype)
                for enabled, key in (
                    (group.get("first_moment_error_feedback"), "exp_avg_residual"),
                    (group.get("second_moment_error_feedback"), "exp_avg_sq_residual"),
                ):
                    if enabled:
                        residual = state.get(key)
                        if isinstance(residual, torch.Tensor) and residual.dtype != torch.float16:
                            state[key] = residual.to(dtype=torch.float16)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise RuntimeError("TiledAdamW does not support closures")
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            tile_size = group["tile_size"]
            state_dtype = group["state_dtype"]
            first_error_feedback = group["first_moment_error_feedback"]
            second_error_feedback = group["second_moment_error_feedback"]
            error_feedback = first_error_feedback or second_error_feedback
            for parameter in group["params"]:
                grad = parameter.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("TiledAdamW does not support sparse gradients")
                if grad.shape != parameter.shape:
                    raise RuntimeError("gradient shape must match parameter shape")
                if not parameter.is_contiguous() or not grad.is_contiguous():
                    raise RuntimeError("TiledAdamW currently requires contiguous parameters and gradients")
                if not parameter.is_floating_point():
                    raise TypeError("TiledAdamW parameters must be floating point")
                if error_feedback and parameter.dtype != torch.float32:
                    raise ValueError(
                        "second_moment_error_feedback requires FP32 parameters"
                    )
                if state_dtype is not None and state_dtype != parameter.dtype:
                    if parameter.dtype != torch.float32 or state_dtype not in (
                        torch.float16, torch.bfloat16
                    ):
                        raise ValueError(
                            "state_dtype may differ from parameter dtype only for "
                            "FP32 parameters with FP16 or BF16 moment storage"
                        )
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    moment_dtype = parameter.dtype if state_dtype is None else state_dtype
                    state["exp_avg"] = torch.zeros_like(parameter, dtype=moment_dtype)
                    state["exp_avg_sq"] = torch.zeros_like(parameter, dtype=moment_dtype)
                    if first_error_feedback:
                        state["exp_avg_residual"] = torch.zeros_like(
                            parameter, dtype=torch.float16
                        )
                    if second_error_feedback:
                        state["exp_avg_sq_residual"] = torch.zeros_like(
                            parameter, dtype=torch.float16
                        )
                state["step"] += 1
                step = state["step"]
                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step
                step_size = lr / bias_correction1
                decay_factor = 1.0 - lr * weight_decay

                flat_parameter = parameter.view(-1)
                flat_grad = grad.view(-1)
                flat_avg = state["exp_avg"].view(-1)
                flat_avg_sq = state["exp_avg_sq"].view(-1)
                flat_avg_residual = (
                    state["exp_avg_residual"].view(-1) if first_error_feedback else None
                )
                flat_avg_sq_residual = (
                    state["exp_avg_sq_residual"].view(-1)
                    if second_error_feedback else None
                )
                for start in range(0, flat_parameter.numel(), tile_size):
                    end = min(start + tile_size, flat_parameter.numel())
                    p = flat_parameter[start:end]
                    g = flat_grad[start:end]
                    m = flat_avg[start:end]
                    v = flat_avg_sq[start:end]
                    avg_residual = (
                        flat_avg_residual[start:end]
                        if flat_avg_residual is not None else None
                    )
                    avg_sq_residual = (
                        flat_avg_sq_residual[start:end]
                        if flat_avg_sq_residual is not None else None
                    )

                    # Keep every temporary at most tile_size elements. For
                    # FP32 parameters with lower-precision state, widen moments
                    # for arithmetic and round only when writing state back.
                    if p.dtype == torch.float32 and m.dtype != torch.float32:
                        m_work = m.float()
                        if avg_residual is not None:
                            m_work.add_(avg_residual.float())
                        m_work.mul_(beta1).add_(g, alpha=1.0 - beta1)
                        v_work = v.float()
                        if avg_sq_residual is not None:
                            v_work.add_(avg_sq_residual.float())
                        v_work.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                        denominator = v_work.sqrt()
                        denominator.div_(math.sqrt(bias_correction2)).add_(eps)
                        p.mul_(decay_factor).addcdiv_(m_work, denominator, value=-step_size)
                        if avg_residual is not None:
                            rounded_m = m_work.to(dtype=m.dtype)
                            avg_residual.copy_(
                                (m_work - rounded_m.float()).to(torch.float16)
                            )
                            m.copy_(rounded_m)
                        else:
                            m.copy_(m_work)
                        if avg_sq_residual is not None:
                            rounded_v = v_work.to(dtype=v.dtype)
                            avg_sq_residual.copy_(
                                (v_work - rounded_v.float()).to(torch.float16)
                            )
                            v.copy_(rounded_v)
                        else:
                            v.copy_(v_work)
                    else:
                        p.mul_(decay_factor)
                        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                        denominator = v.sqrt()
                        denominator.div_(math.sqrt(bias_correction2)).add_(eps)
                        p.addcdiv_(m, denominator, value=-step_size)
        return None
