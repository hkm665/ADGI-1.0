"""CPU-resident AdamW state for GPU-resident model parameters.

This experimental optimizer keeps first/second moments on CPU and transfers
gradients/parameter values for each update. It reduces GPU optimizer-state
residency but does NOT offload model parameters or eliminate GPU gradient
storage. Transfer and host-memory costs must be measured end-to-end.
"""
from __future__ import annotations

try:
    import torch
except ImportError as exc:  # pragma: no cover
    torch = None
    _TORCH_IMPORT_ERROR = exc


if torch is not None:
    class CPUStateAdamW(torch.optim.Optimizer):
        """AdamW with CPU-resident moments and device-resident parameters.

        The update is mathematically equivalent to decoupled AdamW, subject to
        normal floating-point differences from CPU update/copy operations.
        This reference favors transparent semantics over transfer efficiency.
        """

        def __init__(
            self,
            params,
            lr: float = 1e-3,
            betas: tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-8,
            weight_decay: float = 1e-2,
        ):
            if lr < 0:
                raise ValueError("lr must be nonnegative")
            if eps < 0:
                raise ValueError("eps must be nonnegative")
            if not 0 <= betas[0] < 1 or not 0 <= betas[1] < 1:
                raise ValueError("betas must be in [0, 1)")
            if weight_decay < 0:
                raise ValueError("weight_decay must be nonnegative")
            defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
            super().__init__(params, defaults)

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            for group in self.param_groups:
                beta1, beta2 = group["betas"]
                lr = group["lr"]
                eps = group["eps"]
                weight_decay = group["weight_decay"]

                for parameter in group["params"]:
                    if parameter.grad is None:
                        continue
                    grad = parameter.grad
                    if grad.is_sparse:
                        raise RuntimeError("CPUStateAdamW does not support sparse gradients")
                    if grad.is_complex() or not parameter.is_floating_point():
                        raise TypeError("CPUStateAdamW requires real floating-point parameters")

                    state = self.state[parameter]
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(
                            parameter, device="cpu", memory_format=torch.preserve_format
                        )
                        state["exp_avg_sq"] = torch.zeros_like(
                            parameter, device="cpu", memory_format=torch.preserve_format
                        )

                    state["step"] += 1
                    step = state["step"]
                    # Explicit copies ensure the optimizer moments never migrate
                    # to the parameter device, even when the parameter is CUDA.
                    cpu_parameter = parameter.detach().to(device="cpu", copy=True)
                    cpu_grad = grad.detach().to(
                        device="cpu", dtype=cpu_parameter.dtype, copy=True
                    )
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    if weight_decay:
                        cpu_parameter.mul_(1.0 - lr * weight_decay)
                    exp_avg.mul_(beta1).add_(cpu_grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(
                        cpu_grad, cpu_grad, value=1.0 - beta2
                    )

                    bias_correction1 = 1.0 - beta1 ** step
                    bias_correction2 = 1.0 - beta2 ** step
                    denominator = exp_avg_sq.sqrt().div_(bias_correction2 ** 0.5)
                    denominator.add_(eps)
                    step_size = lr / bias_correction1
                    cpu_parameter.addcdiv_(exp_avg, denominator, value=-step_size)
                    parameter.copy_(cpu_parameter.to(device=parameter.device))

            return loss
else:  # pragma: no cover
    class CPUStateAdamW:  # noqa: D101
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is required") from _TORCH_IMPORT_ERROR


__all__ = ["CPUStateAdamW"]
