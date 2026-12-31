"""CPU reference AdamW adapter backed by InMemoryCPUShardStore.

Experimental correctness adapter only: CPU parameters, dense gradients, FP32
state, scalar steps, no closures or advanced AdamW modes.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch.optim import Optimizer

from adgi.optimizer_state_shards import InMemoryCPUShardStore


class CPUShardAdamW(Optimizer):
    """AdamW reference adapter that reads/writes moment tiles from CPU shards."""

    def __init__(self, params: Iterable, *, lr=1e-3, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=1e-2, tile_size=65536):
        for name, value in (("lr", lr), ("eps", eps), ("weight_decay", weight_decay)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if lr < 0 or eps < 0 or weight_decay < 0:
            raise ValueError("lr, eps, and weight_decay must be non-negative")
        if (not isinstance(betas, (tuple, list)) or len(betas) != 2 or
            any(isinstance(b, bool) or not isinstance(b, (int, float)) or
                not math.isfinite(float(b)) or not 0 <= b < 1 for b in betas)):
            raise ValueError("betas must contain two finite values in [0, 1)")
        self.store = InMemoryCPUShardStore(tile_size)
        self._keys = {}
        self._steps = {}
        super().__init__(params, dict(lr=float(lr), betas=tuple(map(float, betas)),
                                      eps=float(eps), weight_decay=float(weight_decay)))
        self._param_indices = {p: i for i, p in enumerate(
            p for group in self.param_groups for p in group["params"])}

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise RuntimeError("CPUShardAdamW does not support closures")
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                grad = parameter.grad
                if grad is None:
                    continue
                if parameter.device.type != "cpu" or grad.device.type != "cpu":
                    raise RuntimeError("CPUShardAdamW only supports CPU tensors")
                if not parameter.is_floating_point() or parameter.dtype != torch.float32:
                    raise TypeError("CPUShardAdamW currently requires FP32 parameters")
                if grad.is_sparse:
                    raise RuntimeError("CPUShardAdamW does not support sparse gradients")
                if grad.shape != parameter.shape or not grad.is_contiguous() or not parameter.is_contiguous():
                    raise RuntimeError("parameters and gradients must be contiguous with matching shapes")
                key = self._keys.get(parameter)
                if key is None:
                    key = f"parameter_{self._param_indices[parameter]}"
                    self._keys[parameter] = key
                    self.store.initialize(key + ".exp_avg", tuple(parameter.shape), torch.float32)
                    self.store.initialize(key + ".exp_avg_sq", tuple(parameter.shape), torch.float32)
                    self._steps[parameter] = 0
                self._steps[parameter] += 1
                step = self._steps[parameter]
                lr, eps, decay = group["lr"], group["eps"], group["weight_decay"]
                step_size = lr / (1.0 - beta1 ** step)
                bias_correction2_sqrt = math.sqrt(1.0 - beta2 ** step)
                flat_p, flat_g = parameter.view(-1), grad.view(-1)
                n = flat_p.numel()
                for start in range(0, n, self.store.tile_size):
                    end = min(start + self.store.tile_size, n)
                    m = self.store.read_tile(key + ".exp_avg", start, end)
                    v = self.store.read_tile(key + ".exp_avg_sq", start, end)
                    g = flat_g[start:end]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    denom = v.sqrt().div_(bias_correction2_sqrt).add_(eps)
                    flat_p[start:end].mul_(1.0 - lr * decay)
                    flat_p[start:end].addcdiv_(m, denom, value=-step_size)
                    self.store.write_tile(key + ".exp_avg", start, end, m)
                    self.store.write_tile(key + ".exp_avg_sq", start, end, v)

    def state_dict(self):
        result = super().state_dict()
        result["cpu_shard_store"] = self.store.state_dict()
        result["cpu_shard_steps"] = [self._steps.get(p, 0)
                                     for group in self.param_groups for p in group["params"]]
        result["cpu_shard_tile_size"] = self.store.tile_size
        return result

    def load_state_dict(self, state_dict):
        # Validate the complete external shard payload before mutating this
        # optimizer or its live parameter groups.
        if not isinstance(state_dict, dict):
            raise TypeError("optimizer checkpoint must be a mapping")
        state = dict(state_dict)
        store_state = state.pop("cpu_shard_store", None)
        steps = state.pop("cpu_shard_steps", None)
        tile_size = state.pop("cpu_shard_tile_size", None)
        if store_state is None or steps is None or tile_size is None:
            raise ValueError("checkpoint is missing CPU shard state metadata")
        if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size <= 0:
            raise ValueError("checkpoint shard tile size metadata is invalid")

        params = [p for group in self.param_groups for p in group["params"]]
        if not isinstance(steps, list) or len(steps) != len(params):
            raise ValueError("checkpoint parameter step count mismatch")
        if any(isinstance(step, bool) or not isinstance(step, int) or step < 0
               for step in steps):
            raise ValueError("checkpoint parameter steps must be non-negative integers")

        candidate_store = InMemoryCPUShardStore(self.store.tile_size)
        candidate_store.load_state_dict(store_state)
        if candidate_store.tile_size != tile_size:
            raise ValueError("checkpoint shard tile size metadata mismatch")

        expected_keys = set()
        for index, (parameter, step) in enumerate(zip(params, steps)):
            if not step:
                continue
            key = f"parameter_{index}"
            for suffix in (".exp_avg", ".exp_avg_sq"):
                state_key = key + suffix
                expected_keys.add(state_key)
                entry = candidate_store._entries.get(state_key)
                if entry is None:
                    raise ValueError("checkpoint is missing parameter moment shards")
                if entry["shape"] != tuple(parameter.shape) or entry["dtype"] != torch.float32:
                    raise ValueError("checkpoint parameter moment metadata mismatch")
        if set(candidate_store._entries) != expected_keys:
            raise ValueError("checkpoint contains unexpected parameter moment shards")

        super().load_state_dict(state)
        self.store = candidate_store
        self._keys.clear()
        self._steps.clear()
        for index, (parameter, step) in enumerate(zip(params, steps)):
            if step:
                self._keys[parameter] = f"parameter_{index}"
            self._steps[parameter] = step
