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
                 eps=1e-8, weight_decay=1e-2, tile_size=65536,
                 parameter_names=None):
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
        flat_params = [p for group in self.param_groups for p in group["params"]]
        self._param_indices = {p: i for i, p in enumerate(flat_params)}
        if parameter_names is None:
            self._parameter_names = {p: None for p in flat_params}
        else:
            if isinstance(parameter_names, (str, bytes)):
                raise ValueError("parameter_names must be an iterable of unique names, not a string")
            names = list(parameter_names)
            if (len(names) != len(flat_params)
                    or any(not isinstance(name, str) or not name.strip() for name in names)
                    or len(set(names)) != len(names)):
                raise ValueError("parameter_names must be unique non-empty strings aligned with optimizer parameters")
            self._parameter_names = dict(zip(flat_params, names))

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise RuntimeError("CPUShardAdamW does not support closures")

        # Validate the complete active update set before touching live state.
        active = []
        for group in self.param_groups:
            lr, eps, decay = group["lr"], group["eps"], group["weight_decay"]
            betas = group["betas"]
            if not isinstance(betas, (tuple, list)) or len(betas) != 2:
                raise ValueError("betas must contain two values")
            beta1, beta2 = betas
            for name, value in (("lr", lr), ("eps", eps), ("weight_decay", decay),
                                ("beta1", beta1), ("beta2", beta2)):
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(float(value))):
                    raise ValueError(f"{name} must be finite")
            if lr < 0 or eps < 0 or decay < 0 or not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
                raise ValueError("invalid AdamW hyperparameter")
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
                if (grad.shape != parameter.shape or grad.dtype != torch.float32
                        or not grad.is_contiguous() or not parameter.is_contiguous()):
                    raise RuntimeError("parameters and gradients must be contiguous FP32 tensors with matching shapes")
                if parameter not in self._param_indices:
                    raise ValueError("optimizer parameter identity manifest is inconsistent")
                active.append((parameter, grad, beta1, beta2, lr, eps, decay))

        def tile_candidate(parameter, grad, key, is_new, beta1, beta2,
                           lr, eps, decay, step_size, correction2, start, end):
            if is_new:
                m = torch.zeros(end - start, dtype=torch.float32)
                v = torch.zeros(end - start, dtype=torch.float32)
            else:
                m = self.store.read_tile(key + ".exp_avg", start, end)
                v = self.store.read_tile(key + ".exp_avg_sq", start, end)
            g = grad.view(-1)[start:end]
            m.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            p = parameter.view(-1)[start:end]
            candidate = p * (1.0 - lr * decay)
            candidate.addcdiv_(m, v.sqrt().div_(correction2).add_(eps),
                               value=-step_size)
            return m, v, candidate

        plans = []
        for parameter, grad, beta1, beta2, lr, eps, decay in active:
            key = self._keys.get(parameter)
            is_new = key is None
            if is_new:
                key = f"parameter_{self._param_indices[parameter]}"
                next_step = 1
            else:
                next_step = self._steps[parameter] + 1
            step_size = lr / (1.0 - beta1 ** next_step)
            correction2 = math.sqrt(1.0 - beta2 ** next_step)
            plans.append((parameter, grad, key, is_new, next_step, beta1,
                          beta2, lr, eps, decay, step_size, correction2))

        # Pass 1: validate all reads and arithmetic using only O(tile_size)
        # transient tensors. Nothing in the live optimizer is mutated.
        for plan in plans:
            (parameter, grad, key, is_new, next_step, beta1, beta2,
             lr, eps, decay, step_size, correction2) = plan
            n = parameter.numel()
            for start in range(0, n, self.store.tile_size):
                end = min(start + self.store.tile_size, n)
                tile_candidate(parameter, grad, key, is_new, beta1, beta2,
                               lr, eps, decay, step_size, correction2, start, end)

        # Pass 2: recompute and commit one tile at a time. This bounds transient
        # memory, but an unexpected failure during this commit pass can leave a
        # partially advanced step; checkpoint only at completed-step boundaries.
        for plan in plans:
            (parameter, grad, key, is_new, next_step, beta1, beta2,
             lr, eps, decay, step_size, correction2) = plan
            if is_new:
                self.store.initialize(key + ".exp_avg", tuple(parameter.shape), torch.float32)
                self.store.initialize(key + ".exp_avg_sq", tuple(parameter.shape), torch.float32)
            flat_parameter = parameter.view(-1)
            n = parameter.numel()
            for start in range(0, n, self.store.tile_size):
                end = min(start + self.store.tile_size, n)
                m, v, candidate = tile_candidate(
                    parameter, grad, key, False, beta1, beta2, lr, eps, decay,
                    step_size, correction2, start, end)
                self.store.write_tile(key + ".exp_avg", start, end, m)
                self.store.write_tile(key + ".exp_avg_sq", start, end, v)
                flat_parameter[start:end].copy_(candidate)
            self._keys[parameter] = key
            self._steps[parameter] = next_step

    def shard_checkpoint_metadata(self):
        """Return JSON-safe identity and optimizer metadata for tile-stream persistence."""
        parameters = [p for group in self.param_groups for p in group["params"]]
        groups = []
        offset = 0
        for group in self.param_groups:
            count = len(group["params"])
            groups.append({
                "parameter_indices": list(range(offset, offset + count)),
                "lr": float(group["lr"]),
                "betas": [float(x) for x in group["betas"]],
                "eps": float(group["eps"]),
                "weight_decay": float(group["weight_decay"]),
            })
            offset += count
        return {
            "format_version": 1,
            "tile_size": self.store.tile_size,
            "steps": [int(self._steps.get(p, 0)) for p in parameters],
            "parameters": [
                {"key": f"parameter_{i}", "name": self._parameter_names[p],
                 "shape": list(p.shape), "dtype": str(p.dtype)}
                for i, p in enumerate(parameters)
            ],
            "groups": groups,
        }

    def iter_shard_checkpoint_tiles(self):
        """Yield one validated moment tile at a time for external disk streaming."""
        yield from self.store.iter_tiles()

    def restore_shard_checkpoint_tiles(self, metadata, records):
        """Validate a tile stream into an isolated candidate before swapping live state."""
        if not isinstance(metadata, dict) or metadata.get("format_version") != 1:
            raise ValueError("unsupported CPU shard checkpoint metadata")
        parameters = [p for group in self.param_groups for p in group["params"]]
        expected_parameters = [
            {"key": f"parameter_{i}", "name": self._parameter_names[p],
             "shape": list(p.shape), "dtype": str(p.dtype)}
            for i, p in enumerate(parameters)
        ]
        if metadata.get("parameters") != expected_parameters:
            raise ValueError("checkpoint parameter identity manifest mismatch")
        steps = metadata.get("steps")
        if (not isinstance(steps, list) or len(steps) != len(parameters)
                or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in steps)):
            raise ValueError("checkpoint parameter steps are invalid")
        tile_size = metadata.get("tile_size")
        if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size <= 0:
            raise ValueError("checkpoint tile size is invalid")
        expected_groups = self.shard_checkpoint_metadata()["groups"]
        if metadata.get("groups") != expected_groups:
            raise ValueError("checkpoint optimizer hyperparameters or groups mismatch")

        candidate = InMemoryCPUShardStore.from_tiles(tile_size, records)
        expected_keys = set()
        for index, step in enumerate(steps):
            if step:
                expected_keys.update((f"parameter_{index}.exp_avg",
                                      f"parameter_{index}.exp_avg_sq"))
        if set(candidate._entries) != expected_keys:
            raise ValueError("checkpoint moment keys do not match active parameter steps")

        # No live mutation occurs before all metadata and tile payload checks pass.
        self.store = candidate
        self._keys.clear()
        self._steps.clear()
        for index, (parameter, step) in enumerate(zip(parameters, steps)):
            if step:
                self._keys[parameter] = f"parameter_{index}"
            self._steps[parameter] = step

    def publish_shard_checkpoint(self, disk_store, *, expected_parent=None):
        """Publish optimizer moments directly from bounded tiles to a generation store."""
        if getattr(disk_store, "tile_numel", None) != self.store.tile_size:
            raise ValueError("disk and in-memory shard tile sizes must match")
        metadata = self.shard_checkpoint_metadata()
        if any(item["name"] is None for item in metadata["parameters"]):
            raise ValueError("disk checkpoints require explicit stable parameter_names")
        tensor_metadata = {
            key: {"shape": list(entry["shape"]), "dtype": entry["dtype"],
                  "numel": entry["numel"]}
            for key, entry in self.store._entries.items()
        }
        return disk_store.publish_tiles(
            self.iter_shard_checkpoint_tiles(), tensor_metadata=tensor_metadata,
            step=max(metadata["steps"], default=0),
            expected_parent=expected_parent,
            generation_metadata={"cpu_shard_adamw": metadata},
        )

    def restore_shard_checkpoint(self, disk_store):
        """Restore from CURRENT through a candidate store; live state swaps last."""
        if getattr(disk_store, "tile_numel", None) is None:
            raise TypeError("disk_store must expose a tile_numel setting")
        generation_metadata, manifest = disk_store.current_generation_metadata()
        optimizer_metadata = generation_metadata.get("cpu_shard_adamw")
        if not isinstance(optimizer_metadata, dict):
            raise ValueError("disk generation is missing CPUShardAdamW metadata")
        if manifest.get("tile_numel") != disk_store.tile_numel:
            raise ValueError("disk generation tile size metadata mismatch")
        self.restore_shard_checkpoint_tiles(optimizer_metadata, disk_store.iter_current_tiles())
        return manifest["generation"], manifest["step"]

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
