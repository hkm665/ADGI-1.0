"""Atomic research primitive for growing registered Parameters and AdamW state.

This is an isolated prototype. It is not wired into NativeTransformer or the
native training loop. It supports only shape-preserving growth along one axis
and optimizer states whose tensor layout is understood explicitly.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    torch = nn = None
    _TORCH_IMPORT_ERROR = exc


def _resolve_parent(module, parameter_name):
    parts = parameter_name.split(".")
    if not parameter_name or any(not part for part in parts):
        raise ValueError("parameter_name must be a non-empty dotted path")
    parent = module.get_submodule(".".join(parts[:-1])) if len(parts) > 1 else module
    return parent, parts[-1]


def _grown_state(old_state, old_parameter, new_parameter, axis):
    migrated = {}
    for key, value in old_state.items():
        if isinstance(value, torch.Tensor):
            if value.ndim == 0:
                migrated[key] = value.detach().clone()
            elif tuple(value.shape) == tuple(old_parameter.shape):
                target = torch.zeros_like(new_parameter, memory_format=torch.preserve_format)
                slices = [slice(None)] * value.ndim
                slices[axis] = slice(0, old_parameter.shape[axis])
                target[tuple(slices)].copy_(value)
                migrated[key] = target
            else:
                raise ValueError(
                    f"unsupported optimizer state tensor layout for {key!r}: "
                    f"{tuple(value.shape)}"
                )
        elif isinstance(value, (int, float, bool)):
            migrated[key] = copy.deepcopy(value)
        else:
            raise ValueError(f"unsupported optimizer state value for {key!r}")
    return migrated


def grow_registered_parameters(module, optimizer, replacements, *, ewc_active=False):
    """Atomically replace multiple module Parameters and migrate optimizer state.

    replacements maps dotted parameter names to (candidate_parameter, growth_axis).
    Old slices are copied exactly from live parameters. Newly added optimizer
    moment slices are zero initialized. Unknown optimizer state layouts reject
    the entire operation before any live mutation.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required") from _TORCH_IMPORT_ERROR
    if not isinstance(module, nn.Module) or not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("module and optimizer must be PyTorch module/optimizer instances")
    if not isinstance(ewc_active, bool):
        raise TypeError("ewc_active must be a boolean")
    if ewc_active:
        raise ValueError("capacity growth is disabled while EWC is active in this pilot")
    if not isinstance(replacements, Mapping) or not replacements:
        raise ValueError("replacements must be a non-empty mapping")

    named = dict(module.named_parameters(remove_duplicate=False))
    plans = []
    seen_new = set()
    seen_old = set()
    optimizer_params = [
        parameter for group in optimizer.param_groups for parameter in group["params"]
    ]

    for name, spec in replacements.items():
        if name not in named:
            raise ValueError(f"unknown registered parameter: {name}")
        if not isinstance(spec, (tuple, list)) or len(spec) != 2:
            raise ValueError("each replacement must be (new_parameter, growth_axis)")
        new_parameter, axis = spec
        old_parameter = named[name]
        if id(old_parameter) in seen_old:
            raise ValueError("one old Parameter cannot be replaced more than once")
        if sum(parameter is old_parameter for parameter in named.values()) != 1:
            raise ValueError("aliased Parameters must be migrated through an explicit alias-aware operation")
        seen_old.add(id(old_parameter))
        if not isinstance(new_parameter, nn.Parameter):
            raise TypeError("replacement must be an nn.Parameter")
        if id(new_parameter) in seen_new:
            raise ValueError("replacement Parameters must be unique")
        seen_new.add(id(new_parameter))
        if new_parameter is old_parameter:
            raise ValueError("replacement must use a new Parameter object")
        if any(parameter is new_parameter for parameter in optimizer_params):
            raise ValueError("replacement Parameter is already in optimizer")
        if any(parameter is new_parameter for parameter in named.values()):
            raise ValueError("replacement Parameter is already registered")
        if old_parameter.ndim == 0 or new_parameter.ndim != old_parameter.ndim:
            raise ValueError("growth requires matching non-scalar tensor ranks")
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise TypeError("growth_axis must be an integer")
        axis = axis % old_parameter.ndim
        for dim, (old_size, new_size) in enumerate(zip(old_parameter.shape, new_parameter.shape)):
            if dim == axis:
                if new_size <= old_size:
                    raise ValueError("growth axis must strictly increase")
            elif new_size != old_size:
                raise ValueError("only one parameter axis may grow at a time")
        if new_parameter.device != old_parameter.device or new_parameter.dtype != old_parameter.dtype:
            raise ValueError("replacement device and dtype must match old parameter")
        if new_parameter.requires_grad != old_parameter.requires_grad:
            raise ValueError("replacement requires_grad must match old parameter")
        if not torch.isfinite(new_parameter.detach()).all().item():
            raise ValueError("replacement parameter must be finite")

        group_hits = sum(parameter is old_parameter for parameter in optimizer_params)
        if group_hits != 1:
            raise ValueError("old Parameter must occur exactly once in optimizer groups")
        parent, attribute = _resolve_parent(module, name)
        if getattr(parent, attribute, None) is not old_parameter:
            raise ValueError("registered parameter path does not resolve to old Parameter")

        # Preserve old coordinates exactly, irrespective of candidate initialization.
        with torch.no_grad():
            old_slice = [slice(None)] * old_parameter.ndim
            old_slice[axis] = slice(0, old_parameter.shape[axis])
            new_parameter[tuple(old_slice)].copy_(old_parameter.detach())

        old_state = optimizer.state.get(old_parameter, {})
        new_state = _grown_state(old_state, old_parameter, new_parameter, axis)
        plans.append({
            "name": name, "parent": parent, "attribute": attribute,
            "old": old_parameter, "new": new_parameter,
            "old_state": old_state, "new_state": new_state,
        })

    # Prepare group lists without mutating the live optimizer.
    original_groups = [list(group["params"]) for group in optimizer.param_groups]
    original_state_presence = {id(plan["old"]): plan["old"] in optimizer.state for plan in plans}
    group_candidates = []
    for group in optimizer.param_groups:
        candidate = list(group["params"])
        for plan in plans:
            candidate = [plan["new"] if p is plan["old"] else p for p in candidate]
        group_candidates.append(candidate)

    committed = []
    try:
        for plan in plans:
            setattr(plan["parent"], plan["attribute"], plan["new"])
            committed.append(("module", plan))
        for group, candidate in zip(optimizer.param_groups, group_candidates):
            group["params"] = candidate
        for plan in plans:
            optimizer.state.pop(plan["old"], None)
            optimizer.state[plan["new"]] = plan["new_state"]
            committed.append(("optimizer", plan))
    except Exception:
        for group, original in zip(optimizer.param_groups, original_groups):
            group["params"] = original
        for plan in plans:
            optimizer.state.pop(plan["new"], None)
            if original_state_presence[id(plan["old"])]:
                optimizer.state[plan["old"]] = plan["old_state"]
            else:
                optimizer.state.pop(plan["old"], None)
            setattr(plan["parent"], plan["attribute"], plan["old"])
        raise

    return {
        "replaced": tuple(plan["name"] for plan in plans),
        "old_shapes": {plan["name"]: tuple(plan["old"].shape) for plan in plans},
        "new_shapes": {plan["name"]: tuple(plan["new"].shape) for plan in plans},
    }
