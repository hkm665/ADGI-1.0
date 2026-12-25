"""Append-only ADGI codebook registry and safe model-row migration.

A codebook release is an immutable extension of one parent release. Existing
surface/code assignments are copied byte-for-byte; new entries must use fresh
codes and fresh surfaces. Checkpoints bind to both the codebook digest and
release identity.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence

from .natural_language_codec import (
    DICTIONARY_CODE_BASE,
    FixedWidthNaturalLanguageCodec,
    InformationUnit,
    SCHEMA,
    UINT32_MAX,
)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


@dataclass(frozen=True)
class CodebookRelease:
    release_id: str
    parent_release_id: str | None
    parent_digest: str | None
    codec: FixedWidthNaturalLanguageCodec

    @property
    def digest(self) -> str:
        return self.codec.codebook_sha256

    def to_manifest(self) -> dict:
        return {
            "registry_schema": "adgi-codebook-registry-v1",
            "release_id": self.release_id,
            "parent_release_id": self.parent_release_id,
            "parent_digest": self.parent_digest,
            "codebook_schema": SCHEMA,
            "codebook_version": self.codec.version,
            "codebook_digest": self.digest,
            "entry_count": len(self.codec.entries),
        }

    def checkpoint_binding(self) -> dict:
        return {
            "codebook_release_id": self.release_id,
            "codebook_version": self.codec.version,
            "codebook_digest": self.digest,
            "code_width_bits": self.codec.code_width_bits,
        }


def create_root_release(release_id: str, codec: FixedWidthNaturalLanguageCodec) -> CodebookRelease:
    if not isinstance(release_id, str) or not release_id.strip():
        raise ValueError("release_id must be non-empty")
    return CodebookRelease(release_id, None, None, codec)


def extend_release(
    parent: CodebookRelease,
    *,
    release_id: str,
    version: str,
    additions: Sequence[InformationUnit | Mapping[str, object]],
) -> CodebookRelease:
    """Create an append-only child release; never renumber or rewrite parents."""
    if not isinstance(parent, CodebookRelease):
        raise TypeError("parent must be a CodebookRelease")
    if not isinstance(release_id, str) or not release_id.strip():
        raise ValueError("release_id must be non-empty")
    if release_id == parent.release_id:
        raise ValueError("child release must have a new release_id")
    new_entries = [
        item if isinstance(item, InformationUnit) else InformationUnit(**item)
        for item in additions
    ]
    old_by_surface = {item.surface: item for item in parent.codec.entries}
    old_by_code = {item.code: item for item in parent.codec.entries}
    for item in new_entries:
        if item.surface in old_by_surface:
            raise ValueError(f"extension cannot rewrite existing surface: {item.surface!r}")
        if item.code in old_by_code:
            raise ValueError(f"extension cannot reuse existing code: {item.code}")
        old_by_surface[item.surface] = item
        old_by_code[item.code] = item
    child_codec = FixedWidthNaturalLanguageCodec(
        [*parent.codec.entries, *new_entries], version=version
    )
    # Explicitly verify all old records remain identical after normalization.
    child_by_code = {item.code: item for item in child_codec.entries}
    for code, old_item in {
        item.code: item for item in parent.codec.entries
    }.items():
        if child_by_code.get(code) != old_item:
            raise RuntimeError(f"append-only invariant failed for code {code}")
    return CodebookRelease(
        release_id=release_id,
        parent_release_id=parent.release_id,
        parent_digest=parent.digest,
        codec=child_codec,
    )


def verify_release_chain(parent: CodebookRelease, child: CodebookRelease) -> bool:
    if child.parent_release_id != parent.release_id or child.parent_digest != parent.digest:
        return False
    parent_by_code = {item.code: item for item in parent.codec.entries}
    child_by_code = {item.code: item for item in child.codec.entries}
    return all(child_by_code.get(code) == item for code, item in parent_by_code.items())


def verify_checkpoint_binding(release: CodebookRelease, binding: Mapping[str, object]) -> bool:
    expected = release.checkpoint_binding()
    return all(binding.get(key) == value for key, value in expected.items())


def validate_release_manifest(
    codec: FixedWidthNaturalLanguageCodec,
    manifest: Mapping[str, object],
) -> dict:
    """Validate a serialized release manifest against its exact codec.

    This proves internal consistency and binds a release label to the codec
    digest. It does not authenticate who published the manifest or prove the
    ancestry of a parent release unless the parent manifest is independently
    supplied and verified.
    """
    if not isinstance(codec, FixedWidthNaturalLanguageCodec):
        raise TypeError("codec must be a FixedWidthNaturalLanguageCodec")
    if not isinstance(manifest, Mapping):
        raise TypeError("codebook release manifest must be a mapping")
    required = {
        "registry_schema", "release_id", "parent_release_id", "parent_digest",
        "codebook_schema", "codebook_version", "codebook_digest", "entry_count",
    }
    if set(manifest) != required:
        raise ValueError("codebook release manifest fields do not match registry schema")
    release_id = manifest.get("release_id")
    if not isinstance(release_id, str) or not release_id.strip():
        raise ValueError("codebook release manifest release_id must be non-empty")
    parent_id, parent_digest = manifest.get("parent_release_id"), manifest.get("parent_digest")
    if (parent_id is None) != (parent_digest is None):
        raise ValueError("codebook release parent identity and digest must both be present or absent")
    if parent_id is not None:
        if not isinstance(parent_id, str) or not parent_id.strip():
            raise ValueError("codebook release parent_release_id must be non-empty")
        if not isinstance(parent_digest, str) or len(parent_digest) != 64 or any(c not in "0123456789abcdef" for c in parent_digest):
            raise ValueError("codebook release parent_digest must be a lowercase SHA-256 digest")
    if manifest.get("registry_schema") != "adgi-codebook-registry-v1":
        raise ValueError("unsupported codebook registry schema")
    if manifest.get("codebook_schema") != SCHEMA:
        raise ValueError("codebook release schema does not match codec")
    if manifest.get("codebook_version") != codec.version:
        raise ValueError("codebook release version does not match codec")
    if manifest.get("codebook_digest") != codec.codebook_sha256:
        raise ValueError("codebook release digest does not match codec")
    count = manifest.get("entry_count")
    if isinstance(count, bool) or not isinstance(count, int) or count != len(codec.entries):
        raise ValueError("codebook release entry_count does not match codec")
    return dict(manifest)


def checkpoint_release_binding(
    codec: FixedWidthNaturalLanguageCodec,
    manifest: Mapping[str, object] | None,
) -> dict | None:
    """Return a canonical, checkpoint-safe binding for an optional release."""
    if manifest is None:
        return None
    validated = validate_release_manifest(codec, manifest)
    encoded = _canonical(validated)
    return {
        "manifest": validated,
        "manifest_sha256": hashlib.sha256(encoded).hexdigest(),
        "codebook_release_id": validated["release_id"],
        "codebook_version": codec.version,
        "codebook_digest": codec.codebook_sha256,
        "code_width_bits": codec.code_width_bits,
    }


def verify_checkpoint_release_binding(
    codec: FixedWidthNaturalLanguageCodec,
    binding: Mapping[str, object] | None,
) -> bool:
    """Verify a checkpoint's embedded release binding against the supplied codec."""
    if binding is None:
        return True
    if not isinstance(binding, Mapping):
        return False
    manifest = binding.get("manifest")
    try:
        expected = checkpoint_release_binding(codec, manifest)
    except (TypeError, ValueError):
        return False
    return dict(binding) == expected


def migrate_adam_optimizer_state(
    old_optimizer,
    new_optimizer,
    old_embedding,
    new_embedding,
    old_output,
    new_output,
    *,
    additional_module_pairs: Sequence[tuple[str, object, object]] = (),
) -> dict:
    """Migrate Adam/AdamW moments by parameter name and stable dictionary code.

    ``additional_module_pairs`` contains (prefix, old_module, new_module)
    triples for unchanged model components such as the Transformer encoder.
    Every parameter owned by either optimizer must be represented by one of
    these module pairs; otherwise migration fails closed rather than silently
    dropping optimizer history.

    The caller constructs the new optimizer over expanded modules using the
    desired parameter groups/hyperparameters. Existing parameter-shaped state
    tensors are copied exactly for unchanged parameters. For dictionary row
    parameters, old rows are copied by stable code identity and new rows receive
    zero moments. Scalar state such as Adam's step counter is copied.
    Unknown state tensor shapes fail closed rather than being guessed.
    """
    import copy
    import torch

    if not isinstance(old_optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        raise TypeError("only torch.optim.Adam and torch.optim.AdamW state migration is supported")
    if not isinstance(new_optimizer, type(old_optimizer)):
        raise TypeError("old and new optimizers must use the same optimizer class")

    old_codes = old_embedding.dictionary_codes.detach().cpu().tolist()
    new_codes = new_embedding.dictionary_codes.detach().cpu().tolist()
    if old_codes != old_output.dictionary_codes.detach().cpu().tolist():
        raise ValueError("old embedding and output code order must match")
    if new_codes != new_output.dictionary_codes.detach().cpu().tolist():
        raise ValueError("new embedding and output code order must match")
    if not set(old_codes).issubset(new_codes):
        raise ValueError("optimizer migration cannot remove existing dictionary codes")

    module_pairs = [
        ("embedding", old_embedding, new_embedding),
        ("output", old_output, new_output),
    ]
    seen_prefixes = {prefix for prefix, _, _ in module_pairs}
    for item in additional_module_pairs:
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise TypeError("additional_module_pairs entries must be (prefix, old_module, new_module)")
        prefix, old_module, new_module = item
        if not isinstance(prefix, str) or not prefix or prefix in seen_prefixes:
            raise ValueError("module prefixes must be non-empty and unique")
        seen_prefixes.add(prefix)
        module_pairs.append((prefix, old_module, new_module))

    old_named = {}
    new_named = {}
    for prefix, old_module, new_module in module_pairs:
        for name, parameter in old_module.named_parameters():
            qualified = f"{prefix}.{name}"
            if qualified in old_named:
                raise ValueError(f"duplicate old optimizer parameter name: {qualified}")
            old_named[qualified] = parameter
        for name, parameter in new_module.named_parameters():
            qualified = f"{prefix}.{name}"
            if qualified in new_named:
                raise ValueError(f"duplicate new optimizer parameter name: {qualified}")
            new_named[qualified] = parameter

    old_optimized = {p for group in old_optimizer.param_groups for p in group["params"]}
    new_optimized = {p for group in new_optimizer.param_groups for p in group["params"]}
    if old_optimized.difference(old_named.values()):
        raise ValueError(
            "old optimizer contains parameters outside the supplied module pairs; "
            "include every optimized module in additional_module_pairs"
        )
    if new_optimized.difference(new_named.values()):
        raise ValueError(
            "new optimizer contains parameters outside the supplied module pairs; "
            "include every optimized module in additional_module_pairs"
        )
    missing = [name for name, p in old_named.items() if p in old_optimized and name not in new_named]
    if missing:
        raise ValueError(f"new model is missing optimizer parameter: {missing[0]}")

    row_parameter_names = {
        "embedding.dictionary_embedding.weight",
        "output.dictionary_head.weight",
        "output.dictionary_head.bias",
    }
    migrated_parameters = 0
    migrated_state_tensors = 0
    for name, old_param in old_named.items():
        if old_param not in old_optimized:
            continue
        new_param = new_named[name]
        if new_param not in new_optimized:
            raise ValueError(f"new optimizer is missing parameter: {name}")
        old_state = old_optimizer.state.get(old_param)
        if not old_state:
            continue
        state_copy = {}
        for state_name, value in old_state.items():
            if not torch.is_tensor(value):
                state_copy[state_name] = copy.deepcopy(value)
                continue
            if value.ndim == 0:
                # Adam/AdamW may intentionally keep the step counter on CPU
                # even when parameters live on an accelerator.
                state_copy[state_name] = value.detach().clone()
            elif tuple(value.shape) == tuple(old_param.shape):
                if tuple(old_param.shape) == tuple(new_param.shape):
                    state_copy[state_name] = value.detach().clone().to(
                        device=new_param.device, dtype=value.dtype
                    )
                elif name in row_parameter_names and old_param.ndim >= 1:
                    if value.shape[0] != len(old_codes) or new_param.shape[0] != len(new_codes):
                        raise ValueError(f"unexpected optimizer row-state shape for {name}")
                    expanded = torch.zeros(
                        tuple(new_param.shape), device=new_param.device, dtype=value.dtype
                    )
                    new_pos = {code: index for index, code in enumerate(new_codes)}
                    for old_index, code in enumerate(old_codes):
                        expanded[new_pos[code]].copy_(value[old_index].to(new_param.device))
                    state_copy[state_name] = expanded
                else:
                    raise ValueError(f"cannot safely expand optimizer state for {name}")
            else:
                raise ValueError(
                    f"unsupported optimizer state tensor shape for {name}.{state_name}: "
                    f"{tuple(value.shape)}"
                )
            migrated_state_tensors += 1
        new_optimizer.state[new_param] = state_copy
        migrated_parameters += 1

    return {
        "migrated_parameters": migrated_parameters,
        "migrated_state_tensors": migrated_state_tensors,
        "new_code_rows_zero_initialized": len(new_codes) - len(old_codes),
        "optimizer": type(old_optimizer).__name__,
    }



def migrate_native_code_language_model(
    parent: CodebookRelease,
    child: CodebookRelease,
    old_model,
    *,
    strategy: str = "mean",
    position_decay: float = 0.5,
):
    """Expand the actual ADGI native Transformer without changing old-code behavior.

    The new dictionary rows are initialized from their parent-code composition
    and remain inactive in the conditional dictionary output until explicitly
    activated. All non-row model state is copied exactly. Optimizer state is
    intentionally not migrated by this function.
    """
    import torch
    from .native_code_transformer import ADGINativeCodeLanguageModel

    if not verify_release_chain(parent, child):
        raise ValueError("parent/child codebook release chain is invalid")
    if strategy not in {"mean", "position_weighted"}:
        raise ValueError("strategy must be 'mean' or 'position_weighted'")
    if isinstance(position_decay, bool) or not isinstance(position_decay, (int, float)):
        raise ValueError("position_decay must be a finite number in (0, 1]")
    if not math.isfinite(float(position_decay)) or not 0.0 < float(position_decay) <= 1.0:
        raise ValueError("position_decay must be a finite number in (0, 1]")
    if not isinstance(old_model, ADGINativeCodeLanguageModel):
        raise TypeError("old_model must be an ADGINativeCodeLanguageModel")

    parent_codes = sorted(entry.code for entry in parent.codec.entries)
    child_codes = sorted(entry.code for entry in child.codec.entries)
    old_embedding = old_model.encoder.code_embedding
    old_objective = old_model.objective
    if old_embedding.dictionary_codes.detach().cpu().tolist() != parent_codes:
        raise ValueError("parent codec does not match native model embedding dictionary")
    if old_objective.dictionary_codes.detach().cpu().tolist() != parent_codes:
        raise ValueError("parent codec does not match native model objective dictionary")
    if not hasattr(old_objective, "active_dictionary_mask"):
        raise ValueError("native model objective does not support explicit dictionary activation")

    layers = old_model.encoder.transformer.layers
    if not layers:
        raise ValueError("native model must contain at least one Transformer layer")
    first_layer = layers[0]
    model_config = {
        "d_model": old_model.encoder.d_model,
        "n_heads": first_layer.self_attn.num_heads,
        "n_layers": len(layers),
        "ff_dim": first_layer.linear1.out_features,
        "dropout": float(first_layer.dropout.p),
        "max_sequence_length": old_model.encoder.max_sequence_length,
        "causal": old_model.encoder.causal,
    }
    if model_config["causal"] is not True:
        raise ValueError("native next-code model migration requires a causal encoder")
    first_parameter = next(old_model.parameters())
    device, dtype = first_parameter.device, first_parameter.dtype
    new_model = ADGINativeCodeLanguageModel(
        dictionary_codes=child_codes, **model_config
    ).to(device=device, dtype=dtype)

    old_state = old_model.state_dict()
    new_state = new_model.state_dict()
    row_keys = {
        "encoder.code_embedding.dictionary_codes",
        "encoder.code_embedding.dictionary_embedding.weight",
        "objective.dictionary_codes",
        "objective.dictionary.weight",
        "objective.dictionary.bias",
        "objective.active_dictionary_mask",
    }
    for key, old_value in old_state.items():
        if key in row_keys:
            continue
        if key not in new_state or new_state[key].shape != old_value.shape:
            raise ValueError(f"native model non-dictionary state cannot be migrated exactly: {key}")
        new_state[key] = old_value.detach().clone().to(
            device=new_state[key].device, dtype=new_state[key].dtype
        )

    old_positions = {code: index for index, code in enumerate(parent_codes)}
    new_positions = {code: index for index, code in enumerate(child_codes)}
    new_state["encoder.code_embedding.dictionary_codes"] = torch.tensor(
        child_codes, dtype=torch.long, device=device
    )
    new_state["objective.dictionary_codes"] = torch.tensor(
        child_codes, dtype=torch.long, device=device
    )

    old_active_mask = old_objective.active_dictionary_mask.detach().cpu().tolist()
    if len(old_active_mask) != len(parent_codes):
        raise ValueError("native model active dictionary mask does not match parent codebook")
    active_codes = [
        code for code, is_active in zip(parent_codes, old_active_mask) if bool(is_active)
    ]
    new_active_mask = torch.zeros(len(child_codes), dtype=torch.bool, device=device)
    if active_codes:
        active_indices = torch.tensor(
            [new_positions[code] for code in active_codes], dtype=torch.long, device=device
        )
        new_active_mask[active_indices] = True
    new_state["objective.active_dictionary_mask"] = new_active_mask

    old_embedding_rows = old_embedding.dictionary_embedding.weight.detach()
    new_embedding_rows = new_model.encoder.code_embedding.dictionary_embedding.weight.detach().clone()
    old_output_weight = old_objective.dictionary.weight.detach()
    old_output_bias = old_objective.dictionary.bias.detach()
    new_output_weight = new_model.objective.dictionary.weight.detach().clone()
    new_output_bias = new_model.objective.dictionary.bias.detach().clone()

    with torch.no_grad():
        for code, old_index in old_positions.items():
            new_index = new_positions[code]
            new_embedding_rows[new_index].copy_(old_embedding_rows[old_index])
            new_output_weight[new_index].copy_(old_output_weight[old_index])
            new_output_bias[new_index].copy_(old_output_bias[old_index])

        added_entries = [entry for entry in child.codec.entries if entry.code not in old_positions]
        for entry in added_entries:
            constituent_codes = parent.codec.encode(
                entry.surface, add_bos=False, add_eos=False
            )
            if not constituent_codes:
                raise ValueError(f"new code {entry.code} has no parent-code composition")
            code_tensor = torch.tensor(constituent_codes, dtype=torch.long, device=device)
            vectors = old_embedding(code_tensor)
            if strategy == "mean":
                weights = torch.full(
                    (len(constituent_codes),), 1.0 / len(constituent_codes),
                    dtype=vectors.dtype, device=device,
                )
            else:
                weights = torch.pow(
                    torch.as_tensor(position_decay, dtype=vectors.dtype, device=device),
                    torch.arange(len(constituent_codes), dtype=vectors.dtype, device=device),
                )
                weights = weights / weights.sum()
            target_row = new_positions[entry.code]
            new_embedding_rows[target_row].copy_((vectors * weights.unsqueeze(-1)).sum(dim=0))

            dictionary_parts = [
                (position, old_positions[code])
                for position, code in enumerate(constituent_codes)
                if code in old_positions
            ]
            if dictionary_parts:
                rows = [row for _, row in dictionary_parts]
                output_weights = weights[
                    torch.tensor([position for position, _ in dictionary_parts], device=device)
                ]
                output_weights = output_weights / output_weights.sum()
                new_output_weight[target_row].copy_(
                    (old_output_weight[rows] * output_weights.unsqueeze(-1)).sum(dim=0)
                )
                new_output_bias[target_row].copy_(
                    (old_output_bias[rows] * output_weights).sum(dim=0)
                )
            elif parent_codes:
                new_output_weight[target_row].copy_(old_output_weight.mean(dim=0))
                new_output_bias[target_row].copy_(old_output_bias.mean(dim=0))
            else:
                new_output_weight[target_row].zero_()
                new_output_bias[target_row].zero_()

    new_state["encoder.code_embedding.dictionary_embedding.weight"] = new_embedding_rows
    new_state["objective.dictionary.weight"] = new_output_weight
    new_state["objective.dictionary.bias"] = new_output_bias
    new_model.load_state_dict(new_state, strict=True)
    new_model.train(old_model.training)

    return new_model, {
        "parent_release_id": parent.release_id,
        "child_release_id": child.release_id,
        "parent_codebook_digest": parent.digest,
        "child_codebook_digest": child.digest,
        "old_dictionary_size": len(parent_codes),
        "new_dictionary_size": len(child_codes),
        "preserved_existing_codes": len(parent_codes),
        "added_dictionary_codes": [entry.code for entry in added_entries],
        "new_dictionary_codes_inactive": [entry.code for entry in added_entries],
        "active_dictionary_codes_preserved": active_codes,
        "initialization": f"{strategy}_parent_code_composition",
        "position_decay": float(position_decay) if strategy == "position_weighted" else None,
        "optimizer_state_migrated": False,
    }


def migrate_native_adam_optimizer_state(
    old_optimizer,
    new_optimizer,
    old_model,
    new_model,
) -> dict:
    """Migrate Adam/AdamW state across a native Transformer codebook expansion.

    Parameter identity is matched by full model parameter name. Dictionary
    embedding and conditional-output moments are copied by stable code ID;
    newly added rows receive zero moments. All other parameter state must keep
    its exact shape. The caller must construct the new optimizer with the same
    parameter-group layout and hyperparameters.
    """
    import copy
    import torch

    if not isinstance(old_optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        raise TypeError("only torch.optim.Adam and torch.optim.AdamW state migration is supported")
    if not isinstance(new_optimizer, type(old_optimizer)):
        raise TypeError("old and new optimizers must use the same optimizer class")

    old_codes = old_model.encoder.code_embedding.dictionary_codes.detach().cpu().tolist()
    new_codes = new_model.encoder.code_embedding.dictionary_codes.detach().cpu().tolist()
    if old_model.objective.dictionary_codes.detach().cpu().tolist() != old_codes:
        raise ValueError("old native model embedding and objective codebooks disagree")
    if new_model.objective.dictionary_codes.detach().cpu().tolist() != new_codes:
        raise ValueError("new native model embedding and objective codebooks disagree")
    if not set(old_codes).issubset(new_codes):
        raise ValueError("native optimizer migration cannot remove dictionary codes")

    old_named = dict(old_model.named_parameters())
    new_named = dict(new_model.named_parameters())
    old_optimized = {parameter for group in old_optimizer.param_groups for parameter in group["params"]}
    new_optimized = {parameter for group in new_optimizer.param_groups for parameter in group["params"]}
    if old_optimized.difference(old_named.values()):
        raise ValueError("old optimizer contains parameters outside the native model")
    if new_optimized.difference(new_named.values()):
        raise ValueError("new optimizer contains parameters outside the native model")
    if len(old_optimizer.param_groups) != len(new_optimizer.param_groups):
        raise ValueError("native optimizer parameter-group count mismatch")

    for old_group, new_group in zip(old_optimizer.param_groups, new_optimizer.param_groups):
        old_parameters = old_group.get("params", [])
        new_parameters = new_group.get("params", [])
        if len(old_parameters) != len(new_parameters):
            raise ValueError("native optimizer parameter-group layout mismatch")
        old_names = [next((name for name, value in old_named.items() if value is parameter), None) for parameter in old_parameters]
        new_names = [next((name for name, value in new_named.items() if value is parameter), None) for parameter in new_parameters]
        if old_names != new_names:
            raise ValueError("native optimizer parameter order changed during migration")
        old_options = {key: value for key, value in old_group.items() if key != "params"}
        new_options = {key: value for key, value in new_group.items() if key != "params"}
        if old_options != new_options:
            raise ValueError("native optimizer hyperparameters changed during migration")

    row_parameters = {
        "encoder.code_embedding.dictionary_embedding.weight",
        "objective.dictionary.weight",
        "objective.dictionary.bias",
    }
    new_positions = {code: index for index, code in enumerate(new_codes)}
    migrated_parameters = 0
    migrated_state_tensors = 0
    zeroed_new_rows = 0
    staged_optimizer_states = []

    for name, old_parameter in old_named.items():
        if old_parameter not in old_optimized:
            continue
        new_parameter = new_named.get(name)
        if new_parameter is None or new_parameter not in new_optimized:
            raise ValueError(f"new optimizer is missing native parameter: {name}")
        old_state = old_optimizer.state.get(old_parameter)
        if not old_state:
            continue
        copied_state = {}
        for state_name, value in old_state.items():
            if not torch.is_tensor(value):
                copied_state[state_name] = copy.deepcopy(value)
                continue
            if value.ndim == 0:
                # Preserve Adam's CPU step counter when capturable=False.
                copied_state[state_name] = value.detach().clone()
            elif tuple(value.shape) == tuple(old_parameter.shape) and tuple(old_parameter.shape) == tuple(new_parameter.shape):
                copied_state[state_name] = value.detach().clone().to(
                    device=new_parameter.device, dtype=value.dtype
                )
            elif name in row_parameters and tuple(value.shape) == tuple(old_parameter.shape):
                if old_parameter.shape[0] != len(old_codes) or new_parameter.shape[0] != len(new_codes):
                    raise ValueError(f"unexpected native optimizer row-state shape for {name}")
                expanded = torch.zeros(
                    tuple(new_parameter.shape), device=new_parameter.device, dtype=value.dtype
                )
                for old_index, code in enumerate(old_codes):
                    expanded[new_positions[code]].copy_(value[old_index].to(new_parameter.device))
                copied_state[state_name] = expanded
                zeroed_new_rows += len(new_codes) - len(old_codes)
            else:
                raise ValueError(
                    f"unsupported native optimizer state tensor shape for {name}.{state_name}"
                )
            migrated_state_tensors += 1
        staged_optimizer_states.append((new_parameter, copied_state))
        migrated_parameters += 1

    # Commit only after every parameter and every state tensor has validated.
    # A rejected migration therefore leaves the destination optimizer untouched.
    for new_parameter, copied_state in staged_optimizer_states:
        new_optimizer.state[new_parameter] = copied_state

    return {
        "optimizer": type(old_optimizer).__name__,
        "migrated_parameters": migrated_parameters,
        "migrated_state_tensors": migrated_state_tensors,
        "new_code_rows_zero_initialized": len(new_codes) - len(old_codes),
        "zeroed_optimizer_state_rows": zeroed_new_rows,
        "parameter_identity": "full-model-parameter-name",
    }

def _native_model_state_digest(model) -> str:
    """Hash a model state by sorted tensor names, dtypes, shapes, and bytes."""
    import hashlib
    import torch

    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if not torch.is_tensor(value):
            raise TypeError(f"native model state entry must be a tensor: {name}")
        # Clone to ensure an offset-zero, tightly sized storage, then use
        # PyTorch's storage bytes directly (NumPy is not a runtime dependency).
        tensor = value.detach().cpu().contiguous().clone()
        digest.update(name.encode("utf-8") + bytes([0]))
        digest.update(str(tensor.dtype).encode("ascii") + bytes([0]))
        digest.update(_canonical(list(tensor.shape)) + bytes([0]))
        digest.update(bytes(tensor.untyped_storage()))
    return digest.hexdigest()


def _native_optimizer_state_digest(optimizer, model) -> str:
    """Hash Adam(/W) state by stable full-model parameter names."""
    import hashlib
    import torch

    named = dict(model.named_parameters())
    reverse = {id(parameter): name for name, parameter in named.items()}
    digest = hashlib.sha256()
    for group_index, group in enumerate(optimizer.param_groups):
        digest.update(_canonical({"group_index": group_index, "parameter_count": len(group["params"])}))
        for parameter in group["params"]:
            name = reverse.get(id(parameter))
            if name is None:
                raise ValueError("optimizer contains a parameter outside the native model")
            digest.update(name.encode("utf-8") + bytes([0]))
            state = optimizer.state.get(parameter, {})
            for state_name, value in sorted(state.items()):
                digest.update(state_name.encode("utf-8") + bytes([0]))
                if torch.is_tensor(value):
                    tensor = value.detach().cpu().contiguous().clone()
                    digest.update(str(tensor.dtype).encode("ascii") + bytes([0]))
                    digest.update(_canonical(list(tensor.shape)) + bytes([0]))
                    digest.update(bytes(tensor.untyped_storage()))
                else:
                    digest.update(_canonical(value))
                digest.update(bytes([0]))
    return digest.hexdigest()

def migrate_native_code_training_state(
    parent: CodebookRelease,
    child: CodebookRelease,
    old_model,
    old_optimizer,
    *,
    strategy: str = "mean",
    position_decay: float = 0.5,
) -> tuple[object, object, dict]:
    """Build a complete in-memory model+Adam(/W) migration as one transaction.

    The source model and optimizer are never mutated. The destination model and
    optimizer are returned only after both migrations validate completely.
    The returned manifest binds parent/child releases and source/destination
    model-state digests. Callers must persist the returned objects and manifest
    together using their checkpoint's atomic-write protocol.
    """
    import copy
    import torch

    new_model, model_report = migrate_native_code_language_model(
        parent, child, old_model, strategy=strategy,
        position_decay=position_decay,
    )
    if not isinstance(old_optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        raise TypeError("only torch.optim.Adam and torch.optim.AdamW state migration is supported")
    old_named = dict(old_model.named_parameters())
    new_named = dict(new_model.named_parameters())
    parameter_groups = []
    for group in old_optimizer.param_groups:
        new_group = {
            key: copy.deepcopy(value)
            for key, value in group.items()
            if key != "params"
        }
        mapped = []
        for parameter in group["params"]:
            name = next((name for name, value in old_named.items() if value is parameter), None)
            if name is None or name not in new_named:
                raise ValueError("old optimizer contains parameters outside the native model")
            mapped.append(new_named[name])
        new_group["params"] = mapped
        parameter_groups.append(new_group)
    new_optimizer = type(old_optimizer)(parameter_groups)
    optimizer_report = migrate_native_adam_optimizer_state(
        old_optimizer, new_optimizer, old_model, new_model,
    )
    manifest = {
        "schema": "adgi-native-code-training-migration-v1",
        "parent_release_id": parent.release_id,
        "parent_codebook_digest": parent.digest,
        "child_release_id": child.release_id,
        "child_codebook_digest": child.digest,
        "source_model_state_sha256": _native_model_state_digest(old_model),
        "destination_model_state_sha256": _native_model_state_digest(new_model),
        "source_optimizer_state_sha256": _native_optimizer_state_digest(old_optimizer, old_model),
        "destination_optimizer_state_sha256": _native_optimizer_state_digest(new_optimizer, new_model),
        "model_migration": model_report,
        "optimizer_migration": optimizer_report,
        "optimizer_state_migrated": True,
        "persistence": "caller-must-atomically-persist-model-optimizer-and-manifest",
    }
    import hashlib
    manifest["manifest_payload_sha256"] = hashlib.sha256(_canonical(manifest)).hexdigest()
    return new_model, new_optimizer, manifest

def extract_expression_context_vectors(
    parent: CodebookRelease,
    child: CodebookRelease,
    corpus_hidden_states: Sequence[tuple[str, object]],
    *,
    max_occurrences_per_code: int | None = None,
) -> dict:
    """Pool parent-model hidden states over every occurrence of each new surface.

    Each record is (raw_text, hidden_states), where hidden_states has shape
    [sequence_length, d_model] and is aligned with
    parent.codec.encode_with_offsets(raw_text, add_bos=True, add_eos=False).
    Character offsets are used to pool all parent code units overlapping each
    occurrence. Overlapping text occurrences are retained. The caller must
    generate hidden states with the frozen parent model and matching release.
    """
    import torch

    if not verify_release_chain(parent, child):
        raise ValueError("parent/child codebook release chain is invalid")
    if max_occurrences_per_code is not None and (
        isinstance(max_occurrences_per_code, bool)
        or not isinstance(max_occurrences_per_code, int)
        or max_occurrences_per_code < 1
    ):
        raise ValueError("max_occurrences_per_code must be a positive integer or None")
    old_codes = {entry.code for entry in parent.codec.entries}
    additions = [entry for entry in child.codec.entries if entry.code not in old_codes]
    collected = {entry.code: [] for entry in additions}
    for text, hidden_states in corpus_hidden_states:
        if not isinstance(text, str):
            raise TypeError("corpus text must be a string")
        states = torch.as_tensor(hidden_states)
        if states.ndim == 3 and states.shape[0] == 1:
            states = states[0]
        if states.ndim != 2:
            raise ValueError("hidden states must have shape [sequence_length, d_model]")
        aligned = parent.codec.encode_with_offsets(text, add_bos=True, add_eos=False)
        if states.shape[0] != len(aligned):
            raise ValueError("hidden-state sequence length does not match parent-codec alignment")
        for entry in additions:
            # The cap is global across the complete corpus, not per document.
            if (
                max_occurrences_per_code is not None
                and len(collected[entry.code]) >= max_occurrences_per_code
            ):
                continue
            surface = entry.surface
            start = 0
            while True:
                occurrence_start = text.find(surface, start)
                if occurrence_start < 0:
                    break
                occurrence_end = occurrence_start + len(surface)
                positions = [
                    index for index, (_, span_start, span_end) in enumerate(aligned)
                    if span_end > span_start and span_start < occurrence_end and span_end > occurrence_start
                ]
                if positions:
                    index_tensor = torch.tensor(positions, dtype=torch.long, device=states.device)
                    collected[entry.code].append(states.index_select(0, index_tensor).mean(dim=0).detach().cpu())
                start = occurrence_start + 1
                if max_occurrences_per_code is not None and len(collected[entry.code]) >= max_occurrences_per_code:
                    break
    return {
        code: torch.stack(vectors, dim=0)
        for code, vectors in collected.items() if vectors
    }


def initialize_new_dictionary_rows_from_contexts(
    old_embedding,
    new_embedding,
    parent: CodebookRelease,
    child: CodebookRelease,
    context_vectors: Mapping[int, object],
    *,
    aggregation: str = "mean",
    min_occurrences: int = 2,
) -> dict:
    """Initialize new input rows from parent-model contextual span states.

    context_vectors maps each new stable code to occurrence vectors with shape
    [occurrences, d_model]. A separate corpus/alignment pipeline must supply
    verified span vectors; this helper does not infer token boundaries.
    Only newly added input embedding rows are modified.
    """
    import torch

    if not verify_release_chain(parent, child):
        raise ValueError("parent/child codebook release chain is invalid")
    if aggregation not in {"mean", "median"}:
        raise ValueError("aggregation must be 'mean' or 'median'")
    if isinstance(min_occurrences, bool) or not isinstance(min_occurrences, int) or min_occurrences < 1:
        raise ValueError("min_occurrences must be a positive integer")
    old_codes = old_embedding.dictionary_codes.detach().cpu().tolist()
    new_codes = new_embedding.dictionary_codes.detach().cpu().tolist()
    if not set(old_codes).issubset(new_codes):
        raise ValueError("context initialization cannot remove existing dictionary codes")
    if new_codes != sorted(entry.code for entry in child.codec.entries):
        raise ValueError("new embedding does not match child codebook")

    old_set = set(old_codes)
    additions = [entry for entry in child.codec.entries if entry.code not in old_set]
    new_positions = {code: index for index, code in enumerate(new_codes)}
    initialized, skipped, norms, counts = [], {}, {}, {}
    with torch.no_grad():
        for entry in additions:
            raw = context_vectors.get(entry.code)
            if raw is None:
                skipped[entry.code] = "missing_context_vectors"
                continue
            vectors = torch.as_tensor(
                raw, device=new_embedding.dictionary_embedding.weight.device,
                dtype=new_embedding.dictionary_embedding.weight.dtype,
            )
            if vectors.ndim != 2 or vectors.shape[1] != new_embedding.d_model:
                raise ValueError(
                    f"context vectors for code {entry.code} must have shape [N, {new_embedding.d_model}]"
                )
            if vectors.shape[0] < min_occurrences:
                skipped[entry.code] = f"insufficient_occurrences:{vectors.shape[0]}"
                continue
            if not bool(torch.isfinite(vectors).all().item()):
                raise ValueError(f"context vectors for code {entry.code} contain non-finite values")
            center = vectors.mean(dim=0) if aggregation == "mean" else vectors.median(dim=0).values
            new_embedding.dictionary_embedding.weight[new_positions[entry.code]].copy_(center)
            initialized.append(entry.code)
            counts[entry.code] = int(vectors.shape[0])
            norms[entry.code] = float(torch.linalg.vector_norm(center).item())

    return {
        "initialized_codes": initialized,
        "skipped_codes": skipped,
        "occurrence_counts": counts,
        "aggregation": aggregation,
        "initialization": "parent_model_context_state",
        "embedding_norms": norms,
        "output_rows_modified": False,
    }


def initialize_new_dictionary_rows_from_composition(
    old_embedding,
    new_embedding,
    old_output,
    new_output,
    parent: CodebookRelease,
    child: CodebookRelease,
    *,
    strategy: str = "mean",
    position_decay: float = 0.5,
) -> dict:
    """Initialize newly added rows from parent-code composition.

    mean is permutation-invariant. position_weighted applies normalized
    geometric positional weighting so reversing constituents can change the
    initialization. This is a deterministic warm-start heuristic, not a
    learned semantic composition function.
    """
    import torch

    if strategy not in {"mean", "position_weighted"}:
        raise ValueError("strategy must be 'mean' or 'position_weighted'")
    if isinstance(position_decay, bool) or not isinstance(position_decay, (int, float)):
        raise TypeError("position_decay must be numeric")
    if not 0.0 < float(position_decay) <= 1.0:
        raise ValueError("position_decay must be in (0, 1]")

    if not verify_release_chain(parent, child):
        raise ValueError("parent/child codebook release chain is invalid")
    old_codes = old_embedding.dictionary_codes.detach().cpu().tolist()
    if old_codes != old_output.dictionary_codes.detach().cpu().tolist():
        raise ValueError("old embedding and output code order must match")
    child_codes = [item.code for item in child.codec.entries]
    if sorted(child_codes) != new_embedding.dictionary_codes.detach().cpu().tolist():
        raise ValueError("new embedding does not match child codebook")
    if child_codes != sorted(child_codes):
        child_codes = sorted(child_codes)
    if child_codes != new_output.dictionary_codes.detach().cpu().tolist():
        raise ValueError("new output head does not match child codebook")
    if new_embedding.d_model != old_embedding.d_model:
        raise ValueError("embedding dimensions differ")
    if new_output.kind_head.in_features != old_output.kind_head.in_features:
        raise ValueError("output hidden dimensions differ")

    old_pos = {code: index for index, code in enumerate(old_codes)}
    new_pos = {code: index for index, code in enumerate(child_codes)}
    old_entry_codes = set(old_codes)
    additions = [entry for entry in child.codec.entries if entry.code not in old_entry_codes]
    if not additions:
        return {"initialized_codes": [], "composition_lengths": {}}

    with torch.no_grad():
        for entry in additions:
            parts = parent.codec.encode(entry.surface, add_bos=False, add_eos=False)
            if not parts:
                raise ValueError(f"new expression has empty parent-code composition: {entry.surface!r}")
            part_tensor = torch.tensor(
                parts, dtype=torch.long,
                device=old_embedding.dictionary_embedding.weight.device,
            )
            constituent_vectors = old_embedding(part_tensor)
            if strategy == "mean":
                weights = torch.ones(
                    len(parts), device=constituent_vectors.device,
                    dtype=constituent_vectors.dtype,
                )
            else:
                weights = torch.pow(
                    torch.as_tensor(position_decay, device=constituent_vectors.device,
                                    dtype=constituent_vectors.dtype),
                    torch.arange(len(parts), device=constituent_vectors.device,
                                 dtype=constituent_vectors.dtype),
                )
            weights = weights / weights.sum()
            composed = (constituent_vectors * weights.unsqueeze(-1)).sum(dim=0)
            target_row = new_pos[entry.code]
            new_embedding.dictionary_embedding.weight[target_row].copy_(composed)

            constituent_positions = [
                (position, old_pos[code])
                for position, code in enumerate(parts) if code in old_pos
            ]
            if constituent_positions:
                rows = [row for _, row in constituent_positions]
                output_weights = weights[
                    torch.tensor([position for position, _ in constituent_positions],
                                 device=weights.device)
                ]
                output_weights = output_weights / output_weights.sum()
                output_weight = (
                    old_output.dictionary_head.weight[rows]
                    * output_weights.unsqueeze(-1)
                ).sum(dim=0)
                output_bias = (
                    old_output.dictionary_head.bias[rows] * output_weights
                ).sum(dim=0)
            elif old_codes:
                output_weight = old_output.dictionary_head.weight.mean(dim=0)
                output_bias = old_output.dictionary_head.bias.mean(dim=0)
            else:
                output_weight = torch.zeros_like(new_output.dictionary_head.weight[target_row])
                output_bias = torch.zeros_like(new_output.dictionary_head.bias[target_row])
            new_output.dictionary_head.weight[target_row].copy_(output_weight)
            new_output.dictionary_head.bias[target_row].copy_(output_bias)

    return {
        "initialized_codes": [entry.code for entry in additions],
        "composition_lengths": {
            entry.code: len(parent.codec.encode(entry.surface, add_bos=False, add_eos=False))
            for entry in additions
        },
        "initialization": f"{strategy}_parent_code_embedding_and_output_rows",
        "position_decay": float(position_decay) if strategy == "position_weighted" else None,
    }


def migrate_dictionary_model_rows(old_embedding, old_output, new_dictionary_codes):
    """Expand dictionary rows while copying every old code's parameters exactly.

    Returns fresh modules and a migration report. Optimizer state is deliberately
    not migrated: callers must reset or explicitly migrate optimizer moments.
    """
    import torch
    from .natural_language_model_interface import FixedWidthCodeEmbedding, FixedWidthCodeOutputHead

    new_codes = list(new_dictionary_codes)
    if any(isinstance(code, bool) or not isinstance(code, int) for code in new_codes):
        raise TypeError("new dictionary codes must be integers")
    if any(code < DICTIONARY_CODE_BASE or code > UINT32_MAX for code in new_codes):
        raise ValueError("new dictionary code outside reserved dictionary range")
    if len(new_codes) != len(set(new_codes)):
        raise ValueError("new dictionary codes must be unique")
    # Module constructors sort code IDs internally; migration indices must use
    # that exact canonical order or weights can be silently attached to wrong IDs.
    new_codes.sort()
    if old_embedding.dictionary_codes.numel() != old_output.dictionary_codes.numel():
        raise ValueError("old embedding and output codebooks disagree")
    old_codes = old_embedding.dictionary_codes.detach().cpu().tolist()
    if old_codes != old_output.dictionary_codes.detach().cpu().tolist():
        raise ValueError("old embedding and output code order must match")
    if not set(old_codes).issubset(new_codes):
        raise ValueError("migration cannot remove or renumber existing dictionary codes")

    d_model = old_embedding.d_model
    if old_output.kind_head.in_features != d_model:
        raise ValueError("embedding and output hidden dimensions differ")
    new_embedding = FixedWidthCodeEmbedding(new_codes, d_model).to(
        device=old_embedding.dictionary_embedding.weight.device,
        dtype=old_embedding.dictionary_embedding.weight.dtype,
    )
    new_output = FixedWidthCodeOutputHead(new_codes, d_model).to(
        device=old_output.kind_head.weight.device,
        dtype=old_output.kind_head.weight.dtype,
    )

    with torch.no_grad():
        old_pos = {code: index for index, code in enumerate(old_codes)}
        for new_index, code in enumerate(new_codes):
            if code in old_pos:
                new_embedding.dictionary_embedding.weight[new_index].copy_(
                    old_embedding.dictionary_embedding.weight[old_pos[code]]
                )
                new_output.dictionary_head.weight[new_index].copy_(
                    old_output.dictionary_head.weight[old_pos[code]]
                )
                new_output.dictionary_head.bias[new_index].copy_(
                    old_output.dictionary_head.bias[old_pos[code]]
                )
        for name in (
            "special_embedding", "unicode_high_embedding",
            "unicode_mid_embedding", "unicode_low_embedding",
        ):
            getattr(new_embedding, name).load_state_dict(getattr(old_embedding, name).state_dict())
        for name in (
            "kind_head", "special_head", "unicode_high_head",
            "unicode_mid_head", "unicode_low_head",
        ):
            getattr(new_output, name).load_state_dict(getattr(old_output, name).state_dict())
        # Preserve the parent's output support: newly registered rows are
        # present but masked until an explicit activation decision.
        new_output.set_active_dictionary_codes(old_codes)

    return new_embedding, new_output, {
        "old_dictionary_size": len(old_codes),
        "new_dictionary_size": len(new_codes),
        "added_dictionary_codes": [code for code in new_codes if code not in old_pos],
        "preserved_existing_codes": len(old_codes),
        "optimizer_state_migrated": False,
    }
