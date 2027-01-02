"""End-to-end opt-in migration of a native ADGI checkpoint file."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import uuid
from typing import Mapping

import torch

from .codebook_registry import (
    _native_model_state_digest,
    _native_optimizer_state_digest,
    checkpoint_release_binding,
    migrate_native_code_language_model,
    migrate_native_code_training_state,
    verify_checkpoint_release_binding,
)
from .native_code_checkpoint_bundle import (
    MIGRATION_SCHEMA,
    publish_checkpoint_bundle,
)


def _same_tree(left, right) -> bool:
    if torch.is_tensor(left) and torch.is_tensor(right):
        return left.dtype == right.dtype and tuple(left.shape) == tuple(right.shape) and torch.equal(left.detach().cpu(), right.detach().cpu())
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(_same_tree(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_same_tree(a, b) for a, b in zip(left, right))
    return left == right


def _optimizer_from_checkpoint(optimizer, model, state_dict):
    named = dict(model.named_parameters())
    groups = []
    for group in optimizer.param_groups:
        new_group = {key: copy.deepcopy(value) for key, value in group.items() if key != "params"}
        mapped = []
        for parameter in group["params"]:
            name = next((name for name, value in named.items() if value is parameter), None)
            if name is None:
                raise ValueError("optimizer parameter is outside the supplied native model")
            mapped.append(named[name])
        new_group["params"] = mapped
        groups.append(new_group)
    clone = type(optimizer)(groups)
    clone.load_state_dict(copy.deepcopy(state_dict))
    return clone


def migrate_native_checkpoint_file(
    source_checkpoint_path: str | Path,
    parent,
    child,
    old_model,
    old_optimizer,
    destination_root: str | Path,
    *,
    strategy: str = "mean",
    position_decay: float = 0.5,
    expected_current: str | None = None,
    generation_id: str | None = None,
    dry_run: bool = False,
    source_best_checkpoint_path: str | Path | None = None,
) -> dict:
    """Migrate a checkpoint file and optionally publish it as an immutable bundle.

    The caller must construct old_model and old_optimizer from the source
    checkpoint's model_config and optimizer configuration. Their live states
    are checked against the checkpoint before any migration is attempted.
    """
    from .codebook_registry import CodebookRelease, verify_release_chain

    if not isinstance(parent, CodebookRelease) or not isinstance(child, CodebookRelease):
        raise TypeError("parent and child must be CodebookRelease objects")
    if not verify_release_chain(parent, child):
        raise ValueError("parent/child codebook release chain is invalid")
    source_path = Path(source_checkpoint_path)
    source_bytes = source_path.read_bytes()
    source_digest = hashlib.sha256(source_bytes).hexdigest()
    # Load the exact byte snapshot whose digest is recorded. Loading by path
    # after hashing would permit a concurrent replacement between the two reads.
    import io
    checkpoint = torch.load(io.BytesIO(source_bytes), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping) or checkpoint.get("schema") != "adgi-native-code-lm-checkpoint-v1":
        raise ValueError("source is not a supported native ADGI training checkpoint")
    if checkpoint.get("codebook_sha256") != parent.digest:
        raise ValueError("source checkpoint codebook digest does not match parent release")
    if checkpoint.get("codebook_metadata") != parent.codec.to_metadata():
        raise ValueError("source checkpoint codebook metadata does not match parent release")
    if not verify_checkpoint_release_binding(parent.codec, checkpoint.get("codebook_release_binding")):
        raise ValueError("source checkpoint release binding is invalid")
    if not _same_tree(checkpoint.get("model_state"), old_model.state_dict()):
        raise ValueError("supplied source model does not match checkpoint model_state")
    if not isinstance(checkpoint.get("optimizer_state"), Mapping):
        raise ValueError("source checkpoint optimizer_state is missing")
    checkpoint_optimizer = _optimizer_from_checkpoint(
        old_optimizer, old_model, checkpoint["optimizer_state"],
    )
    if not _same_tree(
        checkpoint_optimizer.state_dict()["param_groups"],
        old_optimizer.state_dict()["param_groups"],
    ):
        raise ValueError("supplied source optimizer parameter groups/options do not match checkpoint")
    if _native_optimizer_state_digest(checkpoint_optimizer, old_model) != _native_optimizer_state_digest(old_optimizer, old_model):
        raise ValueError("supplied source optimizer does not match checkpoint optimizer_state")

    new_model, new_optimizer, migration = migrate_native_code_training_state(
        parent, child, old_model, old_optimizer,
        strategy=strategy, position_decay=position_decay,
    )
    migration = copy.deepcopy(migration)
    migration["schema"] = MIGRATION_SCHEMA
    migration["source_checkpoint_sha256"] = source_digest
    migration["source_checkpoint_schema"] = checkpoint["schema"]
    reverse_names = {id(parameter): name for name, parameter in new_model.named_parameters()}
    migration["optimizer_parameter_groups"] = [
        [reverse_names[id(parameter)] for parameter in group["params"]]
        for group in new_optimizer.param_groups
    ]
    migration["optimizer_group_options"] = [
        {key: copy.deepcopy(value) for key, value in group.items() if key != "params"}
        for group in new_optimizer.param_groups
    ]
    migration["manifest_payload_sha256"] = hashlib.sha256(
        __import__("json").dumps(
            {key: value for key, value in migration.items() if key != "manifest_payload_sha256"},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()

    source_best = checkpoint.get("best_checkpoint")
    if source_best is not None and source_best_checkpoint_path is not None:
        raise ValueError(
            "source_best_checkpoint_path must not be supplied when checkpoint embeds best_checkpoint"
        )
    best_source_kind = "embedded"
    source_best_file_sha256 = None
    if source_best is None and source_best_checkpoint_path is not None:
        best_path = Path(source_best_checkpoint_path)
        if best_path.resolve() == source_path.resolve():
            raise ValueError("source best checkpoint path must differ from source last checkpoint")
        best_bytes = best_path.read_bytes()
        source_best_file_sha256 = hashlib.sha256(best_bytes).hexdigest()
        # As above, parse the same immutable byte snapshot that was hashed.
        source_best = torch.load(
            io.BytesIO(best_bytes), map_location="cpu", weights_only=False,
        )
        best_source_kind = "external-file"
    elif source_best is None:
        raise ValueError(
            "source checkpoint has no embedded best_checkpoint; provide source_best_checkpoint_path for legacy best.pt"
        )
    required_best = (
        "schema", "model_config", "codebook_metadata", "codebook_sha256",
        "corpus_sha256", "model_state", "best_epoch", "best_validation",
    )
    if not isinstance(source_best, Mapping) or any(key not in source_best for key in required_best):
        raise ValueError("source best checkpoint is incomplete")
    if (
        source_best.get("schema") != "adgi-native-code-lm-best-v1"
        or source_best.get("model_config") != checkpoint.get("model_config")
        or source_best.get("codebook_metadata") != parent.codec.to_metadata()
        or source_best.get("codebook_sha256") != parent.digest
        or source_best.get("codebook_release_binding") != checkpoint.get("codebook_release_binding")
        or source_best.get("corpus_sha256") != checkpoint.get("corpus_sha256")
    ):
        raise ValueError("source best checkpoint identity does not match last checkpoint")
    history = checkpoint.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError("source checkpoint history is missing; cannot authenticate best checkpoint")
    import math
    if (
        isinstance(checkpoint.get("epoch"), bool)
        or not isinstance(checkpoint.get("epoch"), int)
        or checkpoint["epoch"] != len(history)
    ):
        raise ValueError("source checkpoint epoch does not match training history length")
    validation_values = []
    for index, item in enumerate(history, start=1):
        if not isinstance(item, Mapping):
            raise ValueError("source checkpoint history cannot authenticate best checkpoint")
        if (
            isinstance(item.get("epoch"), bool)
            or not isinstance(item.get("epoch"), int)
            or item.get("epoch") != index
        ):
            raise ValueError("source checkpoint history epochs are not contiguous")
        value = item.get("validation_nll_per_code")
        if (
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0
        ):
            raise ValueError("source checkpoint history contains an invalid validation metric")
        validation_values.append(float(value))
    expected_best_epoch = min(
        range(1, len(validation_values) + 1),
        key=lambda index: validation_values[index - 1],
    )
    best_epoch = source_best.get("best_epoch")
    if isinstance(best_epoch, bool) or not isinstance(best_epoch, int) or best_epoch != expected_best_epoch:
        raise ValueError("source best checkpoint epoch does not match training history")
    best_validation = source_best.get("best_validation")
    best_nll = best_validation.get("nll_per_code") if isinstance(best_validation, Mapping) else None
    if (
        isinstance(best_nll, bool) or not isinstance(best_nll, (int, float))
        or not math.isfinite(best_nll)
        or not isinstance(checkpoint.get("best_validation_nll"), (int, float))
        or isinstance(checkpoint.get("best_validation_nll"), bool)
        or not math.isfinite(checkpoint["best_validation_nll"])
        or not math.isclose(
            float(best_nll), float(checkpoint.get("best_validation_nll")),
            rel_tol=1e-7, abs_tol=1e-9,
        )
    ):
        raise ValueError("source best checkpoint validation metric does not match last checkpoint")
    if not isinstance(source_best.get("model_state"), Mapping):
        raise ValueError("source best checkpoint model_state is malformed")
    try:
        best_probe = copy.deepcopy(old_model)
        best_probe.load_state_dict(source_best["model_state"], strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError("source best checkpoint model_state is incompatible") from exc

    destination = copy.deepcopy(dict(checkpoint))
    destination["model_state"] = copy.deepcopy(new_model.state_dict())
    destination["optimizer_state"] = copy.deepcopy(new_optimizer.state_dict())
    destination["codebook_metadata"] = child.codec.to_metadata()
    destination["codebook_sha256"] = child.digest
    destination["codebook_release_binding"] = checkpoint_release_binding(child.codec, child.to_manifest())
    # The trainer compares the immutable training configuration on resume.
    # Updating only the top-level binding would make an otherwise valid
    # migrated checkpoint impossible to resume under the child release.
    source_training_config = checkpoint.get("training_config")
    if not isinstance(source_training_config, Mapping):
        raise ValueError("source checkpoint training_config must be a mapping")
    destination_training_config = copy.deepcopy(dict(source_training_config))
    destination_training_config["codebook_release_binding"] = destination["codebook_release_binding"]
    destination["training_config"] = destination_training_config

    best = copy.deepcopy(dict(source_best))
    if best is not None:
        best_model = copy.deepcopy(old_model)
        best_model.load_state_dict(best["model_state"], strict=True)
        migrated_best_model, best_report = migrate_native_code_language_model(
            parent, child, best_model, strategy=strategy, position_decay=position_decay,
        )
        best = copy.deepcopy(dict(best))
        best["model_state"] = copy.deepcopy(migrated_best_model.state_dict())
        best["codebook_metadata"] = child.codec.to_metadata()
        best["codebook_sha256"] = child.digest
        best["codebook_release_binding"] = destination["codebook_release_binding"]
        destination["best_checkpoint"] = best
        migration["best_checkpoint_source_kind"] = best_source_kind
        if source_best_file_sha256 is not None:
            migration["source_best_checkpoint_sha256"] = source_best_file_sha256
        migration["best_checkpoint_model_migration"] = best_report
        migration["best_checkpoint_model_state_sha256"] = _native_model_state_digest(migrated_best_model)
        migration["manifest_payload_sha256"] = hashlib.sha256(
            __import__("json").dumps(
                {key: value for key, value in migration.items() if key != "manifest_payload_sha256"},
                ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()

    generation_id = generation_id or uuid.uuid4().hex
    if dry_run:
        return {
            "status": "dry_run_validated",
            "generation_id": generation_id,
            "source_checkpoint_sha256": source_digest,
            "migration_manifest": migration,
            "destination_model_state_sha256": migration["destination_model_state_sha256"],
            "destination_optimizer_state_sha256": migration["destination_optimizer_state_sha256"],
            "files_written": False,
        }
    result = publish_checkpoint_bundle(
        destination, migration, destination_root,
        expected_current=expected_current, generation_id=generation_id,
    )
    result["source_checkpoint_sha256"] = source_digest
    return result
