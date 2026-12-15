"""Immutable run-manifest validation for the ADGI Native A0-A9 experiment matrix."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable, Mapping

SCHEMA = "adgi-native-core-experiment-run-v1"
COMPONENTS = ("lcsi", "moe", "lora", "ewc", "replay")
ABLATABLE_COMPONENTS = COMPONENTS
BASE_ARMS = {
    "A0": (),
    "A1": ("lcsi",),
    "A2": ("moe",),
    "A3": ("lora",),
    "A4": ("ewc",),
    "A5": ("replay",),
    "A6": ("lora", "ewc", "replay"),
    "A7": ("lcsi", "moe"),
    "A8": COMPONENTS,
}


def _sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _git_revision(value: Any) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{40}", value) is None:
        raise ValueError("code_revision must be a 40-character lowercase Git commit SHA")
    return value


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            dict(value), ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"manifest must be finite JSON data: {exc}") from exc


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def seal_run_manifest(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a run declaration and return it with a deterministic content hash."""
    manifest = dict(payload)
    manifest.setdefault("schema", SCHEMA)
    validate_run_manifest(manifest, verify_digest=False)
    manifest["manifest_sha256"] = manifest_sha256(manifest)
    return manifest


def validate_run_manifest(
    manifest: Mapping[str, Any],
    *,
    verify_digest: bool = True,
) -> dict[str, Any]:
    if not isinstance(manifest, Mapping):
        raise TypeError("run manifest must be a mapping")
    if manifest.get("schema") != SCHEMA:
        raise ValueError("unsupported experiment run manifest schema")
    for field in ("run_id", "experiment_id", "metrics_version"):
        value = manifest.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")
    experiment_id = manifest["experiment_id"]
    if experiment_id not in (*BASE_ARMS.keys(), "A9"):
        raise ValueError("experiment_id must be A0 through A9")
    seed = manifest.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    _sha256(manifest.get("base_checkpoint_sha256"), "base_checkpoint_sha256")
    _sha256(manifest.get("tokenizer_fingerprint"), "tokenizer_fingerprint")
    _git_revision(manifest.get("code_revision"))

    splits = manifest.get("split_fingerprints")
    if not isinstance(splits, Mapping) or set(splits) != {"train", "validation", "sealed_test"}:
        raise ValueError("split_fingerprints must contain train, validation and sealed_test")
    for name in ("train", "validation", "sealed_test"):
        _sha256(splits.get(name), f"split_fingerprints.{name}")
    if len(set(splits.values())) != 3:
        raise ValueError("train, validation and sealed_test fingerprints must be disjoint")

    budget = manifest.get("optimizer_budget")
    if not isinstance(budget, Mapping):
        raise ValueError("optimizer_budget must be a mapping")
    _positive_int(budget.get("max_steps"), "optimizer_budget.max_steps")
    _positive_int(budget.get("token_budget"), "optimizer_budget.token_budget")
    _positive_int(budget.get("batch_size"), "optimizer_budget.batch_size")
    optimizer_config = manifest.get("optimizer_config")
    if not isinstance(optimizer_config, Mapping) or not optimizer_config:
        raise ValueError("optimizer_config must be a non-empty mapping")

    model_config = manifest.get("model_config")
    if not isinstance(model_config, Mapping):
        raise ValueError("model_config must be a mapping")
    components = manifest.get("components")
    if not isinstance(components, Mapping) or set(components) != set(COMPONENTS):
        raise ValueError("components must declare exactly lcsi, moe, lora, ewc and replay")
    if any(not isinstance(components[name], bool) for name in COMPONENTS):
        raise TypeError("component flags must be booleans")
    if model_config.get("enable_lcsi") is not components["lcsi"]:
        raise ValueError("model_config.enable_lcsi must match the LCSI component flag")
    expected_ffn = "moe" if components["moe"] else "swiglu"
    if model_config.get("ffn_type") != expected_ffn:
        raise ValueError("model_config.ffn_type must match the MoE component flag")

    if manifest.get("training_corpus_excludes_sealed_test") is not True:
        raise ValueError("training_corpus_excludes_sealed_test must be true")
    if manifest.get("sealed_test_labels_loaded_during_training") is not False:
        raise ValueError("sealed test labels must remain unavailable during training")
    if components["replay"] and manifest.get("replay_data_authorized") is not True:
        raise ValueError("replay experiments require explicitly authorized replay data")

    ablation = manifest.get("ablation_component")
    if experiment_id == "A9":
        if ablation not in ABLATABLE_COMPONENTS:
            raise ValueError("A9 requires one declared ablation_component")
        expected = set(COMPONENTS) - {ablation}
    else:
        if ablation is not None:
            raise ValueError("ablation_component is only valid for A9")
        expected = set(BASE_ARMS[experiment_id])
    actual = {name for name in COMPONENTS if components[name]}
    if actual != expected:
        raise ValueError(f"{experiment_id} component flags do not match its canonical arm")

    if verify_digest and "manifest_sha256" in manifest:
        expected_digest = _sha256(manifest["manifest_sha256"], "manifest_sha256")
        if expected_digest != manifest_sha256(manifest):
            raise ValueError("manifest_sha256 does not match canonical manifest content")
    return {
        "experiment_id": experiment_id,
        "run_id": manifest["run_id"],
        "seed": seed,
        "manifest_sha256": manifest.get("manifest_sha256"),
    }


def _common_model_config(config: Mapping[str, Any]) -> dict[str, Any]:
    excluded = {"enable_lcsi", "ffn_type"}
    return {key: value for key, value in config.items() if key not in excluded}


def validate_experiment_matrix(
    manifests: Iterable[Mapping[str, Any]],
    *,
    minimum_seeds: int = 3,
) -> dict[str, Any]:
    """Validate A0-A8 and all five A9 leave-one-component-out arms."""
    _positive_int(minimum_seeds, "minimum_seeds")
    rows = list(manifests)
    if not rows:
        raise ValueError("experiment matrix must not be empty")
    summaries = [validate_run_manifest(row) for row in rows]
    if len({row["run_id"] for row in rows}) != len(rows):
        raise ValueError("run_id values must be unique")

    grouped: dict[tuple[str, str | None], dict[int, Mapping[str, Any]]] = {}
    for row in rows:
        key = (row["experiment_id"], row.get("ablation_component"))
        seeds = grouped.setdefault(key, {})
        if row["seed"] in seeds:
            raise ValueError(f"duplicate seed {row['seed']} for experiment arm {key}")
        seeds[row["seed"]] = row

    expected_groups = {(arm, None) for arm in BASE_ARMS}
    expected_groups |= {("A9", component) for component in ABLATABLE_COMPONENTS}
    if set(grouped) != expected_groups:
        missing = sorted(expected_groups - set(grouped))
        extra = sorted(set(grouped) - expected_groups)
        raise ValueError(f"experiment matrix groups mismatch; missing={missing}, extra={extra}")

    seed_sets = {tuple(sorted(group.keys())) for group in grouped.values()}
    if len(seed_sets) != 1:
        raise ValueError("all experiment arms must use the same fixed seed set")
    seeds = next(iter(seed_sets))
    if len(seeds) < minimum_seeds:
        raise ValueError(f"at least {minimum_seeds} fixed seeds are required")

    reference = rows[0]
    shared_fields = (
        "base_checkpoint_sha256", "tokenizer_fingerprint", "code_revision",
        "metrics_version", "split_fingerprints", "optimizer_budget", "optimizer_config",
        "training_corpus_excludes_sealed_test", "sealed_test_labels_loaded_during_training",
    )
    reference_model = _common_model_config(reference["model_config"])
    for row in rows[1:]:
        for field in shared_fields:
            if row[field] != reference[field]:
                raise ValueError(f"all arms must share {field}")
        if _common_model_config(row["model_config"]) != reference_model:
            raise ValueError("all arms must share the same base model dimensions/configuration")

    return {
        "schema": "adgi-native-core-experiment-matrix-v1",
        "run_count": len(rows),
        "arm_count": len(expected_groups),
        "seed_count": len(seeds),
        "seeds": list(seeds),
        "experiments": sorted({row["experiment_id"] for row in rows}),
        "split_fingerprints": dict(reference["split_fingerprints"]),
        "base_checkpoint_sha256": reference["base_checkpoint_sha256"],
        "tokenizer_fingerprint": reference["tokenizer_fingerprint"],
    }
