"""Streaming native ADGI next-code training over prepared JSONL shards.

Training is bounded by batch size and the optional shuffle buffer. Checkpoints
are written at epoch boundaries, making resume deterministic without retaining
a corpus-sized example list or a mid-epoch shuffle-buffer snapshot.
"""
from __future__ import annotations
import argparse
from collections.abc import Mapping
import copy
import hashlib
import json
import math
import random
from pathlib import Path
import tempfile
import os
import torch
from adgi.native_code_transformer import ADGINativeCodeLanguageModel
from adgi.generation_lifecycle import pin_current_generation
from adgi.natural_language_codec import PAD_CODE, FixedWidthNaturalLanguageCodec
from experiments.adgi_model_output.native_code_evaluation_contract import EVALUATOR_VERSION, EVIDENCE_SCHEMA, evaluation_config, evaluation_runtime, evaluation_source_identity
from adgi.native_code_checkpoint import load_native_code_checkpoint
from adgi.codebook_registry import checkpoint_release_binding
from experiments.adgi_model_output.iter_native_corpus_examples import iter_batches, iter_shard_examples

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""): digest.update(block)
    return digest.hexdigest()

def _atomic_write_bytes(content: bytes, path: Path):
    """Atomically preserve exact source bytes for replay evidence artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)

def _atomic_write_text(content: str, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)

def _atomic_save(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)

def _batch(examples, device):
    width = max(len(x["input"]) for x in examples)
    inputs = torch.full((len(examples), width), PAD_CODE, dtype=torch.long, device=device)
    targets = torch.full_like(inputs, PAD_CODE)
    for i, example in enumerate(examples):
        n = len(example["input"])
        inputs[i, :n] = torch.tensor(example["input"], dtype=torch.long, device=device)
        targets[i, :n] = torch.tensor(example["target"], dtype=torch.long, device=device)
    return inputs, targets

def _evaluate(model, shard, codec, *, max_length, batch_size, shuffle_buffer, seed, device):
    model.eval(); total_nll = 0.0; total_codes = 0; total_examples = 0
    unicode_codepoints = 0; unicode_nll_sum = 0.0; unicode_byte_correct = 0
    unicode_codepoint_correct = 0; unicode_valid_codepoints = 0
    stream = iter_shard_examples(shard, codec, max_input_length=max_length, shuffle_buffer_size=shuffle_buffer, seed=seed)
    with torch.no_grad():
        for examples in iter_batches(stream, batch_size):
            inputs, targets = _batch(examples, device)
            result = model(inputs, targets)
            count = int(result["active_count"].item())
            total_nll += float(result["loss"].item()) * count
            total_codes += count; total_examples += len(examples)
            unicode_metrics = model.objective.unicode_evaluation(
                result["hidden_states"], targets
            )
            unicode_codepoints += unicode_metrics["unicode_codepoints"]
            unicode_nll_sum += unicode_metrics["unicode_nll_sum"]
            unicode_byte_correct += unicode_metrics["unicode_byte_correct"]
            unicode_codepoint_correct += unicode_metrics["unicode_codepoint_correct"]
            unicode_valid_codepoints += unicode_metrics["unicode_valid_codepoints"]
    if not total_codes: raise ValueError(f"evaluation shard has no active codes: {shard}")
    nll = total_nll / total_codes
    byte_count = 3 * unicode_codepoints
    return {
        "nll_per_code": nll, "nll_sum": total_nll,
        "perplexity": math.exp(min(nll, 80.0)),
        "active_codes": total_codes, "examples": total_examples,
        "unicode_codepoints": unicode_codepoints,
        "unicode_nll_per_byte": unicode_nll_sum / byte_count if byte_count else 0.0,
        "unicode_byte_accuracy": unicode_byte_correct / byte_count if byte_count else 0.0,
        "unicode_codepoint_accuracy": unicode_codepoint_correct / unicode_codepoints if unicode_codepoints else 0.0,
        "unicode_greedy_valid_rate": unicode_valid_codepoints / unicode_codepoints if unicode_codepoints else 0.0,
    }

def _resolve_shard_dir(shard_dir):
    root = Path(shard_dir)
    pointer = root / "CURRENT"
    if pointer.is_symlink():
        raise ValueError("corpus CURRENT pointer must not be a symbolic link")
    if not pointer.is_file():
        return root
    generations = root / "generations"
    if generations.is_symlink() or not generations.is_dir():
        raise ValueError("corpus generations directory is missing or unsafe")
    generation_id = pointer.read_text(encoding="utf-8").strip()
    if not generation_id or Path(generation_id).name != generation_id or not generation_id.startswith("generation-"):
        raise ValueError("invalid corpus CURRENT generation pointer")
    generation = generations / generation_id
    if generation.is_symlink() or not generation.is_dir():
        raise FileNotFoundError(f"CURRENT points to missing corpus generation or unsafe path: {generation_id}")
    return generation


def _load_manifest(shard_dir):
    shard_dir = _resolve_shard_dir(shard_dir)
    path = shard_dir / "manifest.json"
    if not path.is_file(): raise FileNotFoundError("prepared shard manifest.json is required")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") not in ("adgi-native-corpus-shards-v1", "adgi-native-corpus-shards-v2", "adgi-native-corpus-shards-v3", "adgi-native-corpus-shards-v4", "adgi-native-corpus-shards-v5"): raise ValueError("unsupported corpus shard manifest")
    if manifest.get("schema") in ("adgi-native-corpus-shards-v3", "adgi-native-corpus-shards-v4", "adgi-native-corpus-shards-v5"):
        if shard_dir.name != manifest.get("generation_id") or shard_dir.parent.name != "generations":
            raise ValueError("v3 shard manifest does not match its immutable generation directory")
    if manifest.get("schema") in ("adgi-native-corpus-shards-v4", "adgi-native-corpus-shards-v5"):
        source_digest = manifest.get("source_corpus_sha256")
        source_bytes = manifest.get("source_corpus_bytes")
        if not isinstance(source_digest, str) or len(source_digest) != 64 or any(ch not in "0123456789abcdef" for ch in source_digest):
            raise ValueError("v4 shard manifest source corpus SHA-256 is invalid")
        if isinstance(source_bytes, bool) or not isinstance(source_bytes, int) or source_bytes < 1:
            raise ValueError("v4 shard manifest source corpus byte length is invalid")
    for name in ("train", "validation", "test"):
        shard = shard_dir / f"{name}.jsonl"
        if not shard.is_file(): raise FileNotFoundError(f"missing {name}.jsonl shard")
        actual = _sha256(shard)
        if actual != manifest.get("shard_sha256", {}).get(name): raise ValueError(f"{name} shard SHA-256 does not match manifest")
    return manifest

def _validate_checkpoint_history(history, epoch, best_validation, stale_epochs):
    if not isinstance(history, list) or len(history) != epoch:
        raise ValueError("checkpoint history length must equal completed epoch")
    best_epoch = None
    best_seen = float("inf")
    for index, entry in enumerate(history, start=1):
        if not isinstance(entry, Mapping):
            raise ValueError("checkpoint history entries must be mappings")
        if isinstance(entry.get("epoch"), bool) or not isinstance(entry.get("epoch"), int) or entry.get("epoch") != index:
            raise ValueError("checkpoint history epochs must be contiguous from one")
        for field in ("train_nll_per_code", "validation_nll_per_code", "validation_perplexity", "learning_rate"):
            value = entry.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"checkpoint history {field} must be finite")
        if "learning_rate_used" in entry:
            used_lr = entry["learning_rate_used"]
            if isinstance(used_lr, bool) or not isinstance(used_lr, (int, float)) or not math.isfinite(used_lr) or used_lr < 0:
                raise ValueError("checkpoint history learning_rate_used must be finite and non-negative")
        if entry["train_nll_per_code"] < 0 or entry["validation_nll_per_code"] < 0 or entry["validation_perplexity"] < 1 or entry["learning_rate"] < 0:
            raise ValueError("checkpoint history metrics are out of range")
        if entry["validation_nll_per_code"] < best_seen:
            best_seen = entry["validation_nll_per_code"]
            best_epoch = index
    if best_epoch is None or not math.isclose(best_seen, float(best_validation), rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError("checkpoint best_validation_nll does not match history")
    if stale_epochs != epoch - best_epoch:
        raise ValueError("checkpoint stale_epochs does not match history")

def _validate_rng_checkpoint(checkpoint, device):
    """Validate RNG payloads before mutating model, optimizer, or scheduler state."""
    torch_state = checkpoint.get("torch_rng_state")
    if not torch.is_tensor(torch_state) or torch_state.dtype != torch.uint8:
        raise ValueError("checkpoint torch_rng_state must be a uint8 tensor")
    try:
        torch.Generator(device="cpu").set_state(torch_state.cpu())
    except (RuntimeError, TypeError) as exc:
        raise ValueError("checkpoint torch_rng_state is invalid") from exc
    try:
        random.Random().setstate(checkpoint.get("python_rng_state"))
    except (TypeError, ValueError) as exc:
        raise ValueError("checkpoint python_rng_state is invalid") from exc
    if torch.device(device).type == "cuda":
        cuda_states = checkpoint.get("cuda_rng_states")
        if not isinstance(cuda_states, (list, tuple)) or len(cuda_states) != torch.cuda.device_count():
            raise ValueError("checkpoint CUDA RNG state count does not match the available CUDA devices")
        for index, state in enumerate(cuda_states):
            if not torch.is_tensor(state) or state.dtype != torch.uint8:
                raise ValueError(f"checkpoint CUDA RNG state {index} must be a uint8 tensor")
            try:
                torch.Generator(device=f"cuda:{index}").set_state(state.cpu())
            except (RuntimeError, TypeError) as exc:
                raise ValueError(f"checkpoint CUDA RNG state {index} is invalid") from exc


def _validate_best_checkpoint_file(best_source, model, codec, config, history, best_validation, codebook_release_binding=None):
    best = best_source if isinstance(best_source, Mapping) else torch.load(best_source, map_location="cpu", weights_only=False)
    if not isinstance(best, Mapping):
        raise ValueError("best checkpoint must contain a mapping")
    required = ("schema", "model_config", "codebook_metadata", "codebook_sha256", "model_state", "best_epoch", "best_validation")
    missing = [key for key in required if key not in best]
    if missing:
        raise ValueError(f"best checkpoint is missing required fields: {', '.join(missing)}")
    expected_epoch = min(range(1, len(history) + 1), key=lambda index: history[index - 1]["validation_nll_per_code"])
    saved_best_config = dict(best["model_config"]) if isinstance(best["model_config"], Mapping) else best["model_config"]
    if isinstance(saved_best_config, dict): saved_best_config.setdefault("conditional_unicode", True)
    if best["schema"] != "adgi-native-code-lm-best-v1" or saved_best_config != config:
        raise ValueError("best checkpoint schema/model configuration mismatch")
    if best["codebook_metadata"] != codec.to_metadata() or best["codebook_sha256"] != codec.codebook_sha256:
        raise ValueError("best checkpoint codebook mismatch")
    if best.get("codebook_release_binding") != codebook_release_binding:
        raise ValueError("best checkpoint codebook release identity mismatch")
    saved_epoch = best["best_epoch"]
    if isinstance(saved_epoch, bool) or not isinstance(saved_epoch, int) or saved_epoch <= 0 or saved_epoch != expected_epoch:
        raise ValueError("best checkpoint epoch does not match training history")
    saved_validation = best["best_validation"]
    saved_best_nll = saved_validation.get("nll_per_code") if isinstance(saved_validation, Mapping) else None
    if isinstance(saved_best_nll, bool) or not isinstance(saved_best_nll, (int, float)) or not math.isfinite(saved_best_nll):
        raise ValueError("best checkpoint validation loss must be finite")
    if not math.isclose(float(saved_best_nll), float(best_validation), rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError("best checkpoint validation loss does not match training history")
    if not isinstance(best["model_state"], Mapping):
        raise ValueError("best checkpoint model state must be a mapping")
    try:
        probe_model = copy.deepcopy(model)
        probe_model.load_state_dict(best["model_state"], strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError("best checkpoint model state is incompatible") from exc


def _preflight_training_state(model, optimizer, scheduler, checkpoint):
    """Validate optimizer tensor shapes and dry-run all state loads before mutation."""
    optimizer_state = checkpoint["optimizer_state"]
    saved_groups = optimizer_state.get("param_groups")
    saved_states = optimizer_state.get("state")
    if not isinstance(saved_groups, list) or not isinstance(saved_states, Mapping):
        raise ValueError("checkpoint optimizer state has invalid param_groups/state")
    live_groups = optimizer.param_groups
    if len(saved_groups) != len(live_groups):
        raise ValueError("checkpoint optimizer parameter-group count mismatch")
    saved_parameter_ids = []
    for group in saved_groups:
        ids = group.get("params") if isinstance(group, Mapping) else None
        if not isinstance(ids, list):
            raise ValueError("checkpoint optimizer parameter-group params must be a list")
        saved_parameter_ids.extend(ids)
    if any(isinstance(parameter_id, bool) or not isinstance(parameter_id, int) for parameter_id in saved_parameter_ids):
        raise ValueError("checkpoint optimizer parameter IDs must be integers")
    if len(saved_parameter_ids) != len(set(saved_parameter_ids)):
        raise ValueError("checkpoint optimizer parameter IDs must be unique")
    if any(parameter_id not in saved_parameter_ids for parameter_id in saved_states):
        raise ValueError("checkpoint optimizer contains state for an unknown parameter ID")
    for saved_group, live_group in zip(saved_groups, live_groups):
        saved_ids = saved_group.get("params") if isinstance(saved_group, Mapping) else None
        live_params = live_group.get("params", [])
        if not isinstance(saved_ids, list) or len(saved_ids) != len(live_params):
            raise ValueError("checkpoint optimizer parameter count mismatch")
        for parameter_id, parameter in zip(saved_ids, live_params):
            state = saved_states.get(parameter_id, {})
            if not isinstance(state, Mapping):
                raise ValueError("checkpoint optimizer parameter state must be a mapping")
            if isinstance(optimizer, torch.optim.AdamW) and state:
                required_state = {"step", "exp_avg", "exp_avg_sq"}
                if optimizer.defaults.get("amsgrad", False):
                    required_state.add("max_exp_avg_sq")
                if not required_state.issubset(state):
                    raise ValueError("checkpoint AdamW parameter state is missing required fields")
                step = state["step"]
                if torch.is_tensor(step):
                    valid_step = step.ndim == 0 and math.isfinite(float(step.item())) and float(step.item()) >= 0
                else:
                    valid_step = not isinstance(step, bool) and isinstance(step, (int, float)) and math.isfinite(step) and step >= 0
                if not valid_step:
                    raise ValueError("checkpoint AdamW step must be a finite non-negative scalar")
                for field in required_state - {"step"}:
                    value = state[field]
                    if not torch.is_tensor(value) or value.shape != parameter.shape:
                        raise ValueError(f"checkpoint optimizer tensor shape mismatch: AdamW {field} must match its parameter shape")
            for name, value in state.items():
                if torch.is_tensor(value) and value.ndim > 0 and value.shape != parameter.shape:
                    raise ValueError(f"checkpoint optimizer tensor shape mismatch for {name}")
    scheduler_state = checkpoint["scheduler_state"]
    if not isinstance(scheduler_state, Mapping):
        raise ValueError("checkpoint scheduler state must be a mapping")
    for field in ("T_max", "last_epoch", "_step_count"):
        value = scheduler_state.get(field)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"checkpoint scheduler {field} must be an integer")
    if scheduler_state["T_max"] <= 0 or scheduler_state["last_epoch"] < 0 or scheduler_state["_step_count"] < 0:
        raise ValueError("checkpoint scheduler counters are out of range")
    checkpoint_epoch = checkpoint.get("epoch")
    saved_training_config = checkpoint.get("training_config")
    saved_epochs = saved_training_config.get("epochs") if isinstance(saved_training_config, Mapping) else None
    if saved_epochs is not None:
        if isinstance(saved_epochs, bool) or not isinstance(saved_epochs, int) or saved_epochs <= 0:
            raise ValueError("checkpoint training_config epochs must be a positive integer")
        if scheduler_state["T_max"] != saved_epochs:
            raise ValueError("checkpoint scheduler T_max does not match saved training epochs")
    if scheduler_state["last_epoch"] != checkpoint_epoch or scheduler_state["_step_count"] != checkpoint_epoch + 1:
        raise ValueError("checkpoint scheduler progress does not match completed epoch")
    eta_min = scheduler_state.get("eta_min")
    if isinstance(eta_min, bool) or not isinstance(eta_min, (int, float)) or not math.isfinite(eta_min):
        raise ValueError("checkpoint scheduler eta_min must be finite")
    for field in ("base_lrs", "_last_lr"):
        values = scheduler_state.get(field)
        if not isinstance(values, list) or len(values) != len(live_groups):
            raise ValueError(f"checkpoint scheduler {field} does not match optimizer groups")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
            raise ValueError(f"checkpoint scheduler {field} must contain finite numbers")
    for index, (saved_group, scheduled_lr) in enumerate(zip(saved_groups, scheduler_state["_last_lr"])):
        saved_lr = saved_group.get("lr")
        if isinstance(saved_lr, bool) or not isinstance(saved_lr, (int, float)) or not math.isfinite(saved_lr):
            raise ValueError("checkpoint optimizer learning rates must be finite")
        if not math.isclose(float(saved_lr), float(scheduled_lr), rel_tol=1e-7, abs_tol=1e-10):
            raise ValueError(f"checkpoint optimizer/scheduler learning rate mismatch in group {index}")
    history = checkpoint.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError("checkpoint history must contain at least one epoch")
    last_history_lr = history[-1].get("learning_rate") if isinstance(history[-1], Mapping) else None
    if isinstance(last_history_lr, bool) or not isinstance(last_history_lr, (int, float)) or not math.isfinite(last_history_lr):
        raise ValueError("checkpoint history final learning rate must be finite")
    if not math.isclose(float(last_history_lr), float(scheduler_state["_last_lr"][0]), rel_tol=1e-7, abs_tol=1e-10):
        raise ValueError("checkpoint history and scheduler learning rates do not match")
    try:
        probe_model, probe_optimizer, probe_scheduler = copy.deepcopy((model, optimizer, scheduler))
        probe_model.load_state_dict(checkpoint["model_state"], strict=True)
        probe_optimizer.load_state_dict(optimizer_state)
        probe_scheduler.load_state_dict(checkpoint["scheduler_state"])
    except Exception as exc:
        raise ValueError("checkpoint model/optimizer/scheduler state is incompatible") from exc
def _train_streaming_pinned(shard_dir, codec: FixedWidthNaturalLanguageCodec, output_dir, *,
                    d_model=128, n_heads=4, n_layers=12, ff_dim=None, dropout=0.1,
                    max_sequence_length=256, batch_size=16, epochs=20, learning_rate=3e-4,
                    weight_decay=0.01, patience=4, seed=20261220, shuffle_buffer_size=2048, device=None, resume_from=None, codebook_release_manifest=None, conditional_unicode=True, tie_embeddings=False):
    for name, value in (("batch_size", batch_size), ("epochs", epochs), ("patience", patience)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0: raise ValueError(f"{name} must be a positive integer")
    if isinstance(shuffle_buffer_size, bool) or not isinstance(shuffle_buffer_size, int) or shuffle_buffer_size < 0: raise ValueError("shuffle_buffer_size must be non-negative")
    if not math.isfinite(learning_rate) or learning_rate <= 0: raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0: raise ValueError("weight_decay must be finite and non-negative")
    if not isinstance(conditional_unicode, bool): raise TypeError("conditional_unicode must be a bool")
    if not isinstance(tie_embeddings, bool): raise TypeError("tie_embeddings must be a bool")
    if ff_dim is None: ff_dim = 4 * d_model
    shard_root = _resolve_shard_dir(shard_dir); manifest = _load_manifest(shard_root)
    shard_hashes = dict(manifest["shard_sha256"])
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    config = {"d_model": d_model, "n_heads": n_heads, "n_layers": n_layers, "ff_dim": ff_dim, "dropout": dropout, "max_sequence_length": max_sequence_length, "causal": True, "conditional_unicode": conditional_unicode}
    if tie_embeddings: config["tie_embeddings"] = True
    codebook_binding = checkpoint_release_binding(codec, codebook_release_manifest)
    training_config = {"batch_size": batch_size, "learning_rate": learning_rate, "weight_decay": weight_decay, "patience": patience, "seed": seed, "shuffle_buffer_size": shuffle_buffer_size, "conditional_unicode": conditional_unicode, "shard_sha256": shard_hashes, "codebook_release_binding": codebook_binding}
    if tie_embeddings: training_config["tie_embeddings"] = True
    model = ADGINativeCodeLanguageModel(dictionary_codes=[entry.code for entry in codec.entries], **config).to(device)
    parameter_counts = {"total": sum(p.numel() for p in model.parameters()), "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad), "frozen": sum(p.numel() for p in model.parameters() if not p.requires_grad), "unicode_conditioning_embeddings": model.objective.high_context.weight.numel() + model.objective.middle_context.weight.numel()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    start_epoch, best_nll, stale, history, best_checkpoint = 1, float("inf"), 0, [], None
    if resume_from:
        checkpoint = torch.load(resume_from, map_location=device, weights_only=False)
        if not isinstance(checkpoint, dict):
            raise ValueError("streaming checkpoint must contain a mapping")
        required = ("schema", "epoch", "best_validation_nll", "stale_epochs", "model_config", "training_config", "codebook_metadata", "codebook_sha256", "model_state", "optimizer_state", "scheduler_state", "torch_rng_state", "python_rng_state", "history")
        missing = [key for key in required if key not in checkpoint]
        if missing:
            raise ValueError(f"streaming checkpoint is missing required fields: {', '.join(missing)}")
        if checkpoint.get("schema") != "adgi-native-code-lm-stream-checkpoint-v1": raise ValueError("unsupported streaming checkpoint")
        saved_device_type = checkpoint.get("device_type")
        if saved_device_type is None:
            saved_device_type = "cuda" if checkpoint.get("cuda_rng_states") is not None else "cpu"
        if saved_device_type != device.type:
            raise ValueError(f"cannot resume {saved_device_type} checkpoint on {device.type}; exact epoch-boundary resume requires the same device type")
        if not isinstance(checkpoint["model_state"], dict) or not isinstance(checkpoint["optimizer_state"], dict) or not isinstance(checkpoint["scheduler_state"], dict):
            raise ValueError("streaming checkpoint model/optimizer/scheduler state must be mappings")
        _validate_rng_checkpoint(checkpoint, device)
        if not isinstance(checkpoint["history"], list):
            raise ValueError("streaming checkpoint history must be a list")
        if not isinstance(checkpoint["best_validation_nll"], (int, float)) or isinstance(checkpoint["best_validation_nll"], bool) or not math.isfinite(checkpoint["best_validation_nll"]):
            raise ValueError("streaming checkpoint best_validation_nll must be finite")
        completed_epoch = checkpoint.get("epoch")
        if isinstance(completed_epoch, bool) or not isinstance(completed_epoch, int) or completed_epoch < 1:
            raise ValueError("streaming checkpoint epoch must be a positive integer")
        if epochs < completed_epoch:
            raise ValueError("requested total epochs cannot be less than the checkpoint epoch")
        saved_stale = checkpoint.get("stale_epochs")
        if isinstance(saved_stale, bool) or not isinstance(saved_stale, int) or saved_stale < 0:
            raise ValueError("streaming checkpoint stale_epochs must be a non-negative integer")
        saved_model_config = checkpoint.get("model_config")
        if isinstance(saved_model_config, Mapping):
            saved_model_config = dict(saved_model_config)
            saved_model_config.setdefault("conditional_unicode", True)
        if saved_model_config != config: raise ValueError("resume model_config mismatch")
        for key, expected in (("codebook_sha256", codec.codebook_sha256), ("codebook_metadata", codec.to_metadata())):
            if checkpoint.get(key) != expected: raise ValueError(f"resume {key} mismatch")
        saved_training_config = checkpoint.get("training_config")
        if not isinstance(saved_training_config, Mapping):
            raise ValueError("resume training_config mismatch")
        saved_training_config = dict(saved_training_config)
        # Pre-registry streaming checkpoints omitted this optional key.
        saved_training_config.setdefault("codebook_release_binding", None)
        saved_training_config.setdefault("conditional_unicode", True)
        saved_config_without_release = {
            key: value for key, value in saved_training_config.items()
            if key != "codebook_release_binding"
        }
        expected_config_without_release = {
            key: value for key, value in training_config.items()
            if key != "codebook_release_binding"
        }
        if saved_config_without_release != expected_config_without_release:
            raise ValueError("resume training_config mismatch")
        if checkpoint.get("codebook_release_binding") != codebook_binding:
            raise ValueError("resume codebook release identity mismatch")
        if saved_training_config != training_config:
            raise ValueError("resume training_config mismatch")
        _validate_checkpoint_history(checkpoint["history"], completed_epoch, checkpoint["best_validation_nll"], saved_stale)
        if "best_checkpoint" in checkpoint:
            best_checkpoint = checkpoint["best_checkpoint"]
            _validate_best_checkpoint_file(best_checkpoint, model, codec, config, checkpoint["history"], checkpoint["best_validation_nll"], codebook_binding)
        else:
            # Legacy v1 checkpoints rely on their separately saved best.pt artifact.
            _validate_best_checkpoint_file(output / "best.pt", model, codec, config, checkpoint["history"], checkpoint["best_validation_nll"], codebook_binding)
            best_checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=False)
        _preflight_training_state(model, optimizer, scheduler, checkpoint)
        model.load_state_dict(checkpoint["model_state"], strict=True); optimizer.load_state_dict(checkpoint["optimizer_state"]); scheduler.load_state_dict(checkpoint["scheduler_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda": torch.cuda.set_rng_state_all([x.cpu() for x in checkpoint["cuda_rng_states"]])
        random.setstate(checkpoint["python_rng_state"])
        scheduler.T_max = epochs
        for group, scheduled_lr in zip(optimizer.param_groups, scheduler._get_closed_form_lr()):
            group["lr"] = scheduled_lr
        if "best_checkpoint" in checkpoint:
            _atomic_save(best_checkpoint, output / "best.pt")
        start_epoch = int(checkpoint["epoch"]) + 1; best_nll = float(checkpoint["best_validation_nll"]); stale = int(checkpoint["stale_epochs"]); history = list(checkpoint.get("history", []))
    report_path = output / "stream_training_report.json"
    report_path.unlink(missing_ok=True)
    trained_epoch = False
    for epoch in (range(start_epoch, epochs + 1) if stale < patience else ()):
        trained_epoch = True
        epoch_learning_rate = float(optimizer.param_groups[0]["lr"])
        model.train(); sum_nll = 0.0; sum_codes = 0; train_examples = 0
        stream = iter_shard_examples(shard_root / "train.jsonl", codec, max_input_length=max_sequence_length, shuffle_buffer_size=shuffle_buffer_size, seed=seed + epoch)
        for examples in iter_batches(stream, batch_size):
            inputs, targets = _batch(examples, device); optimizer.zero_grad(set_to_none=True)
            result = model(inputs, targets); loss = result["loss"]
            if not torch.isfinite(loss): raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            count = int(result["active_count"].item()); sum_nll += float(loss.detach().item()) * count; sum_codes += count; train_examples += len(examples)
        if not sum_codes: raise ValueError("training shard has no active target codes")
        scheduler.step()
        validation = _evaluate(model, shard_root / "validation.jsonl", codec, max_length=max_sequence_length, batch_size=batch_size, shuffle_buffer=0, seed=seed, device=device)
        train_nll = sum_nll / sum_codes; improved = validation["nll_per_code"] < best_nll
        if improved:
            best_nll = validation["nll_per_code"]; stale = 0
            best_checkpoint = {"schema":"adgi-native-code-lm-best-v1","model_config":config,"parameter_counts":parameter_counts,"codebook_metadata":codec.to_metadata(),"codebook_sha256":codec.codebook_sha256,"codebook_release_binding":codebook_binding,"model_state":copy.deepcopy(model.state_dict()),"best_epoch":epoch,"best_validation":{"nll_per_code":best_nll}}
            _atomic_save(best_checkpoint, output / "best.pt")
        else: stale += 1
        history.append({"epoch":epoch,"train_nll_per_code":train_nll,"train_examples":train_examples,"validation_nll_per_code":validation["nll_per_code"],"validation_perplexity":validation["perplexity"],"validation_unicode_nll_per_byte":validation["unicode_nll_per_byte"],"validation_unicode_byte_accuracy":validation["unicode_byte_accuracy"],"validation_unicode_codepoint_accuracy":validation["unicode_codepoint_accuracy"],"validation_unicode_greedy_valid_rate":validation["unicode_greedy_valid_rate"],"learning_rate":optimizer.param_groups[0]["lr"],"learning_rate_used":epoch_learning_rate})
        _atomic_save({"schema":"adgi-native-code-lm-stream-checkpoint-v1","device_type":device.type,"epoch":epoch,"best_validation_nll":best_nll,"stale_epochs":stale,"model_config":config,"parameter_counts":parameter_counts,"training_config":training_config,"codebook_metadata":codec.to_metadata(),"codebook_sha256":codec.codebook_sha256,"codebook_release_binding":codebook_binding,"model_state":model.state_dict(),"optimizer_state":optimizer.state_dict(),"scheduler_state":scheduler.state_dict(),"torch_rng_state":torch.get_rng_state(),"cuda_rng_states":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,"python_rng_state":random.getstate(),"history":history,"best_checkpoint":best_checkpoint}, output / "last_stream.pt")
        if stale >= patience: break
    if not (output / "best.pt").is_file(): raise RuntimeError("no best checkpoint was produced; check resume epoch/patience settings")
    best_model, best_info = load_native_code_checkpoint(output / "best.pt", codec, device=device)
    test_eval_config = evaluation_config("adgi-native-code-lm-stream-report-v1", training_config, config)
    test = _evaluate(best_model, shard_root / "test.jsonl", codec, max_length=test_eval_config["max_sequence_length"], batch_size=test_eval_config["batch_size"], shuffle_buffer=test_eval_config["shuffle_buffer_size"], seed=seed, device=device)
    last_checkpoint_path = output / "last_stream.pt"
    if not trained_epoch and resume_from is not None:
        last_checkpoint_path = Path(resume_from)
    last_checkpoint = torch.load(last_checkpoint_path, map_location="cpu", weights_only=False)
    best_checkpoint_path = output / "best.pt"
    artifact_manifest = {
        "last_checkpoint": {"file": last_checkpoint_path.name, "sha256": hashlib.sha256(last_checkpoint_path.read_bytes()).hexdigest(), "epoch": last_checkpoint["epoch"]},
        "best_checkpoint": {"file": best_checkpoint_path.name, "sha256": hashlib.sha256(best_checkpoint_path.read_bytes()).hexdigest(), "epoch": best_info.get("best_epoch")},
    }
    test_data_path = output / "test_evaluation_data.jsonl"
    _atomic_write_bytes((shard_root / "test.jsonl").read_bytes(), test_data_path)
    source_manifest_path = output / "test_evaluation_source_manifest.json"
    _atomic_write_bytes((shard_root / "manifest.json").read_bytes(), source_manifest_path)
    codebook_path = output / "test_evaluation_codebook.json"
    _atomic_write_text(json.dumps(codec.to_metadata(), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", codebook_path)
    with test_data_path.open("r", encoding="utf-8") as test_data_stream:
        test_record_count = sum(1 for line in test_data_stream if line.strip())
    test_evaluation_evidence = {
        "schema": EVIDENCE_SCHEMA,
        "evaluator_version": EVALUATOR_VERSION,
        "runtime": evaluation_runtime(device),
        "evaluator_source": evaluation_source_identity(__file__),
        "status": "inputs-preserved-replay-pending",
        "split": "test",
        "data": {"file": test_data_path.name, "sha256": _sha256(test_data_path), "records": test_record_count, "bytes": test_data_path.stat().st_size},
        "codebook": {"file": codebook_path.name, "sha256": _sha256(codebook_path)},
        "source_manifest": {"file": source_manifest_path.name, "sha256": _sha256(source_manifest_path)},
        "source_shard_manifest_sha256": hashlib.sha256((shard_root / "manifest.json").read_bytes()).hexdigest(),
        **({"source_corpus_sha256": manifest["source_corpus_sha256"], "source_corpus_bytes": manifest["source_corpus_bytes"], "source_generation_id": manifest["generation_id"]} if manifest.get("schema") == "adgi-native-corpus-shards-v4" else {}),
        "source_test_shard_sha256": shard_hashes["test"],
        "max_sequence_length": max_sequence_length,
        "batch_size": batch_size,
        "evaluation_config": test_eval_config,
    }
    report = {"schema":"adgi-native-code-lm-stream-report-v1","device":str(device),"shard_manifest_sha256":hashlib.sha256((shard_root/"manifest.json").read_bytes()).hexdigest(),"shard_sha256":shard_hashes,"model_config":config,"parameter_counts":parameter_counts,"training_config":training_config,"codebook_sha256":codec.codebook_sha256,"codebook_release_binding":codebook_binding,"artifact_manifest":artifact_manifest,"test_evaluation_evidence":test_evaluation_evidence,"test_evaluated_checkpoint":{"file":best_checkpoint_path.name,"sha256":hashlib.sha256(best_checkpoint_path.read_bytes()).hexdigest(),"epoch":best_info.get("best_epoch")},"best_checkpoint":best_info,"test":test,"history":history,"memory_contract":{"corpus_materialized":False,"encoded_corpus_materialized":False,"batch_size":batch_size,"shuffle_buffer_size":shuffle_buffer_size},"limitations":["Prepared-shard JSONL text and original source records are spooled through fixed-size readers; parser memory is bounded by its buffers plus JSON key and normalization-segment limits. Auxiliary DP memory is bounded by the longest codebook surface, while per-code decisions and normalized identities are spooled to temporary disk.","Training pins one immutable generation with a reader lease; concurrent publishers may advance CURRENT without changing the generation used by this run.","Resume is exact at completed epoch boundaries, not mid-epoch.","The split preparer detects normalized exact duplicates, not near-duplicates or source-provenance leakage.","Next-code NLL/perplexity alone does not establish language understanding or net compression benefit."]}
    _atomic_write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n", report_path)
    return report

def train_streaming(shard_dir, codec, output_dir, **kwargs):
    """Train against one immutable generation held by a reader lease."""
    root = Path(shard_dir)
    if (root / "CURRENT").is_file():
        with pin_current_generation(root) as generation:
            return _train_streaming_pinned(generation, codec, output_dir, **kwargs)
    # Legacy v1/v2 flat shard directories have no generation lifecycle.
    return _train_streaming_pinned(root, codec, output_dir, **kwargs)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--shard-dir",required=True); parser.add_argument("--codebook",required=True); parser.add_argument("--codebook-release-manifest",default=None); parser.add_argument("--output-dir",required=True)
    parser.add_argument("--conditional-unicode",action=argparse.BooleanOptionalAction,default=True,help="Condition Unicode middle/low byte predictions on preceding bytes"); parser.add_argument("--tie-embeddings",action=argparse.BooleanOptionalAction,default=False,help="Share input code-component embeddings with output classifier weights"); parser.add_argument("--epochs",type=int,default=20); parser.add_argument("--batch-size",type=int,default=16); parser.add_argument("--d-model",type=int,default=128); parser.add_argument("--n-heads",type=int,default=4); parser.add_argument("--n-layers",type=int,default=12); parser.add_argument("--max-sequence-length",type=int,default=256); parser.add_argument("--learning-rate",type=float,default=3e-4); parser.add_argument("--patience",type=int,default=4); parser.add_argument("--shuffle-buffer-size",type=int,default=2048); parser.add_argument("--seed",type=int,default=20261220); parser.add_argument("--device",default=None); parser.add_argument("--resume-from",default=None)
    args=parser.parse_args(argv); codec=FixedWidthNaturalLanguageCodec.from_metadata(json.loads(Path(args.codebook).read_text(encoding="utf-8")))
    report=train_streaming(args.shard_dir,codec,args.output_dir,epochs=args.epochs,batch_size=args.batch_size,d_model=args.d_model,n_heads=args.n_heads,n_layers=args.n_layers,max_sequence_length=args.max_sequence_length,learning_rate=args.learning_rate,patience=args.patience,shuffle_buffer_size=args.shuffle_buffer_size,seed=args.seed,device=args.device,resume_from=args.resume_from,codebook_release_manifest=(json.loads(Path(args.codebook_release_manifest).read_text(encoding="utf-8")) if args.codebook_release_manifest else None),conditional_unicode=args.conditional_unicode,tie_embeddings=args.tie_embeddings)
    print(json.dumps(report,ensure_ascii=False,indent=2)); return 0
if __name__ == "__main__": raise SystemExit(main())