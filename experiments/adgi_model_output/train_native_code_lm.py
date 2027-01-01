"""Train the native ADGI next-code Transformer on raw-text JSONL corpora.

Input JSONL records contain document_id and text. Documents are split before
encoding; chunks never cross document boundaries. The codec operates directly
on original Unicode strings, without a conventional tokenizer.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import unicodedata
from typing import Iterable, Mapping, Sequence

try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("PyTorch is required for native ADGI training") from exc

from adgi.native_code_transformer import ADGINativeCodeLanguageModel
from adgi.codebook_registry import checkpoint_release_binding
from experiments.adgi_model_output.native_code_evaluation_contract import EVALUATOR_VERSION, EVIDENCE_SCHEMA, evaluation_config, evaluation_runtime, evaluation_source_identity

from adgi.natural_language_codec import (
    BOS_CODE,
    EOS_CODE,
    PAD_CODE,
    FixedWidthNaturalLanguageCodec,
)


DEFAULT_NATURAL_LANGUAGE_PROTOTYPE_LAYERS = 12


def corpus_sha256(corpus: Sequence[Mapping[str, str]]) -> str:
    """Fingerprint the ordered document IDs and exact source text used for training."""
    canonical = json.dumps(
        [{"document_id": row["document_id"], "text": row["text"]} for row in corpus],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_corpus(path: str | Path) -> list[dict[str, str]]:
    """Load UTF-8 JSONL with unique stable document IDs and original text."""
    rows = []
    seen = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"line {line_number} must contain a JSON object")
            document_id, text = row.get("document_id"), row.get("text")
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError(f"line {line_number} document_id must be non-empty text")
            if not isinstance(text, str) or not text:
                raise ValueError(f"line {line_number} text must be non-empty text")
            if document_id in seen:
                raise ValueError(f"duplicate document_id: {document_id}")
            seen.add(document_id)
            rows.append({"document_id": document_id, "text": text})
    if len(rows) < 3:
        raise ValueError("at least three distinct documents are required for train/validation/test")
    return rows


def split_documents(
    rows: Sequence[Mapping[str, str]],
    *,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
) -> dict[str, list[Mapping[str, str]]]:
    """Deterministic content-group split; normalized exact duplicates stay together."""
    if not (0.0 < train_fraction < 1.0 and 0.0 < validation_fraction < 1.0):
        raise ValueError("split fractions must be in (0, 1)")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("train_fraction + validation_fraction must be below 1")
    ids = [row["document_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("document_id values must be unique before splitting")
    groups = {}
    for row in rows:
        normalized = unicodedata.normalize("NFC", " ".join(row["text"].split()))
        if not normalized:
            raise ValueError("documents must contain non-whitespace text")
        groups.setdefault(normalized, []).append(row)
    if len(groups) < 3:
        raise ValueError("at least three distinct normalized document contents are required")
    ordered = sorted(
        groups.items(),
        key=lambda item: hashlib.sha256(item[0].encode("utf-8")).digest(),
    )
    n = len(ordered)
    n_train = max(1, int(n * train_fraction))
    n_validation = max(1, int(n * validation_fraction))
    if n_train + n_validation >= n:
        n_train = n - n_validation - 1
    if n_train < 1:
        raise ValueError("not enough distinct content groups to populate all three splits")
    partitions = {
        "train": ordered[:n_train],
        "validation": ordered[n_train:n_train + n_validation],
        "test": ordered[n_train + n_validation:],
    }
    return {
        name: [row for _, group_rows in groups_in_split for row in group_rows]
        for name, groups_in_split in partitions.items()
    }


def encode_document_chunks(
    text: str,
    codec: FixedWidthNaturalLanguageCodec,
    *,
    max_input_length: int,
) -> list[list[int]]:
    """Encode raw text and split it into BOS...EOS chunks without crossing docs.

    Each chunk has at most max_input_length input positions after the one-step
    shift. Context resets at chunk boundaries; this is explicit and reproducible.
    """
    if isinstance(max_input_length, bool) or not isinstance(max_input_length, int) or max_input_length < 2:
        raise ValueError("max_input_length must be an integer >= 2")
    payload = codec.encode(text, add_bos=False, add_eos=False)
    payload_per_chunk = max_input_length - 1
    if not payload:
        return [[BOS_CODE, EOS_CODE]]
    chunks = []
    for start in range(0, len(payload), payload_per_chunk):
        part = payload[start:start + payload_per_chunk]
        chunks.append([BOS_CODE, *part, EOS_CODE])
    return chunks


def build_examples(
    rows: Sequence[Mapping[str, str]],
    codec: FixedWidthNaturalLanguageCodec,
    *,
    max_input_length: int,
) -> list[dict]:
    examples = []
    for row in rows:
        for chunk_index, sequence in enumerate(
            encode_document_chunks(row["text"], codec, max_input_length=max_input_length)
        ):
            examples.append({
                "document_id": row["document_id"],
                "chunk_index": chunk_index,
                "input": sequence[:-1],
                "target": sequence[1:],
            })
    if not examples:
        raise ValueError("split produced no training examples")
    return examples


def _batch(examples: Sequence[Mapping], device):
    max_length = max(len(row["input"]) for row in examples)
    inputs = torch.full((len(examples), max_length), PAD_CODE, dtype=torch.long, device=device)
    targets = torch.full_like(inputs, PAD_CODE)
    for index, row in enumerate(examples):
        length = len(row["input"])
        inputs[index, :length] = torch.tensor(row["input"], dtype=torch.long, device=device)
        targets[index, :length] = torch.tensor(row["target"], dtype=torch.long, device=device)
    return inputs, targets


def evaluate(model, examples, *, batch_size: int, device) -> dict[str, float | int]:
    model.eval()
    total_nll = 0.0
    total_codes = 0
    unicode_codepoints = 0
    unicode_nll_sum = 0.0
    unicode_byte_correct = 0
    unicode_codepoint_correct = 0
    unicode_valid_codepoints = 0
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            inputs, targets = _batch(examples[start:start + batch_size], device)
            result = model(inputs, targets)
            count = int(result["active_count"].item())
            total_nll += float(result["loss"].item()) * count
            total_codes += count
            unicode_metrics = model.objective.unicode_evaluation(
                result["hidden_states"], targets
            )
            unicode_codepoints += unicode_metrics["unicode_codepoints"]
            unicode_nll_sum += unicode_metrics["unicode_nll_sum"]
            unicode_byte_correct += unicode_metrics["unicode_byte_correct"]
            unicode_codepoint_correct += unicode_metrics["unicode_codepoint_correct"]
            unicode_valid_codepoints += unicode_metrics["unicode_valid_codepoints"]
    if total_codes == 0:
        raise ValueError("evaluation split contains no active target codes")
    byte_count = 3 * unicode_codepoints
    return {
        "nll_per_code": total_nll / total_codes,
        "nll_sum": total_nll,
        "perplexity": math.exp(min(total_nll / total_codes, 80.0)),
        "active_codes": total_codes,
        "examples": len(examples),
        "unicode_codepoints": unicode_codepoints,
        "unicode_nll_per_byte": unicode_nll_sum / byte_count if byte_count else 0.0,
        "unicode_byte_accuracy": unicode_byte_correct / byte_count if byte_count else 0.0,
        "unicode_codepoint_accuracy": unicode_codepoint_correct / unicode_codepoints if unicode_codepoints else 0.0,
        "unicode_greedy_valid_rate": unicode_valid_codepoints / unicode_codepoints if unicode_codepoints else 0.0,
    }


def _atomic_write_text(content: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_torch_save(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _checkpoint_payload(
    model, optimizer, scheduler, *, epoch, best_validation, stale_epochs,
    config, training_config, codec, history, corpus_digest, device, best_checkpoint,
    codebook_release_binding=None,
):
    return {
        "schema": "adgi-native-code-lm-checkpoint-v1",
        "device_type": torch.device(device).type,
        "epoch": epoch,
        "best_validation_nll": best_validation,
        "stale_epochs": stale_epochs,
        "model_config": config,
        "parameter_counts": {
            "total": sum(parameter.numel() for parameter in model.parameters()),
            "trainable": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
            "frozen": sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad),
            "unicode_conditioning_embeddings": (
                model.objective.high_context.weight.numel() + model.objective.middle_context.weight.numel()
            ),
        },
        "training_config": training_config,
        "scheduler_state": scheduler.state_dict(),
        "codebook_metadata": codec.to_metadata(),
        "codebook_sha256": codec.codebook_sha256,
        "codebook_release_binding": codebook_release_binding,
        "corpus_sha256": corpus_digest,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python_rng_state": random.getstate(),
        "history": history,
        "best_checkpoint": best_checkpoint,
    }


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
def _validate_best_checkpoint_file(best_source, model, codec, config, corpus_digest, history, best_validation, codebook_release_binding=None):
    best = best_source if isinstance(best_source, Mapping) else torch.load(best_source, map_location="cpu", weights_only=False)
    if not isinstance(best, Mapping):
        raise ValueError("best checkpoint must contain a mapping")
    required = ("schema", "model_config", "codebook_metadata", "codebook_sha256", "corpus_sha256", "model_state", "best_epoch", "best_validation")
    missing = [key for key in required if key not in best]
    if missing:
        raise ValueError(f"best checkpoint is missing required fields: {', '.join(missing)}")
    expected_epoch = min(range(1, len(history) + 1), key=lambda index: history[index - 1]["validation_nll_per_code"])
    if best["schema"] != "adgi-native-code-lm-best-v1" or best["model_config"] != config:
        raise ValueError("best checkpoint schema/model configuration mismatch")
    if best["codebook_metadata"] != codec.to_metadata() or best["codebook_sha256"] != codec.codebook_sha256:
        raise ValueError("best checkpoint codebook mismatch")
    if best["corpus_sha256"] != corpus_digest:
        raise ValueError("best checkpoint corpus mismatch")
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


def _load_resume(path: Path, best_path: Path, model, optimizer, scheduler, codec, config, training_config, corpus_digest, device, codebook_release_binding=None):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("native ADGI checkpoint must contain a mapping")
    required = ("schema", "epoch", "best_validation_nll", "stale_epochs", "model_config", "training_config", "scheduler_state", "codebook_metadata", "codebook_sha256", "corpus_sha256", "model_state", "optimizer_state", "torch_rng_state", "python_rng_state", "history")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(f"native ADGI checkpoint is missing required fields: {', '.join(missing)}")
    if not isinstance(checkpoint["history"], list):
        raise ValueError("checkpoint history must be a list")
    saved_stale_epochs = checkpoint["stale_epochs"]
    if isinstance(saved_stale_epochs, bool) or not isinstance(saved_stale_epochs, int) or saved_stale_epochs < 0:
        raise ValueError("checkpoint stale_epochs must be a non-negative integer")
    if not isinstance(checkpoint["model_state"], Mapping) or not isinstance(checkpoint["optimizer_state"], Mapping) or not isinstance(checkpoint["scheduler_state"], Mapping):
        raise ValueError("checkpoint model/optimizer/scheduler state must be mappings")
    _validate_rng_checkpoint(checkpoint, device)
    if not isinstance(checkpoint["best_validation_nll"], (int, float)) or isinstance(checkpoint["best_validation_nll"], bool) or not math.isfinite(checkpoint["best_validation_nll"]):
        raise ValueError("checkpoint best_validation_nll must be finite")
    saved_device_type = checkpoint.get("device_type")
    if saved_device_type is None:
        saved_device_type = "cuda" if checkpoint.get("cuda_rng_states") is not None else "cpu"
    target_device_type = torch.device(device).type
    if saved_device_type != target_device_type:
        raise ValueError(f"cannot resume {saved_device_type} checkpoint on {target_device_type}; exact epoch-boundary resume requires the same device type")
    if checkpoint.get("schema") != "adgi-native-code-lm-checkpoint-v1":
        raise ValueError("unsupported native ADGI checkpoint schema")
    if checkpoint.get("codebook_sha256") != codec.codebook_sha256:
        raise ValueError("checkpoint codebook digest does not match the supplied codec")
    if checkpoint.get("codebook_metadata") != codec.to_metadata():
        raise ValueError("checkpoint codebook metadata does not match the supplied codec")
    if checkpoint.get("codebook_release_binding") != codebook_release_binding:
        raise ValueError("checkpoint codebook release identity does not match")
    if checkpoint.get("corpus_sha256") != corpus_digest:
        raise ValueError("checkpoint corpus digest does not match the supplied training corpus")
    if checkpoint.get("model_config") != config:
        raise ValueError("checkpoint model configuration does not match")
    saved_training_config = checkpoint.get("training_config")
    if not isinstance(saved_training_config, Mapping):
        raise ValueError("checkpoint training_config must be a mapping")
    saved_immutable = {key: value for key, value in saved_training_config.items() if key not in {"epochs", "activation_request_dictionary_codes"}}
    # Activation is an explicit per-resume operation, not a model-identity mismatch.
    # Pre-registry checkpoints did not carry this optional configuration key.
    saved_immutable.setdefault("codebook_release_binding", None)
    requested_immutable = {key: value for key, value in training_config.items() if key not in {"epochs", "activation_request_dictionary_codes"}}
    if saved_immutable != requested_immutable:
        raise ValueError("checkpoint training configuration does not match (only total epochs may be extended)")
    completed_epoch = checkpoint.get("epoch")
    if isinstance(completed_epoch, bool) or not isinstance(completed_epoch, int) or completed_epoch < 1:
        raise ValueError("checkpoint epoch must be a positive integer")
    if training_config.get("epochs", 0) < completed_epoch:
        raise ValueError("requested total epochs cannot be less than the checkpoint epoch")
    _validate_checkpoint_history(checkpoint["history"], completed_epoch, checkpoint["best_validation_nll"], saved_stale_epochs)
    if "best_checkpoint" in checkpoint:
        best_checkpoint = checkpoint["best_checkpoint"]
        _validate_best_checkpoint_file(best_checkpoint, model, codec, config, corpus_digest, checkpoint["history"], checkpoint["best_validation_nll"], codebook_release_binding)
    else:
        # Legacy v1 checkpoints rely on their separately saved best.pt artifact.
        _validate_best_checkpoint_file(best_path, model, codec, config, corpus_digest, checkpoint["history"], checkpoint["best_validation_nll"], codebook_release_binding)
        best_checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    _preflight_training_state(model, optimizer, scheduler, checkpoint)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    scheduler.T_max = int(training_config["epochs"])
    for group, scheduled_lr in zip(optimizer.param_groups, scheduler._get_closed_form_lr()):
        group["lr"] = scheduled_lr
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.device(device).type == "cuda":
        torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng_states"]])
    random.setstate(checkpoint["python_rng_state"])
    if "best_checkpoint" in checkpoint:
        _atomic_torch_save(best_checkpoint, best_path)
    return (
        int(checkpoint["epoch"]) + 1,
        float(checkpoint["best_validation_nll"]),
        saved_stale_epochs,
        list(checkpoint.get("history", [])),
        best_checkpoint,
    )


def train(
    corpus: Sequence[Mapping[str, str]],
    codec: FixedWidthNaturalLanguageCodec,
    output_dir: str | Path,
    *,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = DEFAULT_NATURAL_LANGUAGE_PROTOTYPE_LAYERS,
    ff_dim: int | None = None,
    dropout: float = 0.1,
    max_sequence_length: int = 256,
    batch_size: int = 16,
    epochs: int = 20,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    patience: int = 4,
    seed: int = 20261220,
    device: str | None = None,
    resume_from: str | Path | None = None,
    codebook_release_manifest: Mapping[str, object] | None = None,
    activate_dictionary_codes: Sequence[int] = (),
    conditional_unicode: bool = True,
    tie_embeddings: bool = False,
    share_unicode_context_embeddings: bool = False,
    unicode_interaction_mode: str = "additive",
    unicode_interaction_rank: int = 16,
) -> dict:
    if not isinstance(conditional_unicode, bool):
        raise TypeError("conditional_unicode must be a bool")
    if not isinstance(tie_embeddings, bool):
        raise TypeError("tie_embeddings must be a bool")
    if not isinstance(share_unicode_context_embeddings, bool):
        raise TypeError("share_unicode_context_embeddings must be a bool")
    if unicode_interaction_mode not in ("additive", "full", "pairwise_only", "additive_control", "shuffled_control"):
        raise ValueError("unsupported unicode_interaction_mode")
    if isinstance(unicode_interaction_rank, bool) or not isinstance(unicode_interaction_rank, int) or unicode_interaction_rank <= 0:
        raise ValueError("unicode_interaction_rank must be a positive integer")
    for name, value in (("batch_size", batch_size), ("epochs", epochs), ("patience", patience)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if ff_dim is None:
        ff_dim = 4 * d_model
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    activation_codes = tuple(activate_dictionary_codes)
    if any(isinstance(code, bool) or not isinstance(code, int) for code in activation_codes):
        raise TypeError("activate_dictionary_codes must contain integers")
    if len(activation_codes) != len(set(activation_codes)):
        raise ValueError("activate_dictionary_codes must not contain duplicates")
    unknown_activation_codes = sorted(set(activation_codes) - {entry.code for entry in codec.entries})
    if unknown_activation_codes:
        raise ValueError(f"cannot activate unknown dictionary code: {unknown_activation_codes[0]}")
    codebook_binding = checkpoint_release_binding(codec, codebook_release_manifest)
    corpus_digest = corpus_sha256(corpus)
    splits = split_documents(corpus)
    examples = {
        name: build_examples(rows, codec, max_input_length=max_sequence_length)
        for name, rows in splits.items()
    }
    config = {
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "ff_dim": ff_dim,
        "dropout": dropout,
        "max_sequence_length": max_sequence_length,
        "causal": True,
        "conditional_unicode": conditional_unicode,
        "share_unicode_context_embeddings": share_unicode_context_embeddings,
    }
    if unicode_interaction_mode != "additive":
        config["unicode_interaction_mode"] = unicode_interaction_mode
        config["unicode_interaction_rank"] = unicode_interaction_rank
    if tie_embeddings:
        config["tie_embeddings"] = True
    model = ADGINativeCodeLanguageModel(
        dictionary_codes=[entry.code for entry in codec.entries],
        **config,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    training_config = {
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "patience": patience,
        "seed": seed,
        "codebook_release_binding": codebook_binding,
        "activation_request_dictionary_codes": list(activation_codes),
    }
    if tie_embeddings:
        training_config["tie_embeddings"] = True
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    start_epoch, best_validation, stale_epochs, history, best_checkpoint = 1, float("inf"), 0, [], None
    if resume_from is not None:
        best_path = output / "best.pt"
        start_epoch, best_validation, stale_epochs, history, best_checkpoint = _load_resume(
            Path(resume_from), best_path, model, optimizer, scheduler, codec,
            config, training_config, corpus_digest, device, codebook_binding
        )
    if activation_codes and (start_epoch > epochs or stale_epochs >= patience):
        raise ValueError(
            "dictionary activation requires at least one remaining training epoch; "
            "extend total epochs or resume before early stopping is exhausted"
        )
    if activation_codes:
        current_codes = [
            code for code, active in zip(
                model.objective.dictionary_codes.tolist(),
                model.objective.active_dictionary_mask.tolist(),
            ) if active
        ]
        model.objective.set_active_dictionary_codes(
            sorted(set(current_codes).union(activation_codes))
        )
        if best_checkpoint is not None:
            # Keep the best weights, but carry the explicitly expanded output
            # support into the best artifact as well as the live last checkpoint.
            best_checkpoint = copy.deepcopy(best_checkpoint)
            best_checkpoint["model_state"]["objective.active_dictionary_mask"] = (
                model.objective.active_dictionary_mask.detach().cpu().clone()
            )
            _atomic_torch_save(best_checkpoint, output / "best.pt")

    report_path = output / "training_report.json"
    report_path.unlink(missing_ok=True)

    trained_epoch = False
    for epoch in (range(start_epoch, epochs + 1) if stale_epochs < patience else ()):
        trained_epoch = True
        epoch_learning_rate = float(optimizer.param_groups[0]["lr"])
        model.train()
        order = list(range(len(examples["train"])))
        random.shuffle(order)
        total_nll, total_codes = 0.0, 0
        for offset in range(0, len(order), batch_size):
            selected = [examples["train"][index] for index in order[offset:offset + batch_size]]
            inputs, targets = _batch(selected, device)
            optimizer.zero_grad(set_to_none=True)
            result = model(inputs, targets)
            loss = result["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            count = int(result["active_count"].item())
            total_nll += float(loss.detach().item()) * count
            total_codes += count
        scheduler.step()
        validation = evaluate(
            model, examples["validation"], batch_size=batch_size, device=device
        )
        train_nll = total_nll / max(1, total_codes)
        improved = validation["nll_per_code"] < best_validation
        if improved:
            best_validation = float(validation["nll_per_code"])
            stale_epochs = 0
            best_checkpoint = {
                "schema": "adgi-native-code-lm-best-v1",
                "model_config": config,
                "codebook_metadata": codec.to_metadata(),
                "codebook_sha256": codec.codebook_sha256,
                "codebook_release_binding": codebook_binding,
                "corpus_sha256": corpus_digest,
                "model_state": copy.deepcopy(model.state_dict()),
                "best_epoch": epoch,
                "best_validation": validation,
            }
            _atomic_torch_save(best_checkpoint, output / "best.pt")
        else:
            stale_epochs += 1
        history.append({
            "epoch": epoch,
            "train_nll_per_code": train_nll,
            "validation_nll_per_code": validation["nll_per_code"],
            "validation_perplexity": validation["perplexity"],
            "validation_unicode_nll_per_byte": validation["unicode_nll_per_byte"],
            "validation_unicode_byte_accuracy": validation["unicode_byte_accuracy"],
            "validation_unicode_codepoint_accuracy": validation["unicode_codepoint_accuracy"],
            "validation_unicode_greedy_valid_rate": validation["unicode_greedy_valid_rate"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "learning_rate_used": epoch_learning_rate,
        })
        _atomic_torch_save(
            _checkpoint_payload(
                model, optimizer, scheduler,
                epoch=epoch,
                best_validation=best_validation,
                stale_epochs=stale_epochs,
                config=config,
                training_config=training_config,
                codec=codec,
                history=history,
                corpus_digest=corpus_digest,
                device=device,
                best_checkpoint=best_checkpoint,
                codebook_release_binding=codebook_binding,
            ),
            output / "last.pt",
        )
        if stale_epochs >= patience:
            break

    best = torch.load(output / "best.pt", map_location=device, weights_only=False)
    if best.get("codebook_sha256") != codec.codebook_sha256:
        raise ValueError("best checkpoint codebook digest mismatch")
    if best.get("corpus_sha256") != corpus_digest:
        raise ValueError("best checkpoint corpus digest mismatch")
    model.load_state_dict(best["model_state"], strict=True)
    test_eval_config = evaluation_config("adgi-native-code-lm-training-report-v1", training_config, config)
    test_metrics = evaluate(model, examples["test"], batch_size=test_eval_config["batch_size"], device=device)
    split_document_ids = {
        name: sorted(row["document_id"] for row in rows)
        for name, rows in splits.items()
    }
    split_manifest_sha256 = hashlib.sha256(
        json.dumps(split_document_ids, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    last_checkpoint_path = output / "last.pt"
    if not trained_epoch and resume_from is not None:
        last_checkpoint_path = Path(resume_from)
    last_checkpoint = torch.load(last_checkpoint_path, map_location="cpu", weights_only=False)
    best_checkpoint_path = output / "best.pt"
    artifact_manifest = {
        "last_checkpoint": {
            "file": last_checkpoint_path.name,
            "sha256": hashlib.sha256(last_checkpoint_path.read_bytes()).hexdigest(),
            "epoch": last_checkpoint["epoch"],
        },
        "best_checkpoint": {
            "file": best_checkpoint_path.name,
            "sha256": hashlib.sha256(best_checkpoint_path.read_bytes()).hexdigest(),
            "epoch": best["best_epoch"],
        },
    }
    test_data_path = output / "test_evaluation_data.jsonl"
    test_data_text = "".join(
        json.dumps({"document_id": row["document_id"], "text": row["text"]}, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in splits["test"]
    )
    _atomic_write_text(test_data_text, test_data_path)
    codebook_path = output / "test_evaluation_codebook.json"
    codebook_text = json.dumps(codec.to_metadata(), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    _atomic_write_text(codebook_text, codebook_path)
    test_evaluation_evidence = {
        "schema": EVIDENCE_SCHEMA,
        "evaluator_version": EVALUATOR_VERSION,
        "runtime": evaluation_runtime(device),
        "evaluator_source": evaluation_source_identity(__file__),
        "status": "inputs-preserved-replay-pending",
        "split": "test",
        "data": {"file": test_data_path.name, "sha256": hashlib.sha256(test_data_path.read_bytes()).hexdigest(), "records": len(splits["test"]), "bytes": test_data_path.stat().st_size},
        "codebook": {"file": codebook_path.name, "sha256": hashlib.sha256(codebook_path.read_bytes()).hexdigest()},
        "source_corpus_sha256": corpus_digest,
        "test_split_sha256": hashlib.sha256(json.dumps([{"document_id": row["document_id"], "text": row["text"]} for row in splits["test"]], ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest(),
        "max_sequence_length": max_sequence_length,
        "batch_size": batch_size,
        "evaluation_config": test_eval_config,
    }
    report = {
        "schema": "adgi-native-code-lm-training-report-v1",
        "device": str(device),
        "split_document_ids": split_document_ids,
        "split_manifest_sha256": split_manifest_sha256,
        "model_config": config,
        "training_config": training_config,
        "codebook_sha256": codec.codebook_sha256,
        "codebook_release_binding": codebook_binding,
        "split_document_counts": {name: len(rows) for name, rows in splits.items()},
        "split_unique_content_counts": {
            name: len({unicodedata.normalize("NFC", " ".join(row["text"].split())) for row in rows})
            for name, rows in splits.items()
        },
        "split_example_counts": {name: len(rows) for name, rows in examples.items()},
        "corpus_sha256": corpus_digest,
        "artifact_manifest": artifact_manifest,
        "test_evaluation_evidence": test_evaluation_evidence,
        "test_evaluated_checkpoint": {
            "file": best_checkpoint_path.name,
            "sha256": hashlib.sha256(best_checkpoint_path.read_bytes()).hexdigest(),
            "epoch": best["best_epoch"],
        },
        "best_epoch": best["best_epoch"],
        "best_validation": best["best_validation"],
        "test": test_metrics,
        "history": history,
        "limitations": [
            "The deterministic split groups exact NFC/whitespace-normalized duplicate documents together; near-duplicate and source-provenance audits remain the dataset curator's responsibility.",
            "Chunk boundaries reset context with BOS and EOS; no cross-chunk attention is retained.",
            "Perplexity is measured per ADGI code unit and is not directly comparable to conventional tokenizer perplexity.",
            "The current loader and encoded examples are held in memory; this baseline is not yet a sharded or streaming large-corpus pipeline.",
            "No claim of semantic understanding or compression benefit follows from next-code NLL alone.",
        ],
    }
    report_path = output / "training_report.json"
    _atomic_write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", report_path)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="JSONL with document_id and text")
    parser.add_argument("--codebook", required=True, help="ADGI codec metadata JSON")
    parser.add_argument("--codebook-release-manifest", default=None, help="Optional append-only codebook release manifest JSON")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=DEFAULT_NATURAL_LANGUAGE_PROTOTYPE_LAYERS)
    parser.add_argument("--conditional-unicode", action=argparse.BooleanOptionalAction, default=True, help="Condition Unicode middle/low byte predictions on preceding bytes")
    parser.add_argument("--tie-embeddings", action=argparse.BooleanOptionalAction, default=False, help="Share input code-component embeddings with corresponding output classifier weights")
    parser.add_argument("--unicode-interaction-mode", choices=("additive", "full", "pairwise_only", "additive_control", "shuffled_control"), default="additive")
    parser.add_argument("--unicode-interaction-rank", type=int, default=16)
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--activate-dictionary-code", type=int, action="append", default=[], help="Explicitly activate a registered dictionary code (repeatable)")
    args = parser.parse_args(argv)
    codec_data = json.loads(Path(args.codebook).read_text(encoding="utf-8"))
    codec = FixedWidthNaturalLanguageCodec.from_metadata(codec_data)
    corpus = load_corpus(args.corpus)
    report = train(
        corpus, codec, args.output_dir,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        max_sequence_length=args.max_sequence_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
        resume_from=args.resume_from,
        codebook_release_manifest=(json.loads(Path(args.codebook_release_manifest).read_text(encoding="utf-8")) if args.codebook_release_manifest else None),
        activate_dictionary_codes=args.activate_dictionary_code,
        conditional_unicode=args.conditional_unicode,
        tie_embeddings=args.tie_embeddings,
        unicode_interaction_mode=args.unicode_interaction_mode,
        unicode_interaction_rank=args.unicode_interaction_rank,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
