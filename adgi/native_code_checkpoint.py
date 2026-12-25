"""Strict loading of trained native ADGI code-model checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("PyTorch is required to load native ADGI checkpoints") from exc

from .native_code_transformer import ADGINativeCodeLanguageModel
from .natural_language_codec import FixedWidthNaturalLanguageCodec
from .codebook_registry import verify_checkpoint_release_binding


SUPPORTED_CHECKPOINT_SCHEMAS = {
    "adgi-native-code-lm-best-v1",
    "adgi-native-code-lm-checkpoint-v1",
}


def load_native_code_checkpoint(
    path: str | Path,
    codec: FixedWidthNaturalLanguageCodec,
    *,
    device: str | torch.device = "cpu",
):
    """Load a best/last checkpoint only when its exact codebook binding matches.

    Returns (model, checkpoint_info). This loader intentionally does not infer
    codebook compatibility from vocabulary size: it verifies exact metadata,
    digest, and the dictionary-code identity buffers after strict state loading.
    """
    if not isinstance(codec, FixedWidthNaturalLanguageCodec):
        raise TypeError("codec must be FixedWidthNaturalLanguageCodec")
    target_device = torch.device(device)
    checkpoint = torch.load(Path(path), map_location=target_device, weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("native ADGI checkpoint must contain a mapping")
    schema = checkpoint.get("schema")
    if schema not in SUPPORTED_CHECKPOINT_SCHEMAS:
        raise ValueError("unsupported native ADGI checkpoint schema")
    if checkpoint.get("codebook_sha256") != codec.codebook_sha256:
        raise ValueError("checkpoint codebook digest does not match the supplied codec")
    if checkpoint.get("codebook_metadata") != codec.to_metadata():
        raise ValueError("checkpoint codebook metadata/version does not match the supplied codec")
    release_binding = checkpoint.get("codebook_release_binding")
    if release_binding is not None and not verify_checkpoint_release_binding(codec, release_binding):
        raise ValueError("checkpoint codebook release identity does not match the supplied codec")
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, Mapping):
        raise ValueError("checkpoint model_config must be a mapping")
    config = dict(model_config)
    if config.get("causal") is not True:
        raise ValueError("native next-code checkpoint must use a causal encoder")
    model = ADGINativeCodeLanguageModel(
        dictionary_codes=[entry.code for entry in codec.entries],
        **config,
    ).to(target_device)
    state = checkpoint.get("model_state")
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint model_state must be a mapping")
    model.load_state_dict(state, strict=True)
    expected_codes = [entry.code for entry in codec.entries]
    embedding_codes = model.encoder.code_embedding.dictionary_codes.detach().cpu().tolist()
    objective_codes = model.objective.dictionary_codes.detach().cpu().tolist()
    if embedding_codes != expected_codes or objective_codes != expected_codes:
        raise ValueError("checkpoint model dictionary-code identity does not match the codec")
    model.eval()
    info = {
        "schema": schema,
        "codebook_sha256": codec.codebook_sha256,
        "codebook_release_binding": release_binding,
        "model_config": config,
        "epoch": checkpoint.get("epoch"),
        "best_epoch": checkpoint.get("best_epoch"),
        "best_validation": checkpoint.get("best_validation"),
    }
    return model, info
