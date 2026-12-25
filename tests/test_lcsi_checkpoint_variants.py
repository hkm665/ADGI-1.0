import json

import pytest
import torch

from adgi.long_context_causal import (
    DEFAULT_LONG_CONTEXT_PRECISION_CONFIG,
    LongContextCausalTrainer,
    load_long_context_causal_checkpoint,
    save_long_context_causal_checkpoint,
)
from adgi.lcsi_checkpoint_variants import derive_sparse_lcsi_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model


def _make_dense_source(tmp_path):
    config = NativeTransformerConfig(
        vocab_size=260,
        d_model=32,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=8,
        max_position_embeddings=128,
        enable_lcsi=True,
    )
    config.validate()
    trainer = LongContextCausalTrainer(
        build_model(config),
        chunk_size=8,
        memory_slots=4,
        chunk_latent_count=2,
        gradient_horizon_chunks=2,
        memory_backend="latent_reducer",
    )
    # Nonzero gates make preservation of selected reader state observable.
    with torch.no_grad():
        for layer in trainer.model.layers:
            layer.cognitive_state_gate.fill_(0.125)
            layer.cognitive_state_cross_gate.fill_(0.25)
    optimizer_config = {"name": "AdamW", "learning_rate": 1e-3, "weight_decay": 0.0}
    precision_config = dict(DEFAULT_LONG_CONTEXT_PRECISION_CONFIG)
    tokenizer_metadata = {
        "corpus_rights_approval": {
            "approval_manifest_sha256": "a" * 64,
            "corpus_fingerprint": "b" * 64,
        }
    }
    tokenizer_fingerprint = "c" * 64
    data_manifest_sha256 = "d" * 64
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-3, weight_decay=0.0)
    source_checkpoint = tmp_path / "dense.pt"
    save_long_context_causal_checkpoint(
        str(source_checkpoint),
        trainer,
        optimizer=optimizer,
        tokenizer_fingerprint=tokenizer_fingerprint,
        data_manifest_sha256=data_manifest_sha256,
        global_step=23,
        tokenizer_metadata=tokenizer_metadata,
        optimizer_config=optimizer_config,
        precision_config=precision_config,
    )
    source_report = tmp_path / "dense-report.json"
    source_report.write_text(
        json.dumps({
            "schema": "adgi-multidocument-cmr-pretrain-v1",
            "status": "MEASURED",
            "model_config": config.to_dict(),
            "tokenizer_sha256": tokenizer_fingerprint,
            "data_manifest_sha256": data_manifest_sha256,
            "optimizer_config": optimizer_config,
            "precision_config": precision_config,
            "corpus_rights_approval": tokenizer_metadata["corpus_rights_approval"],
        }),
        encoding="utf-8",
    )
    return source_checkpoint, source_report, trainer


def test_sparse_variant_preserves_trunk_and_selected_readers_exactly(tmp_path):
    torch.set_num_threads(1)
    source_checkpoint, source_report, source_trainer = _make_dense_source(tmp_path)
    source_state = {key: value.detach().clone() for key, value in source_trainer.state_dict().items()}
    output_checkpoint = tmp_path / "sparse.pt"
    output_report = tmp_path / "sparse-report.json"

    report = derive_sparse_lcsi_checkpoint(
        source_checkpoint,
        source_report,
        output_checkpoint,
        output_report,
        layer_indices=(0, 2),
    )

    assert report["status"] == "DERIVED_NOT_TRAINED"
    assert report["selected_physical_layer_indices"] == [0, 2]
    assert report["optimizer_state_reset"] is True
    assert (
        report["source_trainable_parameter_count"] - report["retained_parameter_count"]
        == report["removed_reader_parameter_count"]
    )
    payload = torch.load(output_checkpoint, map_location="cpu", weights_only=True)
    variant_state = payload["trainer_state"]
    assert payload["global_step"] == 0
    assert payload["metadata"]["tokenizer"]["lcsi_sparse_variant"]["source_global_step"] == 23
    assert payload["metadata"]["tokenizer"]["lcsi_sparse_variant"]["selected_physical_layer_indices"] == [0, 2]

    for key, value in variant_state.items():
        assert torch.equal(value, source_state[key]), key
    removed = set(source_state) - set(variant_state)
    assert removed
    assert all(key.startswith("model.layers.1.cognitive_state_") for key in removed)
    assert not any(key.startswith("model.layers.0.cognitive_state_") for key in removed)
    assert not any(key.startswith("model.layers.2.cognitive_state_") for key in removed)
    assert sum(source_state[key].numel() for key in removed) == report["removed_reader_parameter_count"]

    target_config = NativeTransformerConfig(**report["target_model_config"])
    target = LongContextCausalTrainer(
        build_model(target_config),
        chunk_size=payload["identity"]["chunk_size"],
        memory_slots=payload["identity"]["memory_slots"],
        chunk_latent_count=payload["identity"]["chunk_latent_count"],
        activation_checkpointing=payload["identity"]["activation_checkpointing"],
        gradient_horizon_chunks=payload["identity"]["gradient_horizon_chunks"],
        memory_backend=payload["identity"]["memory_backend"],
        causal_retrieval_slots=payload["identity"]["causal_retrieval_slots"],
        causal_temporal_decay=payload["identity"]["causal_temporal_decay"],
        memory_aux_loss_coefficient=payload["identity"]["memory_aux_loss_coefficient"],
    )
    optimizer = torch.optim.AdamW(target.parameters(), lr=1e-3, weight_decay=0.0)
    restored = load_long_context_causal_checkpoint(
        str(output_checkpoint),
        target,
        optimizer=optimizer,
        tokenizer_fingerprint=payload["identity"]["tokenizer_fingerprint"],
        data_manifest_sha256=payload["identity"]["data_manifest_sha256"],
        optimizer_config={"name": "AdamW", "learning_rate": 1e-3, "weight_decay": 0.0},
        tokenizer_metadata=payload["metadata"]["tokenizer"],
        precision_config=DEFAULT_LONG_CONTEXT_PRECISION_CONFIG,
    )
    assert restored["global_step"] == 0
    assert target.model.config.lcsi_layer_indices == (0, 2)


@pytest.mark.parametrize("indices", [(2, 0), (0, 0), (), (3,), (-1, 1)])
def test_sparse_variant_rejects_invalid_layer_selection(tmp_path, indices):
    source_checkpoint, source_report, _ = _make_dense_source(tmp_path)
    with pytest.raises(ValueError):
        derive_sparse_lcsi_checkpoint(
            source_checkpoint,
            source_report,
            tmp_path / "invalid.pt",
            tmp_path / "invalid.json",
            layer_indices=indices,
        )



@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tokenizer_sha256", "e" * 64),
        ("data_manifest_sha256", "f" * 64),
        ("corpus_rights_approval", {"approval_manifest_sha256": "0" * 64, "corpus_fingerprint": "1" * 64}),
    ],
)
def test_sparse_variant_rejects_report_checkpoint_provenance_mismatch(tmp_path, field, value):
    source_checkpoint, source_report, _ = _make_dense_source(tmp_path)
    report = json.loads(source_report.read_text(encoding="utf-8"))
    report[field] = value
    source_report.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        derive_sparse_lcsi_checkpoint(
            source_checkpoint,
            source_report,
            tmp_path / "sparse.pt",
            tmp_path / "sparse.json",
            layer_indices=(0, 2),
        )


def test_sparse_variant_refuses_to_overwrite_source_artifacts(tmp_path):
    source_checkpoint, source_report, _ = _make_dense_source(tmp_path)
    original_checkpoint = source_checkpoint.read_bytes()
    with pytest.raises(ValueError, match="must not overwrite"):
        derive_sparse_lcsi_checkpoint(
            source_checkpoint,
            source_report,
            source_checkpoint,
            tmp_path / "sparse.json",
            layer_indices=(0, 2),
        )
    assert source_checkpoint.read_bytes() == original_checkpoint
