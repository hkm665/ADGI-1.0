import torch
import pytest

from adgi.long_context_causal import (
    LongContextCausalTrainer,
    load_long_context_causal_checkpoint,
    save_long_context_causal_checkpoint,
)
from adgi.native_transformer import NativeTransformerConfig, build_model


def _model(*, layers=2, max_seq_len=8, d_model=32):
    config = NativeTransformerConfig(
        vocab_size=64,
        d_model=d_model,
        n_layers=layers,
        n_heads=4,
        n_kv_heads=2,
        d_ff=d_model * 2,
        max_seq_len=max_seq_len,
        max_position_embeddings=max(64, max_seq_len),
        enable_lcsi=True,
        dropout=0.0,
    )
    model = build_model(config)
    # Open zero-initialized cross-attention gates so the memory encoder itself
    # receives gradients in the same step, not only the gates.
    for layer in model.layers:
        layer.cognitive_state_cross_gate.data.fill_(0.1)
    return model


def _active_layer_parameters(layer):
    return (
        list(layer.attn_norm.parameters())
        + list(layer.attention.parameters())
        + list(layer.ffn_norm.parameters())
        + list(layer.feed_forward.parameters())
        + list(layer.cognitive_state_cross_q.parameters())
        + list(layer.cognitive_state_cross_k.parameters())
        + list(layer.cognitive_state_cross_v.parameters())
        + list(layer.cognitive_state_cross_o.parameters())
        + [layer.cognitive_state_cross_gate]
    )


def test_single_chunk_causal_objective_matches_native_next_token_loss():
    torch.manual_seed(7)
    model = _model()
    model.eval()
    tokens = torch.tensor([[4, 8, 12, 16, 20, 24]])
    expected = model(tokens, labels=tokens)["language_model_loss"]
    trainer = LongContextCausalTrainer(model, chunk_size=8, memory_slots=3, chunk_latent_count=2)
    actual = trainer(tokens, return_chunk_logits=True)
    reference = model(tokens[:, :-1], return_hidden_states=True)
    assert torch.allclose(actual["lm_loss"], expected, atol=1e-6, rtol=1e-6)
    assert torch.allclose(actual["chunk_logits"][0], reference["logits"], atol=1e-6, rtol=1e-6)
    assert actual["target_tokens"] == 5
    assert torch.equal(actual["target_coverage"], torch.ones(5, dtype=torch.int16))
    assert actual["target_coverage_exactly_once"] is True


def test_chunk_boundary_targets_are_scored_exactly_once():
    model = _model(max_seq_len=4)
    trainer = LongContextCausalTrainer(model, chunk_size=3, memory_slots=3, chunk_latent_count=2)
    tokens = torch.tensor([[4, 5, 6, 7, 8, 9, 10]])
    result = trainer(tokens)
    assert result["chunk_ranges"] == [(0, 3), (3, 6)]
    assert result["chunk_target_ranges"] == [(1, 4), (4, 7)]
    assert result["chunk_target_counts"] == [3, 3]
    assert result["target_tokens"] == 6
    assert torch.equal(result["target_coverage"], torch.ones(6, dtype=torch.int16))
    assert result["target_coverage_count"] == 6
    assert result["target_coverage_exactly_once"] is True
    assert result["memory_updates"] == 1
    assert result["executed_token_layer_evaluations"] == 6 * model.config.n_layers


def test_future_chunk_tokens_cannot_change_earlier_chunk_logits():
    torch.manual_seed(11)
    model = _model(max_seq_len=4)
    model.eval()
    trainer = LongContextCausalTrainer(model, chunk_size=3, memory_slots=3, chunk_latent_count=2)
    first = torch.tensor([[4, 5, 6, 7, 8, 9]])
    changed_future = torch.tensor([[4, 5, 6, 31, 32, 33]])
    out_a = trainer(first, return_chunk_logits=True)
    out_b = trainer(changed_future, return_chunk_logits=True)
    assert torch.equal(out_a["chunk_logits"][0], out_b["chunk_logits"][0])
    assert torch.equal(out_a["chunk_hidden_checksums"][0], out_b["chunk_hidden_checksums"][0])
    assert not torch.equal(out_a["chunk_hidden_checksums"][1], out_b["chunk_hidden_checksums"][1])


def test_chunked_causal_loss_backpropagates_through_all_layers_and_memory():
    torch.manual_seed(19)
    model = _model(layers=4, max_seq_len=4)
    trainer = LongContextCausalTrainer(model, chunk_size=3, memory_slots=3, chunk_latent_count=2)
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-3)
    tokens = torch.tensor([[4, 7, 9, 12, 15, 18]])
    before = model.token_embedding.weight.detach().clone()
    result = trainer(tokens)
    result["loss"].backward()
    for index, layer in enumerate(model.layers):
        grads = [p.grad for p in _active_layer_parameters(layer) if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), index
        assert any(torch.count_nonzero(g).item() for g in grads), index
    reducer_grads = [p.grad for p in trainer.memory_reducer.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in reducer_grads)
    assert any(torch.count_nonzero(g).item() for g in reducer_grads)
    optimizer.step()
    assert not torch.equal(before, model.token_embedding.weight.detach())


def test_tbptt_horizon_one_keeps_finite_gradients_across_optimizer_steps():
    torch.manual_seed(3801)
    model = _model(layers=48, max_seq_len=4, d_model=16)
    trainer = LongContextCausalTrainer(
        model,
        chunk_size=2,
        memory_slots=2,
        chunk_latent_count=2,
        gradient_horizon_chunks=1,
    )
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-4)
    documents = (
        torch.tensor([[4, 8, 12, 16, 20, 24, 28, 32, 36]]),
        torch.tensor([[5, 9, 13, 17, 21, 25, 29, 33, 37]]),
    )
    for step, tokens in enumerate(documents, start=1):
        optimizer.zero_grad(set_to_none=True)
        result = trainer.backward_document(tokens)
        assert result["backward_strategy"] == "WINDOWED_TBPTT"
        assert result["streaming_backward_windows"] == 4
        assert result["target_coverage_exactly_once"] is True
        assert torch.isfinite(result["memory_aux_loss"])
        assert result["memory_aux_loss"].item() > 0
        memory_parameters = [
            parameter for name, parameter in trainer.named_parameters()
            if name.startswith(("chunk_queries", "chunk_compressor.", "chunk_norm.", "memory_reducer."))
        ]
        assert memory_parameters
        assert all(parameter.grad is not None for parameter in memory_parameters)
        assert all(torch.isfinite(parameter.grad).all() for parameter in memory_parameters)
        assert all(torch.count_nonzero(parameter.grad).item() > 0 for parameter in memory_parameters)
        # This causal-LM objective does not consume typed context embeddings
        # or the separate pooled-state adapter. Require gradients for every
        # parameter on the active token, cross-attention and memory paths.
        active_parameters = [
            ("model.token_embedding.weight", model.token_embedding.weight),
            ("model.final_norm.weight", model.final_norm.weight),
            ("model.lm_head.weight", model.lm_head.weight),
        ]
        for index, layer in enumerate(model.layers):
            active_parameters.extend(
                (f"model.layers.{index}.active.{j}", parameter)
                for j, parameter in enumerate(_active_layer_parameters(layer))
            )
        active_parameters.extend(
            (f"trainer.memory.{name}", parameter)
            for name, parameter in trainer.named_parameters()
            if name.startswith(("chunk_queries", "chunk_compressor.", "chunk_norm.", "memory_reducer."))
        )
        missing = [name for name, parameter in active_parameters if parameter.grad is None]
        non_finite = [
            name for name, parameter in active_parameters
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
        ]
        zero = [
            name for name, parameter in active_parameters
            if parameter.grad is not None and torch.count_nonzero(parameter.grad).item() == 0
        ]
        assert not missing, {"step": step, "missing_active_gradients": missing}
        assert not non_finite, {"step": step, "non_finite_gradients": non_finite}
        assert not zero, {"step": step, "zero_active_gradients": zero}
        optimizer.step()


def test_tbptt_horizon_one_trains_causal_retrieval_backend_parameters():
    torch.manual_seed(3812)
    model = _model(layers=48, max_seq_len=4, d_model=16)
    trainer = LongContextCausalTrainer(
        model,
        chunk_size=2,
        memory_slots=2,
        chunk_latent_count=2,
        gradient_horizon_chunks=1,
        memory_backend="causal_retrieval",
        causal_retrieval_slots=2,
    )
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-4)
    documents = (
        torch.tensor([[4, 8, 12, 16, 20, 24, 28, 32, 36]]),
        torch.tensor([[5, 9, 13, 17, 21, 25, 29, 33, 37]]),
    )
    memory_parameters = list(trainer.causal_memory_runtime.parameters())
    assert memory_parameters
    for step, tokens in enumerate(documents, start=1):
        optimizer.zero_grad(set_to_none=True)
        result = trainer.backward_document(tokens)
        assert result["backward_strategy"] == "WINDOWED_TBPTT"
        assert result["target_coverage_exactly_once"] is True
        assert torch.isfinite(result["memory_aux_loss"])
        assert result["memory_aux_loss"].item() > 0
        missing_memory = [
            name for name, parameter in trainer.causal_memory_runtime.named_parameters()
            if parameter.requires_grad and parameter.grad is None
        ]
        non_finite_memory = [
            name for name, parameter in trainer.causal_memory_runtime.named_parameters()
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
        ]
        zero_memory = [
            name for name, parameter in trainer.causal_memory_runtime.named_parameters()
            if parameter.requires_grad and parameter.grad is not None
            and torch.count_nonzero(parameter.grad).item() == 0
        ]
        assert not missing_memory, {"step": step, "missing_memory_gradients": missing_memory}
        assert not non_finite_memory, {"step": step, "non_finite_memory_gradients": non_finite_memory}
        assert not zero_memory, {"step": step, "zero_memory_gradients": zero_memory}
        for index, layer in enumerate(model.layers):
            gradients = [
                parameter.grad for parameter in layer.parameters()
                if parameter.requires_grad and parameter.grad is not None
            ]
            assert any(torch.count_nonzero(gradient).item() for gradient in gradients), index
        optimizer.step()


def test_canonical_48_layer_causal_step_and_memory_gradients():
    torch.manual_seed(29)
    model = _model(layers=48, max_seq_len=4, d_model=16)
    trainer = LongContextCausalTrainer(model, chunk_size=2, memory_slots=2, chunk_latent_count=2)
    tokens = torch.tensor([[4, 8, 12, 16, 20]])
    result = trainer(tokens)
    result["loss"].backward()
    for index, layer in enumerate(model.layers):
        grads = [p.grad for p in _active_layer_parameters(layer) if p.requires_grad]
        assert any(
            grad is not None and torch.isfinite(grad).all()
            and torch.count_nonzero(grad).item()
            for grad in grads
        ), index
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        and torch.count_nonzero(p.grad).item()
        for p in trainer.memory_reducer.parameters()
    )


def test_trainer_rejects_padding_instead_of_silently_counting_it():
    model = _model(max_seq_len=4)
    trainer = LongContextCausalTrainer(model, chunk_size=3, memory_slots=3, chunk_latent_count=2)
    with pytest.raises(ValueError, match="unpadded contiguous"):
        trainer(
            torch.tensor([[4, 5, 0, 0]]),
            attention_mask=torch.tensor([[1, 1, 0, 0]]),
        )


def test_long_context_causal_checkpoint_round_trip_restores_memory_and_optimizer(tmp_path):
    torch.manual_seed(31)
    trainer = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4),
        chunk_size=3,
        memory_slots=3,
        chunk_latent_count=2,
    )
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-3)
    tokens = torch.tensor([[4, 7, 9, 12, 15, 18]])
    result = trainer(tokens)
    result["loss"].backward()
    optimizer.step()
    expected = {name: value.detach().clone() for name, value in trainer.state_dict().items()}
    path = tmp_path / "long-context-causal.pt"
    save_long_context_causal_checkpoint(
        str(path),
        trainer,
        optimizer=optimizer,
        tokenizer_fingerprint="byte-tokenizer-v1",
        data_manifest_sha256="a" * 64,
        global_step=7,
        tokenizer_metadata={"tokenizer": "byte-tokenizer-v1", "vocab_size": 64},
        optimizer_config={"class": "AdamW", "learning_rate": 1e-3, "gradient_horizon_chunks": None},
    )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["metadata"]["tokenizer"]["vocab_size"] == 64
    assert payload["identity"]["optimizer_config"]["learning_rate"] == 1e-3
    restored = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4),
        chunk_size=3,
        memory_slots=3,
        chunk_latent_count=2,
    )
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    metadata = load_long_context_causal_checkpoint(
        str(path),
        restored,
        optimizer=restored_optimizer,
        tokenizer_fingerprint="byte-tokenizer-v1",
        data_manifest_sha256="a" * 64,
        optimizer_config={"class": "AdamW", "learning_rate": 1e-3, "gradient_horizon_chunks": None},
        tokenizer_metadata={"tokenizer": "byte-tokenizer-v1", "vocab_size": 64},
    )
    assert metadata["global_step"] == 7
    assert metadata["objective_id"] == "LONG_CONTEXT_CAUSAL_LM_V2"
    for name, value in restored.state_dict().items():
        assert torch.equal(value, expected[name]), name
    assert restored_optimizer.state_dict()["state"]


def test_long_context_causal_checkpoint_rejects_identity_mismatch_before_restore(tmp_path):
    trainer = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4),
        chunk_size=3,
        memory_slots=3,
        chunk_latent_count=2,
    )
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-3)
    path = tmp_path / "long-context-causal.pt"
    save_long_context_causal_checkpoint(
        str(path),
        trainer,
        optimizer=optimizer,
        tokenizer_fingerprint="byte-tokenizer-v1",
        data_manifest_sha256="b" * 64,
        global_step=0,
        tokenizer_metadata={"tokenizer": "byte-tokenizer-v1", "vocab_size": 64},
        optimizer_config={"class": "AdamW", "learning_rate": 1e-3, "gradient_horizon_chunks": None},
    )
    before = {name: value.detach().clone() for name, value in trainer.state_dict().items()}
    with pytest.raises(ValueError, match="identity mismatch"):
        load_long_context_causal_checkpoint(
            str(path),
            trainer,
            optimizer=optimizer,
            tokenizer_fingerprint="byte-tokenizer-v1",
            data_manifest_sha256="b" * 64,
            optimizer_config={"class": "AdamW", "learning_rate": 2e-3, "gradient_horizon_chunks": None},
            tokenizer_metadata={"tokenizer": "byte-tokenizer-v1", "vocab_size": 64},
        )
    for name, value in trainer.state_dict().items():
        assert torch.equal(value, before[name]), name


def test_causal_checkpoint_identity_binds_precision_configuration(tmp_path):
    trainer = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4), chunk_size=3, memory_slots=3,
        chunk_latent_count=2,
    )
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-3)
    path = tmp_path / "precision-bound.pt"
    precision = {
        "schema": "adgi-precision-config-v1",
        "parameter_storage_dtype": "float32",
        "forward_autocast_enabled": False,
        "forward_compute_dtype": "float32",
        "gradient_dtype": "float32",
        "gradient_scaling": {"enabled": False, "scaler": None},
        "optimizer_state_dtype": "float32",
        "optimizer_state_quantization": None,
        "offload": {"enabled": False, "target": None, "policy": "none"},
    }
    save_long_context_causal_checkpoint(
        str(path), trainer, optimizer=optimizer,
        tokenizer_fingerprint="byte-tokenizer-v1",
        data_manifest_sha256="c" * 64, global_step=0,
        precision_config=precision,
    )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["schema"] == "adgi-long-context-causal-checkpoint-v4"
    assert payload["identity"]["precision_config"] == precision

    changed = {**precision, "optimizer_state_dtype": "uint8"}
    with pytest.raises(ValueError, match="identity mismatch"):
        load_long_context_causal_checkpoint(
            str(path), trainer, optimizer=optimizer,
            tokenizer_fingerprint="byte-tokenizer-v1",
            data_manifest_sha256="c" * 64, precision_config=changed,
        )


def test_causal_checkpoint_rejects_malformed_precision_contract(tmp_path):
    trainer = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4), chunk_size=3, memory_slots=3,
        chunk_latent_count=2,
    )
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="fields do not match"):
        save_long_context_causal_checkpoint(
            str(tmp_path / "invalid.pt"), trainer, optimizer=optimizer,
            tokenizer_fingerprint="byte-tokenizer-v1",
            data_manifest_sha256="d" * 64, global_step=0,
            precision_config={"parameter_storage_dtype": "float16"},
        )


def test_activation_checkpointing_matches_eager_loss_and_gradients():
    torch.manual_seed(41)
    eager_model = _model(layers=2, max_seq_len=4)
    checkpoint_model = _model(layers=2, max_seq_len=4)
    checkpoint_model.load_state_dict(eager_model.state_dict())
    eager = LongContextCausalTrainer(
        eager_model, chunk_size=3, memory_slots=3, chunk_latent_count=2,
        activation_checkpointing=False,
    )
    checkpointed = LongContextCausalTrainer(
        checkpoint_model, chunk_size=3, memory_slots=3, chunk_latent_count=2,
        activation_checkpointing=True,
    )
    checkpointed.load_state_dict(eager.state_dict())
    tokens = torch.tensor([[4, 7, 9, 12, 15, 18, 21]])
    eager_result = eager(tokens)
    checkpoint_result = checkpointed(tokens)
    assert torch.allclose(eager_result["loss"], checkpoint_result["loss"], atol=1e-6, rtol=1e-6)
    eager_result["loss"].backward()
    checkpoint_result["loss"].backward()
    for (name_a, param_a), (name_b, param_b) in zip(
        eager.named_parameters(), checkpointed.named_parameters()
    ):
        assert name_a == name_b
        if param_a.grad is None or param_b.grad is None:
            assert param_a.grad is None and param_b.grad is None, name_a
            continue
        assert torch.allclose(param_a.grad, param_b.grad, atol=2e-5, rtol=2e-4), name_a


def test_tbptt_preserves_forward_values_and_reports_distinct_gradient_policy():
    torch.manual_seed(47)
    full_model = _model(layers=2, max_seq_len=4)
    tbptt_model = _model(layers=2, max_seq_len=4)
    tbptt_model.load_state_dict(full_model.state_dict())
    full = LongContextCausalTrainer(
        full_model, chunk_size=3, memory_slots=3, chunk_latent_count=2,
        gradient_horizon_chunks=None,
    )
    bounded = LongContextCausalTrainer(
        tbptt_model, chunk_size=3, memory_slots=3, chunk_latent_count=2,
        gradient_horizon_chunks=2,
    )
    bounded.load_state_dict(full.state_dict())
    tokens = torch.tensor([[4, 7, 9, 12, 15, 18, 21, 24, 27]])
    full_result = full(tokens, return_chunk_logits=True)
    bounded_result = bounded(tokens, return_chunk_logits=True)
    assert torch.allclose(full_result["loss"], bounded_result["loss"], atol=1e-6, rtol=1e-6)
    assert full_result["gradient_mode"] == "FULL_BPTT"
    assert bounded_result["gradient_mode"] == "TBPTT"
    assert bounded_result["gradient_horizon_chunks"] == 2
    assert len(full_result["chunk_logits"]) == len(bounded_result["chunk_logits"])
    for full_logits, bounded_logits in zip(full_result["chunk_logits"], bounded_result["chunk_logits"]):
        assert torch.allclose(full_logits, bounded_logits, atol=1e-6, rtol=1e-6)


def test_checkpoint_identity_binds_tbptt_gradient_horizon(tmp_path):
    trainer = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4),
        chunk_size=3,
        memory_slots=3,
        chunk_latent_count=2,
        gradient_horizon_chunks=2,
    )
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-3)
    path = tmp_path / "tbptt-horizon.pt"
    save_long_context_causal_checkpoint(
        str(path), trainer, optimizer=optimizer,
        tokenizer_fingerprint="byte-tokenizer-v1",
        data_manifest_sha256="d" * 64,
        global_step=0,
    )
    changed_horizon = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4),
        chunk_size=3,
        memory_slots=3,
        chunk_latent_count=2,
        gradient_horizon_chunks=3,
    )
    changed_optimizer = torch.optim.AdamW(changed_horizon.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="identity mismatch"):
        load_long_context_causal_checkpoint(
            str(path), changed_horizon, optimizer=changed_optimizer,
            tokenizer_fingerprint="byte-tokenizer-v1",
            data_manifest_sha256="d" * 64,
        )


def test_checkpoint_identity_binds_activation_checkpointing_mode(tmp_path):
    trainer = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4),
        chunk_size=3,
        memory_slots=3,
        chunk_latent_count=2,
        activation_checkpointing=False,
    )
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-3)
    path = tmp_path / "causal-mode.pt"
    save_long_context_causal_checkpoint(
        str(path), trainer, optimizer=optimizer,
        tokenizer_fingerprint="byte-tokenizer-v1",
        data_manifest_sha256="c" * 64,
        global_step=0,
    )
    changed_mode = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4),
        chunk_size=3,
        memory_slots=3,
        chunk_latent_count=2,
        activation_checkpointing=True,
    )
    changed_optimizer = torch.optim.AdamW(changed_mode.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="identity mismatch"):
        load_long_context_causal_checkpoint(
            str(path), changed_mode, optimizer=changed_optimizer,
            tokenizer_fingerprint="byte-tokenizer-v1",
            data_manifest_sha256="c" * 64,
        )



def test_tbptt_preserves_forward_values_and_reports_gradient_horizon():
    torch.manual_seed(53)
    base = _model(layers=2, max_seq_len=4)
    full_model = _model(layers=2, max_seq_len=4)
    tbptt_model = _model(layers=2, max_seq_len=4)
    full_model.load_state_dict(base.state_dict())
    tbptt_model.load_state_dict(base.state_dict())
    full = LongContextCausalTrainer(
        full_model, chunk_size=2, memory_slots=3, chunk_latent_count=2,
    )
    bounded = LongContextCausalTrainer(
        tbptt_model, chunk_size=2, memory_slots=3, chunk_latent_count=2,
        gradient_horizon_chunks=2,
    )
    bounded.load_state_dict(full.state_dict())
    tokens = torch.tensor([[4, 7, 9, 12, 15, 18, 21, 24, 27]])
    full_result = full(tokens)
    bounded_result = bounded(tokens)
    assert torch.allclose(full_result["loss"], bounded_result["loss"], atol=1e-6, rtol=1e-6)
    assert bounded_result["gradient_mode"] == "TBPTT"
    assert bounded_result["gradient_horizon_chunks"] == 2
    assert full_result["gradient_mode"] == "FULL_BPTT"
    full_result["loss"].backward()
    bounded_result["loss"].backward()
    assert any(p.grad is not None for p in bounded.memory_reducer.parameters())


def test_checkpoint_identity_binds_tbptt_horizon(tmp_path):
    trainer = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4),
        chunk_size=2, memory_slots=3, chunk_latent_count=2,
        gradient_horizon_chunks=2,
    )
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-3)
    path = tmp_path / "tbptt.pt"
    save_long_context_causal_checkpoint(
        str(path), trainer, optimizer=optimizer,
        tokenizer_fingerprint="byte-tokenizer-v1",
        data_manifest_sha256="d" * 64, global_step=0,
    )
    changed = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4),
        chunk_size=2, memory_slots=3, chunk_latent_count=2,
        gradient_horizon_chunks=3,
    )
    changed_optimizer = torch.optim.AdamW(changed.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="identity mismatch"):
        load_long_context_causal_checkpoint(
            str(path), changed, optimizer=changed_optimizer,
            tokenizer_fingerprint="byte-tokenizer-v1",
            data_manifest_sha256="d" * 64,
        )



def test_causal_retrieval_backend_is_causal_bounded_and_trainable():
    torch.manual_seed(131)
    model = _model(layers=2, max_seq_len=4)
    trainer = LongContextCausalTrainer(
        model,
        chunk_size=3,
        memory_slots=4,
        causal_retrieval_slots=3,
        memory_backend="causal_retrieval",
        activation_checkpointing=True,
        gradient_horizon_chunks=2,
    )
    tokens = torch.tensor([[4, 7, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39]])
    result = trainer.backward_document(tokens)

    assert result["backward_performed"] is True
    assert result["streaming_backward_windows"] == 2
    assert result["memory_backend"] == "causal_retrieval"
    assert result["target_tokens"] == 12
    assert result["target_coverage_exactly_once"] is True
    assert result["memory_updates"] == 3
    state = result["memory_state"]
    assert state.memory_ids.tolist() == [[0, 1, 2]]
    assert state.timestamps.tolist() == [[2, 5, 8]]
    assert set(state.parent_memory_ids[0, 2][state.parent_memory_ids[0, 2] >= 0].tolist()) == {0, 1}

    runtime = trainer.causal_memory_runtime
    for parameter in (
        runtime.key_projection.weight,
        runtime.value_projection.weight,
        runtime.query_projection.weight,
        runtime.importance_projection.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad).item() > 0


def test_causal_memory_backend_is_part_of_checkpoint_identity(tmp_path):
    trainer = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4),
        chunk_size=3,
        memory_slots=4,
        memory_backend="causal_retrieval",
        causal_retrieval_slots=2,
        gradient_horizon_chunks=2,
    )
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-3)
    path = tmp_path / "causal-memory.pt"
    save_long_context_causal_checkpoint(
        str(path),
        trainer,
        optimizer=optimizer,
        tokenizer_fingerprint="byte-tokenizer-v1",
        data_manifest_sha256="c" * 64,
        global_step=0,
    )
    restored = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4),
        chunk_size=3,
        memory_slots=4,
        memory_backend="latent_reducer",
        gradient_horizon_chunks=2,
    )
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="identity mismatch"):
        load_long_context_causal_checkpoint(
            str(path),
            restored,
            optimizer=restored_optimizer,
            tokenizer_fingerprint="byte-tokenizer-v1",
            data_manifest_sha256="c" * 64,
        )



def test_streaming_tbptt_backward_matches_single_graph_truncated_gradients():
    torch.manual_seed(151)
    reference_model = _model(layers=2, max_seq_len=4)
    streaming_model = _model(layers=2, max_seq_len=4)
    streaming_model.load_state_dict(reference_model.state_dict())
    reference = LongContextCausalTrainer(
        reference_model,
        chunk_size=3,
        memory_slots=3,
        chunk_latent_count=2,
        gradient_horizon_chunks=2,
    )
    streaming = LongContextCausalTrainer(
        streaming_model,
        chunk_size=3,
        memory_slots=3,
        chunk_latent_count=2,
        activation_checkpointing=True,
        gradient_horizon_chunks=2,
    )
    streaming.load_state_dict(reference.state_dict())
    tokens = torch.tensor([[
        4, 7, 9, 12, 15, 18, 21, 24,
        27, 30, 33, 36, 39, 42, 45, 48,
    ]])

    reference_output = reference(tokens)
    reference_output["loss"].backward()
    streaming_output = streaming.backward_document(tokens)

    assert streaming_output["backward_performed"] is True
    assert streaming_output["streaming_backward_windows"] == 3
    assert streaming_output["target_tokens"] == 15
    assert streaming_output["target_coverage_exactly_once"] is True
    assert streaming_output["target_coverage_count"] == 15
    assert streaming_output["chunk_ranges"] == [
        (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
    ]
    assert streaming_output["memory_updates"] == 4
    assert torch.allclose(
        streaming_output["loss"], reference_output["loss"].detach(),
        atol=1e-6, rtol=1e-6,
    )

    for (name_a, param_a), (name_b, param_b) in zip(
        reference.named_parameters(), streaming.named_parameters(),
    ):
        assert name_a == name_b
        if param_a.grad is None or param_b.grad is None:
            assert param_a.grad is None and param_b.grad is None, name_a
        else:
            assert torch.allclose(param_a.grad, param_b.grad, atol=2e-5, rtol=2e-4), name_a


def test_full_bptt_backward_document_keeps_single_graph_path():
    torch.manual_seed(157)
    trainer = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4),
        chunk_size=3,
        memory_slots=3,
        chunk_latent_count=2,
        gradient_horizon_chunks=None,
    )
    tokens = torch.tensor([[4, 7, 9, 12, 15, 18, 21]])
    output = trainer.backward_document(tokens)
    assert output["backward_performed"] is True
    assert output["streaming_backward_windows"] == 1
    assert output["gradient_mode"] == "FULL_BPTT"
    assert output["target_coverage_exactly_once"] is True
    assert any(parameter.grad is not None for parameter in trainer.parameters())



def test_activation_checkpointing_recomputes_partial_final_chunk_with_bound_positions():
    torch.manual_seed(173)
    model = _model(layers=2, max_seq_len=4)
    trainer = LongContextCausalTrainer(
        model,
        chunk_size=3,
        memory_slots=3,
        chunk_latent_count=2,
        activation_checkpointing=True,
        gradient_horizon_chunks=None,
    )
    # Seven predictor positions produce chunks of lengths 3, 3 and 1.
    # The checkpoint recompute closure must retain each chunk's own position IDs.
    tokens = torch.tensor([[4, 7, 9, 12, 15, 18, 21, 24]])
    result = trainer(tokens)
    assert result["chunk_ranges"] == [(0, 3), (3, 6), (6, 7)]
    result["loss"].backward()
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        and torch.count_nonzero(parameter.grad).item() > 0
        for parameter in model.parameters()
    )


def test_v1_checkpoint_schema_is_rejected_after_identity_schema_upgrade(tmp_path):
    trainer = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4),
        chunk_size=3,
        memory_slots=3,
        chunk_latent_count=2,
    )
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-3)
    path = tmp_path / "legacy-v1.pt"
    torch.save({"schema": "adgi-long-context-causal-checkpoint-v1"}, path)
    before = {name: value.detach().clone() for name, value in trainer.state_dict().items()}
    with pytest.raises(ValueError, match="unsupported LONG_CONTEXT_CAUSAL_LM checkpoint schema"):
        load_long_context_causal_checkpoint(
            str(path),
            trainer,
            optimizer=optimizer,
            tokenizer_fingerprint="byte-tokenizer-v1",
            data_manifest_sha256="c" * 64,
            tokenizer_metadata={"tokenizer": "byte-tokenizer-v1", "vocab_size": 64},
        )
    for name, value in trainer.state_dict().items():
        assert torch.equal(value, before[name]), name
    assert not optimizer.state_dict()["state"]


def test_backward_document_applies_separate_lm_and_memory_loss_scales():
    torch.manual_seed(771)
    reference_model = _model(layers=2, max_seq_len=4)
    scaled_model = _model(layers=2, max_seq_len=4)
    scaled_model.load_state_dict(reference_model.state_dict())
    reference = LongContextCausalTrainer(
        reference_model, chunk_size=3, memory_slots=3, chunk_latent_count=2,
        gradient_horizon_chunks=2, memory_aux_loss_coefficient=0.05,
    )
    scaled = LongContextCausalTrainer(
        scaled_model, chunk_size=3, memory_slots=3, chunk_latent_count=2,
        gradient_horizon_chunks=2, memory_aux_loss_coefficient=0.05,
    )
    scaled.load_state_dict(reference.state_dict())
    tokens = torch.tensor([[4, 7, 9, 12, 15, 18, 21, 24, 27]])
    reference_result = reference.backward_document(tokens)
    scaled_result = scaled.backward_document(tokens, lm_loss_scale=0.25, memory_loss_scale=0.5)
    expected = (
        scaled_result["lm_loss"] * 0.25
        + scaled_result["moe_aux_loss"] * 0.0
        + scaled_result["memory_aux_loss"] * 0.05 * 0.5
    )
    assert torch.allclose(scaled_result["loss"], expected, atol=1e-6, rtol=1e-6)
    assert torch.isfinite(reference_result["loss"])
    assert torch.isfinite(scaled_result["loss"])
    assert any(parameter.grad is not None and torch.count_nonzero(parameter.grad).item() for parameter in scaled.parameters())


def test_checkpoint_identity_binds_memory_aux_loss_coefficient(tmp_path):
    trainer = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4), chunk_size=3, memory_slots=3,
        chunk_latent_count=2, memory_aux_loss_coefficient=0.05,
    )
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-3)
    path = tmp_path / "coefficient-bound.pt"
    save_long_context_causal_checkpoint(
        str(path), trainer, optimizer=optimizer,
        tokenizer_fingerprint="byte-tokenizer-v1",
        data_manifest_sha256="d" * 64, global_step=1,
        tokenizer_metadata={"tokenizer": "byte-tokenizer-v1", "vocab_size": 64},
    )
    changed = LongContextCausalTrainer(
        _model(layers=2, max_seq_len=4), chunk_size=3, memory_slots=3,
        chunk_latent_count=2, memory_aux_loss_coefficient=0.1,
    )
    changed_optimizer = torch.optim.AdamW(changed.parameters(), lr=1e-3)
    before = {name: value.detach().clone() for name, value in changed.state_dict().items()}
    with pytest.raises(ValueError, match="identity mismatch"):
        load_long_context_causal_checkpoint(
            str(path), changed, optimizer=changed_optimizer,
            tokenizer_fingerprint="byte-tokenizer-v1",
            data_manifest_sha256="d" * 64,
            tokenizer_metadata={"tokenizer": "byte-tokenizer-v1", "vocab_size": 64},
        )
    for name, value in changed.state_dict().items():
        assert torch.equal(value, before[name]), name
    assert not changed_optimizer.state_dict()["state"]