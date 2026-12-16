import torch
import pytest
from tempfile import TemporaryDirectory

from adgi.long_context_causal import (\n    LongContextCausalTrainer,\n    save_long_context_causal_checkpoint,\n    load_long_context_causal_checkpoint,\n)
from adgi.native_transformer import NativeTransformerConfig, build_model


def _model(*, layers=2, max_seq_len=8):
    config = NativeTransformerConfig(
        vocab_size=64,
        d_model=32,
        n_layers=layers,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=max_seq_len,
        max_position_embeddings=max(64, max_seq_len),
        enable_lcsi=True,
        dropout=0.0,
    )
    model = build_model(config)\n    # Open the zero-initialized cross-attention gates so this test measures\n    # gradient flow into the memory encoder, not only gate warm-up.\n    for layer in model.layers:\n        layer.cognitive_state_cross_gate.data.fill_(0.1)\n    return model


def test_single_chunk_causal_objective_matches_native_next_token_loss():
    torch.manual_seed(7)
    model = _model()
    model.eval()
    tokens = torch.tensor([[4, 8, 12, 16, 20, 24]])
    expected = model(tokens, labels=tokens)["language_model_loss"]
    trainer = LongContextCausalTrainer(model, chunk_size=8, memory_slots=3, chunk_latent_count=2)
    actual = trainer(tokens, return_chunk_logits=True)
    assert torch.allclose(actual["lm_loss"], expected, atol=1e-6, rtol=1e-6)
    assert actual["target_tokens"] == 5\n    assert torch.all(actual["target_coverage"] == 1)\n    assert torch.allclose(actual["chunk_logits"][0], model(tokens[:, :-1], return_hidden_states=True)["logits"], atol=1e-6, rtol=1e-6)
    assert actual["target_coverage_exactly_once"] is True


def test_chunk_boundary_targets_are_scored_exactly_once():
    model = _model(max_seq_len=4)
    trainer = LongContextCausalTrainer(model, chunk_size=3, memory_slots=3, chunk_latent_count=2)
    tokens = torch.tensor([[4, 5, 6, 7, 8, 9, 10]])
    result = trainer(tokens)
    assert result["chunk_ranges"] == [(0, 3), (3, 6), (6, 7)]
    assert result["chunk_target_counts"] == [3, 3, 0]
    assert result["target_tokens"] == 6
    assert result["target_coverage"] == 6
    assert result["target_coverage_exactly_once"] is True


def test_future_chunk_tokens_cannot_change_earlier_chunk_hidden_states():
    torch.manual_seed(11)
    model = _model(max_seq_len=4)
    model.eval()
    trainer = LongContextCausalTrainer(model, chunk_size=3, memory_slots=3, chunk_latent_count=2)
    first = torch.tensor([[4, 5, 6, 7, 8, 9]])
    changed_future = torch.tensor([[4, 5, 6, 31, 32, 33]])
    out_a = trainer(first)
    out_b = trainer(changed_future)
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
        grads = [p.grad for p in layer.parameters() if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), index
        assert any(torch.count_nonzero(g).item() for g in grads), index
    reducer_grads = [p.grad for p in trainer.memory_reducer.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in reducer_grads)
    assert any(torch.count_nonzero(g).item() for g in reducer_grads)
    optimizer.step()
    assert not torch.equal(before, model.token_embedding.weight.detach())


def test_trainer_rejects_padding_instead_of_silently_counting_it():
    model = _model(max_seq_len=4)
    trainer = LongContextCausalTrainer(model, chunk_size=3, memory_slots=3, chunk_latent_count=2)
    with pytest.raises(ValueError, match="unpadded contiguous"):
        trainer(torch.tensor([[4, 5, 0, 0]]), attention_mask=torch.tensor([[1, 1, 0, 0]]))



def test_long_context_causal_checkpoint_round_trip_restores_memory_and_optimizer(tmp_path):
    from adgi.long_context_causal import (
        load_long_context_causal_checkpoint,
        save_long_context_causal_checkpoint,
    )

    torch.manual_seed(29)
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
    expected = {
        name: value.detach().clone()
        for name, value in trainer.state_dict().items()
    }
    path = tmp_path / "long-context-causal.pt"
    save_long_context_causal_checkpoint(
        str(path),
        trainer,
        optimizer=optimizer,
        tokenizer_fingerprint="byte-tokenizer-v1",
        data_manifest_sha256="a" * 64,
        global_step=7,
    )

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
    )
    assert metadata["global_step"] == 7
    assert metadata["objective_id"] == "LONG_CONTEXT_CAUSAL_LM"
    for name, value in restored.state_dict().items():
        assert torch.equal(value, expected[name]), name
    assert restored_optimizer.state_dict()["state"]


def test_long_context_causal_checkpoint_rejects_identity_mismatch_before_restore(tmp_path):
    from adgi.long_context_causal import (
        load_long_context_causal_checkpoint,
        save_long_context_causal_checkpoint,
    )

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
    )
    before = {
        name: value.detach().clone()
        for name, value in trainer.state_dict().items()
    }
    with pytest.raises(ValueError, match="identity mismatch"):
        load_long_context_causal_checkpoint(
            str(path),
            trainer,
            optimizer=optimizer,
            tokenizer_fingerprint="different-tokenizer",
            data_manifest_sha256="b" * 64,
        )
    for name, value in trainer.state_dict().items():
        assert torch.equal(value, before[name]), name



def test_canonical_48_layer_causal_step_and_memory_gradients():
    torch.manual_seed(29)
    model = _model(layers=48, max_seq_len=4)
    trainer = LongContextCausalTrainer(model, chunk_size=2, memory_slots=3, chunk_latent_count=2)
    tokens = torch.tensor([[4, 8, 12, 16, 20]])
    result = trainer(tokens)
    result["loss"].backward()
    for index, layer in enumerate(model.layers):
        active = (
            list(layer.attention.parameters())
            + list(layer.feed_forward.parameters())
            + list(layer.cognitive_state_cross_q.parameters())
            + list(layer.cognitive_state_cross_k.parameters())
            + list(layer.cognitive_state_cross_v.parameters())
            + list(layer.cognitive_state_cross_o.parameters())
            + [layer.cognitive_state_cross_gate]
        )
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all()
            and torch.count_nonzero(p.grad).item()
            for p in active
        ), index
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        and torch.count_nonzero(p.grad).item()
        for p in trainer.memory_reducer.parameters()
    )


def test_dedicated_checkpoint_round_trip_and_identity_rejection():
    torch.manual_seed(31)
    model = _model()
    trainer = LongContextCausalTrainer(model, chunk_size=3, memory_slots=3, chunk_latent_count=2)
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=1e-3)
    tokens = torch.tensor([[4, 8, 12, 16, 20, 24]])
    trainer(tokens)["loss"].backward()
    optimizer.step()
    with TemporaryDirectory() as directory:
        path = f"{directory}/causal.pt"
        save_long_context_causal_checkpoint(
            path, trainer, optimizer=optimizer,
            tokenizer_fingerprint="tokenizer-sha",
            data_manifest_sha256="a" * 64,
            global_step=7,
        )
        restored_model = _model()
        restored = LongContextCausalTrainer(
            restored_model, chunk_size=3, memory_slots=3, chunk_latent_count=2
        )
        restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
        report = load_long_context_causal_checkpoint(
            path, restored, optimizer=restored_optimizer,
            tokenizer_fingerprint="tokenizer-sha",
            data_manifest_sha256="a" * 64,
        )
        assert report["global_step"] == 7
        with pytest.raises(ValueError, match="identity mismatch"):
            load_long_context_causal_checkpoint(
                path, restored, optimizer=restored_optimizer,
                tokenizer_fingerprint="wrong-tokenizer",
                data_manifest_sha256="a" * 64,
            )
