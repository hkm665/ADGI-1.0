from pathlib import Path

import pytest

# This feature is not present on the legacy main branch yet. Keep the tests
# active on branches that include the implementation, but skip this module
# rather than failing collection when the implementation is absent.
pytest.importorskip("adgi.long_context_benchmark")

from adgi.long_context_benchmark import DEFAULT_SOURCE_BYTES, DEFAULT_SOURCE_TOKENS, _load_exact_utf8_source, _pack_token_ids, run_benchmark
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig


def _small_checkpoint_profile():
    return NativeTransformerConfig.adgi_test_profile(
        vocab_size=ByteTokenizer.vocab_size,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=2048,
        max_position_embeddings=2048,
        enable_lcsi=True,
        dropout=0.0,
    )


def test_default_training_benchmark_is_exactly_128k_tokens_including_framing():
    source = _load_exact_utf8_source(None, DEFAULT_SOURCE_BYTES)
    token_ids = ByteTokenizer().encode(source.decode("utf-8"), add_bos=True, add_eos=True)
    assert len(source) == DEFAULT_SOURCE_BYTES
    assert len(token_ids) == DEFAULT_SOURCE_TOKENS == 128 * 1024
    assert source.decode("utf-8", errors="strict").encode("utf-8") == source


def test_supplied_source_is_exactly_truncated_to_requested_utf8_bytes(tmp_path: Path):
    source = ("ADGI 长上下文训练数据。" * 50_000).encode("utf-8")
    path = tmp_path / "source.txt"
    path.write_bytes(source)
    # Choose a boundary ending on a complete UTF-8 code point.
    expected = source[:(128 * 1024)]
    while True:
        try:
            expected.decode("utf-8", errors="strict")
            break
        except UnicodeDecodeError:
            expected = expected[:-1]
    result = _load_exact_utf8_source(str(path), len(expected))
    assert result == expected
    assert len(result) == len(expected)


def test_supplied_source_rejects_truncation_inside_utf8_codepoint(tmp_path: Path):
    path = tmp_path / "source.txt"
    path.write_bytes("中".encode("utf-8"))
    # Two bytes are a valid requested size, but split this three-byte code point.
    with pytest.raises(UnicodeDecodeError):
        _load_exact_utf8_source(str(path), 2)


def test_byte_tokenizer_counts_one_token_per_source_byte_plus_specials():
    source = _load_exact_utf8_source(None, (128 * 1024)).decode("utf-8")
    tokens = ByteTokenizer().encode(source, add_bos=True, add_eos=True)
    assert len(tokens) == len(source.encode("utf-8")) + 2



def test_token_digest_encoding_is_deterministic_without_numpy():
    import hashlib
    import struct

    token_ids = [0, 1, 2, 255, 256, 259]
    expected = b"".join(struct.pack("<I", token_id) for token_id in token_ids)
    packed = _pack_token_ids(token_ids)
    assert packed == expected
    assert hashlib.sha256(packed).hexdigest() == hashlib.sha256(expected).hexdigest()


def test_benchmark_cli_defaults_to_bounded_tbptt(monkeypatch, capsys):
    import adgi.long_context_benchmark as benchmark

    captured = {}
    def fake_run_benchmark(**kwargs):
        captured.update(kwargs)
        return {"status": "test"}

    monkeypatch.setattr(benchmark, "run_benchmark", fake_run_benchmark)
    assert benchmark.main([]) == 0
    assert captured["gradient_horizon_chunks"] == 8
    assert '"status": "test"' in capsys.readouterr().out


def test_benchmark_cli_can_explicitly_select_full_bptt(monkeypatch, capsys):
    import adgi.long_context_benchmark as benchmark

    captured = {}
    def fake_run_benchmark(**kwargs):
        captured.update(kwargs)
        return {"status": "test"}

    monkeypatch.setattr(benchmark, "run_benchmark", fake_run_benchmark)
    assert benchmark.main(["--full-bptt"]) == 0
    assert captured["gradient_horizon_chunks"] is None
    capsys.readouterr()


def test_state_digest_is_order_independent_but_content_sensitive():
    import torch

    from adgi.long_context_benchmark import _state_digest

    first = {"b": torch.tensor([1.0, 2.0]), "a": [1, 2]}
    reordered = {"a": [1, 2], "b": torch.tensor([1.0, 2.0])}
    changed = {"b": torch.tensor([1.0, 2.5]), "a": [1, 2]}
    assert _state_digest(first) == _state_digest(reordered)
    assert _state_digest(first) != _state_digest(changed)


def test_benchmark_checkpoint_round_trip_reports_restored_state(tmp_path: Path):
    checkpoint = tmp_path / "round_trip.pt"
    report = run_benchmark(byte_count=64, chunk_size=64, checkpoint_path=str(checkpoint), model_config=_small_checkpoint_profile())

    assert checkpoint.exists()
    assert report["checkpoint_round_trip_status"] == "passed"
    round_trip = report["checkpoint_round_trip"]
    assert round_trip["saved_global_step"] == round_trip["restored_global_step"] == 2
    assert round_trip["trainer_state_restored_exactly"] is True
    assert round_trip["optimizer_state_restored_exactly"] is True
    # The reload must not be a no-op: the fresh objects differed before loading.
    assert round_trip["fresh_objects_were_distinct_before_load"] is True
    assert round_trip["fresh_process"] is True
    assert round_trip["round_trip_process_id"] != round_trip["parent_process_id"]
    assert round_trip["persisted_tokenizer_metadata_matches"] is True
    assert round_trip["persisted_optimizer_config_matches"] is True


def test_benchmark_round_trip_rejects_identity_mismatch_before_mutation(tmp_path: Path):
    checkpoint = tmp_path / "round_trip_guard.pt"
    report = run_benchmark(\n        byte_count=1024,\n        chunk_size=64,\n        checkpoint_path=str(checkpoint),\n        gradient_horizon_chunks=1,\n        model_config=_small_checkpoint_profile(),\n    )

    round_trip = report["checkpoint_round_trip"]
    guards = {item["guard"]: item for item in round_trip["identity_guards"]}
    assert set(guards) == {
        "changed_optimizer_learning_rate",
        "changed_tokenizer_fingerprint",
        "changed_data_manifest_sha256",
        "changed_tokenizer_metadata",
    }
    for name, item in guards.items():
        assert item["identity_rejected"] is True, name
        assert item["trainer_state_unchanged"] is True, name
        assert item["optimizer_state_unchanged"] is True, name
    assert round_trip["identity_rejects_before_state_mutation"] is True
    # The round-trip is explicitly not evidence that the 128K-token first-milestone run completed.
    assert "not evidence" in round_trip["scope"]


def test_small_checkpoint_profile_declares_rope_global_position_capacity_explicitly():
    config = _small_checkpoint_profile()
    assert config.max_seq_len == 2048
    assert config.max_position_embeddings == 2048
