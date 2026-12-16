from argparse import Namespace

import pytest

torch = pytest.importorskip("torch")

from adgi.native_pretrain import _build_model_config, _training_identity
from adgi.native_transformer import NativeTransformerConfig


def _args(profile, **overrides):
    values = {
        "profile": profile,
        "max_seq_len": None,
        "d_model": None,
        "layers": None,
        "heads": None,
        "kv_heads": None,
        "d_ff": None,
        "use_cognitive_context": False,
        "max_context_tokens": 256,
    }
    values.update(overrides)
    if values["max_seq_len"] is None:
        values["max_seq_len"] = 768 if profile == "smoke" else 4096
    return Namespace(**values)


def test_native_pretrain_defaults_to_noncanonical_smoke_profile():
    config = _build_model_config(_args("smoke"), vocab_size=512)
    assert config.n_layers == 4
    assert config.d_model == 128
    assert config.max_seq_len == 768


def test_native_pretrain_selects_canonical_48_layer_profile():
    config = _build_model_config(_args("adgi_48l"), vocab_size=512)
    assert config.n_layers == 48
    assert config.d_model == 256
    assert config.max_seq_len == 4096
    assert config.max_position_embeddings == 1_000_000


def test_80_layer_profile_is_explicitly_experimental():
    config = _build_model_config(_args("experimental_80l"), vocab_size=512)
    assert config.n_layers == 80


def test_canonical_profile_rejects_mislabeled_depth_override():
    with pytest.raises(ValueError, match="fixes n_layers=48"):
        _build_model_config(_args("adgi_48l", layers=4), vocab_size=512)


def test_training_identity_binds_profile_config_tokenizer_data_and_objective():
    config = NativeTransformerConfig.adgi_48l_profile(vocab_size=512)
    tokenizer = {"kind": "test-tokenizer", "version": 1}
    manifest = {"documents": 3, "digest": "abc"}
    identity = _training_identity("adgi_48l", config, tokenizer, manifest)
    assert identity["profile_id"] == "adgi_48l"
    assert identity["training_objective_id"] == "causal_next_token_cross_entropy_v1"
    changed = _training_identity("adgi_48l", config, tokenizer, {**manifest, "digest": "tampered"})
    assert changed["data_manifest_sha256"] != identity["data_manifest_sha256"]
