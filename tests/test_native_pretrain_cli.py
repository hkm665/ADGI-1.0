from argparse import Namespace
from dataclasses import replace
import unittest

try:
    import torch  # noqa: F401
except ImportError:
    raise unittest.SkipTest("native pretraining CLI contracts require PyTorch")

from adgi.native_pretrain import _build_model_config, _training_identity, build_parser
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
        "activation_checkpointing": False,
        "max_context_tokens": 256,
    }
    values.update(overrides)
    if values["max_seq_len"] is None:
        values["max_seq_len"] = 768 if profile == "smoke" else 4096
    return Namespace(**values)


class NativePretrainCliTests(unittest.TestCase):
    def test_native_pretrain_cli_exposes_opt_in_safe_packing(self):
        args = build_parser().parse_args(["--data", "corpus.jsonl", "--output", "model.pt", "--packing"])
        self.assertTrue(args.packing)


    def test_native_pretrain_cli_exposes_opt_in_activation_checkpointing(self):
        default = build_parser().parse_args(["--data", "corpus.jsonl", "--output", "model.pt"])
        enabled = build_parser().parse_args([
            "--data", "corpus.jsonl", "--output", "model.pt", "--activation-checkpointing"
        ])
        self.assertFalse(default.activation_checkpointing)
        self.assertTrue(enabled.activation_checkpointing)
        self.assertFalse(_build_model_config(_args("adgi_48l"), vocab_size=512).activation_checkpointing)
        self.assertTrue(_build_model_config(
            _args("adgi_48l", activation_checkpointing=True), vocab_size=512
        ).activation_checkpointing)

    def test_native_pretrain_defaults_to_noncanonical_smoke_profile(self):
        config = _build_model_config(_args("smoke"), vocab_size=512)
        self.assertEqual(config.n_layers, 4)
        self.assertEqual(config.d_model, 128)
        self.assertEqual(config.max_seq_len, 768)

    def test_native_pretrain_selects_canonical_48_layer_profile(self):
        config = _build_model_config(_args("adgi_48l"), vocab_size=512)
        self.assertEqual(config.n_layers, 48)
        self.assertEqual(config.d_model, 256)
        self.assertEqual(config.max_seq_len, 4096)
        self.assertEqual(config.max_position_embeddings, 1_000_000)

    def test_80_layer_profile_is_explicitly_experimental(self):
        config = _build_model_config(_args("experimental_80l"), vocab_size=512)
        self.assertEqual(config.n_layers, 80)

    def test_canonical_profile_rejects_mislabeled_depth_override(self):
        with self.assertRaisesRegex(ValueError, "fixes n_layers=48"):
            _build_model_config(_args("adgi_48l", layers=4), vocab_size=512)

    def test_training_identity_excludes_activation_checkpoint_execution_policy(self):
        enabled = replace(
            NativeTransformerConfig.adgi_48l_profile(vocab_size=512),
            activation_checkpointing=True,
        )
        disabled = NativeTransformerConfig.adgi_48l_profile(vocab_size=512)
        tokenizer = {"kind": "test-tokenizer", "version": 1}
        manifest = {"documents": 3, "digest": "abc"}
        self.assertEqual(
            _training_identity("adgi_48l", enabled, tokenizer, manifest),
            _training_identity("adgi_48l", disabled, tokenizer, manifest),
        )
        self.assertNotEqual(
            _training_identity("adgi_48l", enabled, tokenizer, manifest, include_execution_policy=True),
            _training_identity("adgi_48l", disabled, tokenizer, manifest, include_execution_policy=True),
        )
    def test_training_identity_binds_profile_config_tokenizer_data_and_objective(self):
        config = NativeTransformerConfig.adgi_48l_profile(vocab_size=512)
        tokenizer = {"kind": "test-tokenizer", "version": 1}
        manifest = {"documents": 3, "digest": "abc"}
        identity = _training_identity("adgi_48l", config, tokenizer, manifest)
        self.assertEqual(identity["profile_id"], "adgi_48l")
        self.assertEqual(
            identity["training_objective_id"],
            "causal_next_token_cross_entropy_v1",
        )
        changed = _training_identity(
            "adgi_48l", config, tokenizer, {**manifest, "digest": "tampered"},
        )
        self.assertNotEqual(
            changed["data_manifest_sha256"], identity["data_manifest_sha256"],
        )


if __name__ == "__main__":
    unittest.main()
