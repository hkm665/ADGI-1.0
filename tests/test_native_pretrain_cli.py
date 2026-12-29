from argparse import Namespace
import unittest

try:
    import torch  # noqa: F401
except ImportError:
    raise unittest.SkipTest("native pretraining CLI contracts require PyTorch")

from unittest.mock import patch

from adgi.native_pretrain import (
    _build_model_config, _default_max_seq_len, _training_identity,
    _validate_loader_corpus_binding, _validate_profile_rights_flags, build_parser,
)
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
        values["max_seq_len"] = {"smoke": 768, "adgi_12l": 512}.get(profile, 4096)
    return Namespace(**values)


class NativePretrainCliTests(unittest.TestCase):
    def test_formal_profiles_require_explicit_rights_and_provenance(self):
        _validate_profile_rights_flags("smoke", False, False)
        with self.assertRaisesRegex(PermissionError, "requires --require-rights-approval"):
            _validate_profile_rights_flags("adgi_12l", False, True)
        with self.assertRaisesRegex(PermissionError, "requires --require-provenance"):
            _validate_profile_rights_flags("adgi_12l", True, False)
        _validate_profile_rights_flags("adgi_12l", True, True)

    def test_loader_must_use_exact_corpus_that_passed_preflight(self):
        documents = [object()]
        with patch("adgi.native_pretrain.corpus_fingerprint", return_value="approved-digest"):
            _validate_loader_corpus_binding(
                documents, {"corpus_fingerprint": "approved-digest", "provenance_complete": True},
                rights_approval={"corpus_fingerprint": "approved-digest"},
                require_provenance=True,
            )
            with self.assertRaisesRegex(ValueError, "changed between rights/provenance"):
                _validate_loader_corpus_binding(
                    documents, {"corpus_fingerprint": "changed-digest", "provenance_complete": True},
                    rights_approval={"corpus_fingerprint": "approved-digest"},
                    require_provenance=True,
                )
            with self.assertRaisesRegex(PermissionError, "rights approval is not bound"):
                _validate_loader_corpus_binding(
                    documents, {"corpus_fingerprint": "approved-digest", "provenance_complete": True},
                    rights_approval={"corpus_fingerprint": "other-digest"},
                    require_provenance=True,
                )
            with self.assertRaisesRegex(PermissionError, "incomplete license provenance"):
                _validate_loader_corpus_binding(
                    documents, {"corpus_fingerprint": "approved-digest", "provenance_complete": False},
                    require_provenance=True,
                )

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

    def test_native_pretrain_cli_exposes_bounded_step_diagnostics(self):
        default = build_parser().parse_args(["--data", "corpus.jsonl", "--output", "model.pt"])
        configured = build_parser().parse_args([
            "--data", "corpus.jsonl", "--output", "model.pt",
            "--diagnostic-interval-steps", "25",
            "--max-diagnostic-records", "400",
        ])
        self.assertEqual(default.diagnostic_interval_steps, 100)
        self.assertEqual(default.max_diagnostic_records, 1000)
        self.assertEqual(configured.diagnostic_interval_steps, 25)
        self.assertEqual(configured.max_diagnostic_records, 400)

    def test_native_pretrain_defaults_to_32k_tokenizer_target(self):
        args = build_parser().parse_args(["--data", "corpus.jsonl", "--output", "model.pt"])
        self.assertEqual(args.tokenizer_vocab_size, 32768)

    def test_native_pretrain_defaults_to_noncanonical_smoke_profile(self):
        config = _build_model_config(_args("smoke"), vocab_size=512)
        self.assertEqual(config.n_layers, 4)
        self.assertEqual(config.d_model, 128)
        self.assertEqual(config.max_seq_len, 768)

    def test_native_pretrain_selects_12_layer_language_baseline(self):
        args = build_parser().parse_args(["--data", "corpus.jsonl", "--output", "model.pt", "--profile", "adgi_12l"])
        self.assertIsNone(args.max_seq_len)
        self.assertEqual(_default_max_seq_len(args.profile), 512)
        config = _build_model_config(_args("adgi_12l"), vocab_size=32768)
        self.assertEqual(config.n_layers, 12)
        self.assertEqual(config.d_model, 512)
        self.assertEqual(config.n_heads, 8)
        self.assertEqual(config.n_kv_heads, 4)
        self.assertEqual(config.d_ff, 1408)
        self.assertEqual(config.max_seq_len, 512)

    def test_12_layer_profile_rejects_mislabeled_depth_override(self):
        with self.assertRaisesRegex(ValueError, "fixes n_layers=12"):
            _build_model_config(_args("adgi_12l", layers=4), vocab_size=512)

    def test_native_pretrain_selects_canonical_48_layer_profile(self):
        config = _build_model_config(_args("adgi_48l"), vocab_size=512)
        self.assertEqual(config.n_layers, 48)
        self.assertEqual(config.d_model, 512)
        self.assertEqual(config.n_heads, 8)
        self.assertEqual(config.n_kv_heads, 4)
        self.assertEqual(config.d_ff, 1408)
        self.assertEqual(config.max_seq_len, 4096)
        self.assertEqual(config.max_position_embeddings, 1_000_000)

    def test_80_layer_profile_is_explicitly_experimental(self):
        config = _build_model_config(_args("experimental_80l"), vocab_size=512)
        self.assertEqual(config.n_layers, 80)

    def test_canonical_profile_rejects_mislabeled_depth_override(self):
        with self.assertRaisesRegex(ValueError, "fixes n_layers=48"):
            _build_model_config(_args("adgi_48l", layers=4), vocab_size=512)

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
