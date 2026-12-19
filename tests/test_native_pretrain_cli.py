from argparse import Namespace
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

try:
    import torch  # noqa: F401
except ImportError:
    raise unittest.SkipTest("native pretraining CLI contracts require PyTorch")

from adgi.native_pretrain import _build_model_config, _training_identity, build_parser, main
from adgi.native_training import load_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model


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
    def test_max_steps_writes_explicit_partial_inference_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus"
            corpus.mkdir()
            (corpus / "train.txt").write_text(
                "A small training document with enough text for several blocks.\n",
                encoding="utf-8",
            )
            (corpus / "validation.txt").write_text(
                "A separate validation document with different content.\n",
                encoding="utf-8",
            )
            checkpoint = root / "partial.pt"
            # A previous epoch/run may have left an older checkpoint at this
            # path. The partial snapshot must replace it, not report it as fresh.
            checkpoint.write_bytes(b"stale checkpoint")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = main([
                    "--data", str(corpus),
                    "--output", str(checkpoint),
                    "--profile", "smoke",
                    "--max-seq-len", "32",
                    "--batch-size", "1",
                    "--max-steps", "1",
                    "--epochs", "2",
                    "--d-model", "16",
                    "--layers", "1",
                    "--heads", "2",
                    "--kv-heads", "1",
                    "--d-ff", "32",
                    "--tokenizer-vocab-size", "300",
                    "--tokenizer-sample-bytes", "256",
                ])

            report = json.loads(output.getvalue())
            self.assertEqual(exit_code, 0)
            self.assertEqual(report["status"], "stopped_at_max_steps")
            self.assertTrue(report["checkpoint_written"])
            self.assertEqual(report["checkpoint_kind"], "partial_inference_snapshot")
            self.assertFalse(report["resume_supported"])
            self.assertTrue(checkpoint.is_file())

            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            state = payload["training_state"]
            self.assertEqual(state["checkpoint_kind"], "partial_inference_snapshot")
            self.assertTrue(state["partial_epoch"])
            self.assertFalse(state["resume_supported"])
            self.assertEqual(state["resume_policy"], "inference_only")
            self.assertEqual(state["global_step"], 1)
            self.assertEqual(state["completed_epochs"], 0)
            self.assertIsNone(payload["optimizer_state"])

            restored = build_model(NativeTransformerConfig(**payload["model_config"]))
            metadata = load_native_checkpoint(checkpoint, restored)
            self.assertEqual(
                metadata["training_state"]["checkpoint_kind"],
                "partial_inference_snapshot",
            )
            optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
            before = {
                name: value.detach().clone()
                for name, value in restored.state_dict().items()
            }
            with self.assertRaisesRegex(ValueError, "inference-only partial snapshot"):
                load_native_checkpoint(checkpoint, restored, optimizer=optimizer)
            self.assertTrue(all(
                torch.equal(value, restored.state_dict()[name])
                for name, value in before.items()
            ))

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
