import unittest
import tempfile
from pathlib import Path

from adgi.native_training import load_native_checkpoint, save_native_checkpoint

from adgi.native_fingerprints import (
    build_base_fingerprint_manifest,
    validate_base_fingerprint_manifest,
)
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model


class NativeBaseFingerprintTests(unittest.TestCase):
    def small_config(self, **overrides):
        values = {
            "vocab_size": 260, "d_model": 16, "n_layers": 2,
            "n_heads": 2, "n_kv_heads": 1, "d_ff": 32,
            "max_seq_len": 32,
        }
        values.update(overrides)
        return NativeTransformerConfig(**values)

    def test_fingerprint_is_stable_and_excludes_batch_corpus_lineage(self):
        config = self.small_config()
        tokenizer = ByteTokenizer()
        first = build_base_fingerprint_manifest(config, tokenizer)
        second = build_base_fingerprint_manifest(config, tokenizer)
        self.assertEqual(first, second)
        # Corpus digests are intentionally not accepted as fingerprint inputs;
        # new training batches must preserve base compatibility.
        self.assertNotIn("corpus", first)
        validate_base_fingerprint_manifest(first, config, tokenizer)

    def test_activation_checkpointing_is_not_part_of_base_architecture_identity(self):
        tokenizer = ByteTokenizer()
        baseline = self.small_config()
        checkpointed = self.small_config(activation_checkpointing=True)
        baseline_model = build_model(baseline)
        checkpointed_model = build_model(checkpointed)
        baseline_manifest = build_base_fingerprint_manifest(
            baseline, tokenizer, baseline_model,
        )
        checkpointed_manifest = build_base_fingerprint_manifest(
            checkpointed, tokenizer, checkpointed_model,
        )
        self.assertEqual(
            baseline_manifest["base_fingerprint"],
            checkpointed_manifest["base_fingerprint"],
        )

    def test_architecture_change_rejects_frozen_manifest(self):
        config = self.small_config()
        tokenizer = ByteTokenizer()
        manifest = build_base_fingerprint_manifest(config, tokenizer)
        changed = self.small_config(d_model=32, n_heads=4, n_kv_heads=2, d_ff=64)
        with self.assertRaisesRegex(ValueError, "architecture_fingerprint"):
            validate_base_fingerprint_manifest(manifest, changed, tokenizer)

    def test_empty_reserved_token_policy_preserves_legacy_architecture_payload(self):
        config = self.small_config()
        manifest = build_base_fingerprint_manifest(config, ByteTokenizer())
        self.assertNotIn(
            "reserved_token_ids",
            manifest["architecture"]["config"],
        )

    def test_reserved_token_rows_are_bound_into_architecture_fingerprint(self):
        tokenizer = ByteTokenizer()
        baseline = self.small_config(vocab_size=270)
        reserved = self.small_config(vocab_size=270, reserved_token_ids=(269,))
        manifest = build_base_fingerprint_manifest(baseline, tokenizer)
        changed = build_base_fingerprint_manifest(reserved, tokenizer)
        self.assertNotEqual(
            manifest["architecture_fingerprint"],
            changed["architecture_fingerprint"],
        )
        with self.assertRaisesRegex(ValueError, "architecture_fingerprint"):
            validate_base_fingerprint_manifest(manifest, reserved, tokenizer)

    def test_tokenizer_merge_change_rejects_frozen_manifest(self):
        config = self.small_config(vocab_size=261)
        tokenizer = ByteBPETokenizer([(101, 102)])
        manifest = build_base_fingerprint_manifest(config, tokenizer)
        changed_tokenizer = ByteBPETokenizer([(101, 103)])
        with self.assertRaisesRegex(ValueError, "tokenizer_fingerprint"):
            validate_base_fingerprint_manifest(manifest, config, changed_tokenizer)

    def test_parameter_schema_is_part_of_architecture_fingerprint(self):
        config = self.small_config()
        tokenizer = ByteTokenizer()
        model = build_model(config)
        manifest = build_base_fingerprint_manifest(config, tokenizer, model)
        validate_base_fingerprint_manifest(manifest, config, tokenizer, model)
        model.layers[0].attention.q_proj = __import__("torch").nn.Linear(
            config.d_model, config.d_model + 2, bias=False,
        )
        with self.assertRaisesRegex(ValueError, "architecture_fingerprint"):
            validate_base_fingerprint_manifest(manifest, config, tokenizer, model)

    def test_canonical_profile_remains_48_layers(self):
        config = NativeTransformerConfig.adgi_48l_profile(
            d_model=32, n_heads=4, n_kv_heads=2, d_ff=64,
        )
        manifest = build_base_fingerprint_manifest(config, ByteTokenizer())
        self.assertEqual(manifest["architecture"]["config"]["n_layers"], 48)
        self.assertEqual(config.n_layers, 48)

    def test_checkpoint_base_identity_allows_new_corpus_digest(self):
        config = self.small_config()
        tokenizer = ByteTokenizer()
        model = build_model(config)
        first_metadata = {
            "tokenizer": "fixed-byte-v1",
            "vocab_size": tokenizer.vocab_size,
            "corpus": {"digest": "a" * 64},
            "adgi_training_identity": {"data_manifest_sha256": "a" * 64},
        }
        manifest = build_base_fingerprint_manifest(
            config, tokenizer_metadata=first_metadata, model=model,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            save_native_checkpoint(
                path, model, tokenizer_metadata=first_metadata,
                base_fingerprint_manifest=manifest,
            )
            second_metadata = {
                **first_metadata,
                "corpus": {"digest": "b" * 64},
                "adgi_training_identity": {"data_manifest_sha256": "b" * 64},
            }
            second_manifest = build_base_fingerprint_manifest(
                config, tokenizer_metadata=second_metadata, model=model,
            )
            self.assertEqual(manifest, second_manifest)
            restored = load_native_checkpoint(
                path, model,
                expected_base_fingerprint_manifest=second_manifest,
            )
            self.assertEqual(restored["base_fingerprint_manifest"], manifest)

    def test_checkpoint_rejects_changed_tokenizer_and_legacy_missing_manifest(self):
        config = self.small_config()
        tokenizer = ByteTokenizer()
        model = build_model(config)
        metadata = {"tokenizer": "fixed-byte-v1", "vocab_size": tokenizer.vocab_size}
        manifest = build_base_fingerprint_manifest(
            config, tokenizer_metadata=metadata, model=model,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frozen.pt"
            save_native_checkpoint(
                path, model, tokenizer_metadata=metadata,
                base_fingerprint_manifest=manifest,
            )
            changed = {"tokenizer": "changed-byte-v2", "vocab_size": tokenizer.vocab_size}
            changed_manifest = build_base_fingerprint_manifest(
                config, tokenizer_metadata=changed, model=model,
            )
            with self.assertRaisesRegex(ValueError, "frozen base fingerprint"):
                load_native_checkpoint(
                    path, model,
                    expected_base_fingerprint_manifest=changed_manifest,
                )
            legacy_path = Path(directory) / "legacy.pt"
            save_native_checkpoint(legacy_path, model, tokenizer_metadata=metadata)
            with self.assertRaisesRegex(ValueError, "missing the frozen base fingerprint"):
                load_native_checkpoint(
                    legacy_path, model,
                    expected_base_fingerprint_manifest=manifest,
                )

    def test_validate_manifest_accepts_metadata_without_tokenizer_object(self):
        config = self.small_config()
        model = build_model(config)
        metadata = {
            "tokenizer": "fixed-byte-v1",
            "vocab_size": 260,
            "corpus": {"digest": "a" * 64},
        }
        manifest = build_base_fingerprint_manifest(
            config, tokenizer_metadata=metadata, model=model,
        )
        validate_base_fingerprint_manifest(
            manifest, config, model=model, tokenizer_metadata={
                **metadata, "corpus": {"digest": "b" * 64},
            },
        )

    def test_manifest_payload_tampering_is_rejected(self):
        config = self.small_config()
        tokenizer = ByteTokenizer()
        manifest = build_base_fingerprint_manifest(config, tokenizer)
        manifest["tokenizer"]["vocab_size"] = 999
        with self.assertRaisesRegex(ValueError, "tokenizer payload"):
            validate_base_fingerprint_manifest(manifest, config, tokenizer)


if __name__ == "__main__":
    unittest.main()
