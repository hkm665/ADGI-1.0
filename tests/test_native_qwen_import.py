import tempfile
import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("QKV-bias architecture tests require PyTorch")

from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_training import load_native_checkpoint, save_native_checkpoint
from adgi.native_fingerprints import build_base_fingerprint_manifest


class NativeQwenImportArchitectureTests(unittest.TestCase):
    def test_qkv_bias_is_explicit_and_does_not_change_default_architecture(self):
        default = NativeTransformerConfig.adgi_test_profile(
            vocab_size=300, d_model=32, n_heads=4, n_kv_heads=2, d_ff=64,
        )
        biased = NativeTransformerConfig.adgi_test_profile(
            vocab_size=300, d_model=32, n_heads=4, n_kv_heads=2, d_ff=64,
            qkv_bias=True,
        )
        default_model = build_model(default)
        biased_model = build_model(biased)
        self.assertIsNone(default_model.layers[0].attention.q_proj.bias)
        self.assertIsNone(default_model.layers[0].attention.k_proj.bias)
        self.assertIsNone(default_model.layers[0].attention.v_proj.bias)
        self.assertIsNotNone(biased_model.layers[0].attention.q_proj.bias)
        self.assertIsNotNone(biased_model.layers[0].attention.k_proj.bias)
        self.assertIsNotNone(biased_model.layers[0].attention.v_proj.bias)
        self.assertIsNone(biased_model.layers[0].attention.o_proj.bias)

    def test_qkv_bias_rejects_non_boolean_values(self):
        config = NativeTransformerConfig.adgi_test_profile(
            vocab_size=300, d_model=32, n_heads=4, n_kv_heads=2, d_ff=64,
            qkv_bias=1,
        )
        with self.assertRaisesRegex(ValueError, "qkv_bias must be a boolean"):
            config.validate()

    def test_false_qkv_bias_preserves_legacy_base_fingerprint(self):
        config = NativeTransformerConfig.adgi_test_profile(
            vocab_size=300, d_model=32, n_heads=4, n_kv_heads=2, d_ff=64,
        )
        legacy_config = config.to_dict()
        legacy_config.pop("qkv_bias")
        metadata = {"tokenizer": "fixture"}
        legacy = build_base_fingerprint_manifest(
            legacy_config, tokenizer_metadata=metadata,
        )
        current = build_base_fingerprint_manifest(
            config, tokenizer_metadata=metadata,
        )
        self.assertEqual(legacy, current)

    def test_legacy_checkpoint_without_qkv_bias_loads_as_bias_free(self):
        model = build_model(NativeTransformerConfig.adgi_test_profile(
            vocab_size=300, d_model=32, n_heads=4, n_kv_heads=2, d_ff=64,
        ))
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/legacy.pt"
            save_native_checkpoint(path, model, tokenizer_metadata={"tokenizer": "fixture"})
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["model_config"].pop("qkv_bias")
            torch.save(payload, path)
            restored_model = build_model(model.config)
            result = load_native_checkpoint(path, restored_model)
            self.assertFalse(result["optimizer_state_restored"])
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored_model.state_dict()[name]), name)


if __name__ == "__main__":
    unittest.main()
