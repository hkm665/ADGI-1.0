import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_inference_checkpoint import (
    read_inference_checkpoint,
    restore_inference_checkpoint,
)
from adgi.native_training import save_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model


class NativeInferenceCheckpointTests(unittest.TestCase):
    def make_model(self):
        return build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=128,
        ))

    def test_reads_digest_and_restores_weights_without_training_import_contract(self):
        source = self.make_model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_native_checkpoint(path, source, training_state={"model_version": "test-v1"},
                                   tokenizer_metadata={"tokenizer": "utf8-byte-v1"})
            payload, digest = read_inference_checkpoint(path)
            target = self.make_model()
            metadata = restore_inference_checkpoint(payload, target)
        self.assertEqual(len(digest), 64)
        self.assertEqual(metadata["training_state"]["model_version"], "test-v1")
        for key, value in source.state_dict().items():
            self.assertTrue(torch.equal(value, target.state_dict()[key]))

    def test_rejects_configuration_mismatch_before_model_mutation(self):
        source = self.make_model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_native_checkpoint(path, source)
            payload, _ = read_inference_checkpoint(path)
            target = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=64, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=128, max_seq_len=128,
            ))
            before = {key: value.clone() for key, value in target.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "configuration"):
                restore_inference_checkpoint(payload, target)
        for key, value in target.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))

    def test_rejects_bad_tensor_shape_before_any_model_mutation(self):
        source = self.make_model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_native_checkpoint(path, source)
            payload, _ = read_inference_checkpoint(path)
            target = self.make_model()
            before = {key: value.clone() for key, value in target.state_dict().items()}
            first = next(iter(payload["model_state"]))
            payload["model_state"][first] = payload["model_state"][first].reshape(-1)[:1]
            with self.assertRaisesRegex(ValueError, "shape mismatch"):
                restore_inference_checkpoint(payload, target)
        for key, value in target.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))

    def test_rejects_non_finite_weights_before_model_mutation(self):
        source = self.make_model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_native_checkpoint(path, source)
            payload, _ = read_inference_checkpoint(path)
            target = self.make_model()
            before = {key: value.clone() for key, value in target.state_dict().items()}
            name = next(key for key, value in payload["model_state"].items() if value.is_floating_point())
            payload["model_state"][name].view(-1)[0] = float("nan")
            with self.assertRaisesRegex(ValueError, "non-finite"):
                restore_inference_checkpoint(payload, target)
        for key, value in target.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))


if __name__ == "__main__":
    unittest.main()
