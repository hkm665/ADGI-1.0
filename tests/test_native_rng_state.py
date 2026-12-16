"""Tests for safe ADGI training RNG snapshots."""
import random
import unittest

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_training import NativeTrainingConfig, load_native_checkpoint, train_native_transformer
from adgi.native_rng_state import (
    RNG_STATE_SCHEMA,
    capture_training_rng_state,
    restore_training_rng_state,
    validate_training_rng_state,
)


class TrainingRngStateTests(unittest.TestCase):
    def test_round_trip_reproduces_python_and_torch_random_streams(self):
        random.seed(1207)
        torch.manual_seed(1207)
        snapshot = capture_training_rng_state(include_cuda=False)
        expected_python = [random.random() for _ in range(4)]
        expected_torch = torch.rand(4)
        random.seed(9)
        torch.manual_seed(9)
        result = restore_training_rng_state(snapshot)
        self.assertEqual([random.random() for _ in range(4)], expected_python)
        self.assertTrue(torch.equal(torch.rand(4), expected_torch))
        self.assertTrue(result["python_restored"])
        self.assertTrue(result["torch_cpu_restored"])
        self.assertEqual(result["torch_cuda_devices_restored"], 0)

    def test_numpy_stream_is_restored_when_available(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is not installed")
        np.random.seed(321)
        snapshot = capture_training_rng_state(include_cuda=False)
        expected = np.random.random(5)
        np.random.seed(99)
        result = restore_training_rng_state(snapshot)
        self.assertTrue(np.array_equal(np.random.random(5), expected))
        self.assertTrue(result["numpy_restored"])

    def test_validation_rejects_unknown_schema_and_bad_tensor(self):
        snapshot = capture_training_rng_state(include_cuda=False)
        bad_schema = dict(snapshot, schema="future-schema")
        with self.assertRaisesRegex(ValueError, "schema"):
            validate_training_rng_state(bad_schema)
        bad_tensor = dict(snapshot, torch_cpu_rng_state=torch.ones(8))
        with self.assertRaisesRegex(ValueError, "uint8"):
            validate_training_rng_state(bad_tensor)

    def test_validation_does_not_mutate_random_streams(self):
        random.seed(55)
        torch.manual_seed(55)
        snapshot = capture_training_rng_state(include_cuda=False)
        expected_python = random.random()
        expected_torch = torch.rand(1)
        random.seed(55)
        torch.manual_seed(55)
        malformed = dict(snapshot, torch_cuda_rng_states=[torch.ones(4)])
        with self.assertRaisesRegex(ValueError, "uint8"):
            validate_training_rng_state(malformed)
        self.assertEqual(random.random(), expected_python)
        self.assertTrue(torch.equal(torch.rand(1), expected_torch))


    def test_native_training_checkpoint_restores_rng_for_next_batch(self):
        config = NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.1,
        )
        batch = {"input_ids": torch.tensor([[1, 10, 11, 12]])}
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "rng-resume.pt"
            model = build_model(config)
            train_native_transformer(
                model, [batch],
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=712),
                checkpoint_path=checkpoint,
            )
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertIn("rng_state", payload)
            self.assertEqual(payload["rng_state"]["schema"], RNG_STATE_SCHEMA)
            restore_training_rng_state(payload["rng_state"])
            expected_python = random.random()
            expected_torch = torch.rand(3)

            target = build_model(config)
            metadata = load_native_checkpoint(
                checkpoint, target, restore_rng_state=True,
            )
            self.assertTrue(metadata["rng_state_restored"])
            self.assertTrue(metadata["rng_restore_report"]["torch_cpu_restored"])
            self.assertEqual(random.random(), expected_python)
            self.assertTrue(torch.equal(torch.rand(3), expected_torch))

    def test_snapshot_is_weights_only_serializable(self):
        snapshot = capture_training_rng_state(include_cuda=False)
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pt") as handle:
            torch.save(snapshot, handle.name)
            restored = torch.load(handle.name, map_location="cpu", weights_only=True)
        self.assertEqual(restored["schema"], RNG_STATE_SCHEMA)
        validate_training_rng_state(restored)


if __name__ == "__main__":
    unittest.main()
