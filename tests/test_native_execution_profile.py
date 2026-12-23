import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
except ImportError:
    torch = None

from adgi.native_execution_profile import build_execution_profile, compare_execution_profiles
from adgi.native_transformer import NativeTransformerConfig, build_model
import adgi.native_training as native_training


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeExecutionProfileTests(unittest.TestCase):
    def config(self):
        return NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        )

    def test_profile_is_stable_and_self_fingerprinted(self):
        first = build_execution_profile("cpu")
        second = build_execution_profile("cpu")
        self.assertEqual(first, second)
        self.assertEqual(compare_execution_profiles(first, second)["status"], "match")

    def test_compare_reports_profile_differences(self):
        saved = build_execution_profile("cpu")
        current = dict(saved)
        current["cpu_model"] = "different-cpu"
        result = compare_execution_profiles(saved, current)
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(result["differing_fields"], ["cpu_model"])

    def test_checkpoint_round_trip_records_matching_profile(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "profile.pt"
            native_training.save_native_checkpoint(checkpoint, model)
            restored_model = build_model(self.config())
            result = native_training.load_native_checkpoint(
                checkpoint, restored_model, require_matching_execution_profile=True
            )
            self.assertEqual(result["execution_profile_compatibility"]["status"], "match")

    def test_profile_mismatch_is_reported_and_strict_resume_fails_before_restore(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "profile-mismatch.pt"
            native_training.save_native_checkpoint(checkpoint, model)
            current = build_execution_profile("cpu")
            current["cpu_model"] = "simulated-different-runtime"
            with mock.patch.object(native_training, "build_execution_profile", return_value=current):
                permissive_model = build_model(self.config())
                permissive = native_training.load_native_checkpoint(
                    checkpoint, permissive_model, require_matching_execution_profile=False
                )
                self.assertEqual(permissive["execution_profile_compatibility"]["status"], "mismatch")
                self.assertEqual(permissive["execution_profile_compatibility"]["differing_fields"], ["cpu_model"])
                strict_model = build_model(self.config())
                with self.assertRaisesRegex(ValueError, "execution profile does not match"):
                    native_training.load_native_checkpoint(
                        checkpoint, strict_model, require_matching_execution_profile=True
                    )

    def test_legacy_checkpoint_is_loadable_but_not_strictly_replayable(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "legacy.pt"
            native_training.save_native_checkpoint(checkpoint, model)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload.pop("execution_profile")
            torch.save(payload, checkpoint)
            restored_model = build_model(self.config())
            result = native_training.load_native_checkpoint(checkpoint, restored_model)
            self.assertEqual(
                result["execution_profile_compatibility"]["status"],
                "unknown_legacy_checkpoint",
            )
            strict_model = build_model(self.config())
            with self.assertRaisesRegex(ValueError, "execution profile does not match"):
                native_training.load_native_checkpoint(
                    checkpoint, strict_model, require_matching_execution_profile=True
                )

    def test_checkpoint_round_trip_restores_torch_rng_state(self):
        model = build_model(self.config())
        restored_model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "rng.pt"
            torch.manual_seed(12345)
            native_training.save_native_checkpoint(checkpoint, model)
            expected = torch.rand(8)
            torch.manual_seed(98765)
            restored = native_training.load_native_checkpoint(
                checkpoint, restored_model, require_rng_state=True
            )
            actual = torch.rand(8)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(restored["rng_state_restored"])

    def test_legacy_checkpoint_without_rng_state_remains_loadable(self):
        model = build_model(self.config())
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "legacy-no-rng.pt"
            native_training.save_native_checkpoint(checkpoint, model)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload.pop("runtime_state")
            torch.save(payload, checkpoint)
            restored_model = build_model(self.config())
            restored = native_training.load_native_checkpoint(checkpoint, restored_model)
            self.assertFalse(restored["rng_state_restored"])
            strict_model = build_model(self.config())
            with self.assertRaisesRegex(ValueError, "missing runtime RNG state"):
                native_training.load_native_checkpoint(
                    checkpoint, strict_model, require_rng_state=True
                )

    def test_malformed_runtime_rng_state_is_rejected_before_model_mutation(self):
        source = build_model(self.config())
        target = build_model(self.config())
        with torch.no_grad():
            for parameter in target.parameters():
                parameter.add_(0.5)
        before = {name: value.detach().clone() for name, value in target.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "bad-rng.pt"
            native_training.save_native_checkpoint(checkpoint, source)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload["runtime_state"]["torch_cpu_rng_state"] = torch.ones(3, dtype=torch.float32)
            torch.save(payload, checkpoint)
            with self.assertRaisesRegex(ValueError, "CPU RNG state"):
                native_training.load_native_checkpoint(checkpoint, target)
        for name, value in target.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))

    def test_profile_tampering_is_rejected(self):
        saved = build_execution_profile("cpu")
        saved["cpu_model"] = "tampered"
        with self.assertRaisesRegex(ValueError, "fingerprint is invalid"):
            compare_execution_profiles(saved, build_execution_profile("cpu"))


if __name__ == "__main__":
    unittest.main()
