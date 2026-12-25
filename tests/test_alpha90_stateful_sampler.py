import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

_SCRIPT = Path(__file__).resolve().parents[1] / "build" / "continuous_scratch.py"
_SPEC = importlib.util.spec_from_file_location("adgi_alpha90_continuous_scratch", _SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
StatefulRandomSampler = _MODULE.StatefulRandomSampler
save_checkpoint_atomic = _MODULE.save_checkpoint_atomic
sha256_file = _MODULE.sha256_file


class StatefulRandomSamplerTests(unittest.TestCase):
    def test_restored_sampler_yields_exact_unconsumed_suffix(self):
        dataset = list(range(17))
        original = StatefulRandomSampler(dataset, seed=123)
        iterator = iter(original)
        consumed = [next(iterator) for _ in range(6)]
        saved = original.state_dict()
        expected_suffix = list(iterator)

        restored = StatefulRandomSampler(dataset, seed=999)
        restored.load_state_dict(saved)
        self.assertEqual(list(restored), expected_suffix)
        self.assertEqual(len(set(consumed + expected_suffix)), len(dataset))
        self.assertEqual(set(consumed + expected_suffix), set(range(len(dataset))))

    def test_restored_generator_produces_same_next_epoch_permutation(self):
        dataset = list(range(11))
        original = StatefulRandomSampler(dataset, seed=44)
        first_epoch = list(original)
        state = original.state_dict()
        expected_second_epoch = list(original)

        restored = StatefulRandomSampler(dataset, seed=999)
        restored.load_state_dict(state)
        self.assertEqual(list(restored), expected_second_epoch)
        self.assertEqual(set(first_epoch), set(range(len(dataset))))

    def test_sampler_rejects_dataset_mismatch_and_invalid_cursor(self):
        sampler = StatefulRandomSampler(list(range(5)), seed=1)
        state = sampler.state_dict()
        other = StatefulRandomSampler(list(range(6)), seed=1)
        with self.assertRaisesRegex(ValueError, "dataset length"):
            other.load_state_dict(state)

        bad = dict(state)
        bad["cursor"] = 99
        with self.assertRaisesRegex(ValueError, "cursor"):
            sampler.load_state_dict(bad)

    def test_sampler_state_is_independent_copy(self):
        sampler = StatefulRandomSampler(list(range(7)), seed=3)
        state = sampler.state_dict()
        state["permutation"].clear()
        self.assertEqual(len(sampler.permutation), 7)

    def test_atomic_checkpoint_save_replaces_file_with_complete_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "m.pt"
            path.write_bytes(b"old-checkpoint")
            save_checkpoint_atomic({"step": 12, "value": torch.tensor([1, 2])}, path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(saved["step"], 12)
            self.assertEqual(saved["value"].tolist(), [1, 2])
            self.assertFalse([item for item in Path(directory).iterdir() if item.name.endswith(".tmp")])

    def test_failed_atomic_checkpoint_write_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "m.pt"
            path.write_bytes(b"last-known-good")
            with patch.object(_MODULE.torch, "save", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    save_checkpoint_atomic({"step": 13}, path)
            self.assertEqual(path.read_bytes(), b"last-known-good")
            self.assertEqual([item for item in Path(directory).iterdir() if item.name.endswith(".tmp")], [])

    def test_data_fingerprint_matches_streamed_file_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_bytes(b'{"id":"a"}\\n{"id":"b"}\\n')
            self.assertEqual(
                sha256_file(path),
                __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
            )



if __name__ == "__main__":
    unittest.main()
