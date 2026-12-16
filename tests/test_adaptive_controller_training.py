import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from scripts.train_adaptive_controller import main
from adgi.adaptive_controller import load_adaptive_halting_controller


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class AdaptiveControllerTrainingCliTests(unittest.TestCase):
    def write_jsonl(self, path, groups):
        with path.open("w", encoding="utf-8") as handle:
            for index, group in enumerate(groups):
                features = [float((index + offset) % 10) / 10.0 for offset in range(11)]
                handle.write(json.dumps({
                    "group_id": group,
                    "features": features,
                    "halt_target": index % 2,
                }) + "\n")

    def test_training_writes_checkpoint_and_validation_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.jsonl"
            validation = root / "validation.jsonl"
            output = root / "controller.pt"
            self.write_jsonl(train, [f"train-{i}" for i in range(8)])
            self.write_jsonl(validation, [f"validation-{i}" for i in range(6)])
            result = main([
                "--train-jsonl", str(train),
                "--validation-jsonl", str(validation),
                "--output", str(output),
                "--epochs", "1",
                "--batch-size", "4",
                "--hidden-dim", "8",
            ])
            self.assertEqual(result, 0)
            self.assertTrue(output.exists())
            payload = torch.load(output, map_location="cpu", weights_only=False)
            self.assertEqual(payload["feature_count"], 11)
            self.assertEqual(payload["training"]["train_rows"], 8)
            self.assertEqual(payload["training"]["validation_rows"], 6)
            controller, calibration = load_adaptive_halting_controller(output)
            self.assertEqual(len(list(controller.parameters())), 4)
            self.assertIn("threshold", calibration)

    def test_training_rejects_group_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.jsonl"
            validation = root / "validation.jsonl"
            output = root / "controller.pt"
            self.write_jsonl(train, ["shared", "train-2"])
            self.write_jsonl(validation, ["shared", "validation-2"])
            with self.assertRaisesRegex(ValueError, "group leakage"):
                main([
                    "--train-jsonl", str(train),
                    "--validation-jsonl", str(validation),
                    "--output", str(output),
                    "--epochs", "1",
                ])


if __name__ == "__main__":
    unittest.main()
