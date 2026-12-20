import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path


from experiments.causal_transportability.run_mmd_exp010_scaling_batch import run_batch, wilson_interval


class TestScalingBatchStatistics(unittest.TestCase):
    def test_wilson_interval_contains_observed_rate(self):
        low, high = wilson_interval(95, 100)
        self.assertLessEqual(low, 0.95)
        self.assertGreaterEqual(high, 0.95)

    def test_wilson_interval_is_valid_at_boundaries(self):
        low0, high0 = wilson_interval(0, 100)
        low1, high1 = wilson_interval(100, 100)
        self.assertEqual(low0, 0.0)
        self.assertEqual(high1, 1.0)
        self.assertLess(high0, 1.0)
        self.assertGreater(low1, 0.0)


    def test_existing_batch_artifacts_require_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rows.jsonl").write_text("stale", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "overwrite=True"):
                run_batch(0, batch_size=1, output_dir=root)
            self.assertEqual((root / "rows.jsonl").read_text(encoding="utf-8"), "stale")

    def test_explicit_overwrite_replaces_complete_batch_triplet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("rows.jsonl", "summary.json", "provenance.json"):
                (root / name).write_text("stale", encoding="utf-8")
            result = run_batch(0, batch_size=1, output_dir=root, overwrite=True)
            self.assertEqual(result["provenance"]["raw_row_count"], 24)
            self.assertEqual(len((root / "rows.jsonl").read_text(encoding="utf-8").splitlines()), 24)
            self.assertEqual(json.loads((root / "summary.json").read_text())["batch_size"], 1)
            self.assertNotEqual((root / "provenance.json").read_text(encoding="utf-8"), "stale")

    def test_failed_overwrite_preserves_previous_complete_artifact_triplet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "batch"
            root.mkdir()
            original = {
                "rows.jsonl": "original rows\\n",
                "summary.json": "original summary\\n",
                "provenance.json": "original provenance\\n",
            }
            for name, value in original.items():
                (root / name).write_text(value, encoding="utf-8")
            with patch("experiments.causal_transportability.run_mmd_exp010_scaling_batch.draw_replicate", side_effect=RuntimeError("simulated interruption")):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    run_batch(0, batch_size=1, output_dir=root, overwrite=True)
            self.assertEqual({name: (root / name).read_text(encoding="utf-8") for name in original}, original)
            self.assertEqual(sorted(p.name for p in root.iterdir()), sorted(original))

    def test_batch_runner_rejects_directory_masquerading_as_artifact_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rows.jsonl").mkdir()
            with self.assertRaisesRegex(ValueError, "non_files"):
                run_batch(0, batch_size=1, output_dir=root, overwrite=True)

    def test_batch_runner_rejects_untracked_output_entries_even_with_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "notes.txt").write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unexpected entries"):
                run_batch(0, batch_size=1, output_dir=root, overwrite=True)

    def test_invalid_binomial_counts_rejected(self):
        with self.assertRaises(ValueError):
            wilson_interval(2, 1)
        with self.assertRaises(ValueError):
            wilson_interval(0, 0)


if __name__ == "__main__":
    unittest.main()
