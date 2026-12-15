import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.compare_t3_experiments import compare_experiments
from scripts.validate_t3_dataset import DatasetValidationError


class T3ExperimentComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.paths = {"A0": [], "A1": []}

        self.protocol_records = {
            "training_protocol": {
                "optimizer": {"name": "adamw", "weight_decay": 0.01},
                "scheduler": {"name": "cosine", "warmup_steps": 10},
                "total_training_tokens": 100000,
                "total_training_steps": 100,
                "effective_batch_size": 8,
                "gradient_accumulation_steps": 2,
                "sampler": {"name": "random", "shuffle": True},
                "sampling_order_seed_policy": "run_metadata.seed",
                "replay_schedule": {"enabled": False},
            },
            "execution_environment": {
                "accelerator": {"kind": "cpu", "count": 1},
                "runtime_backend": {"python": "3.12", "torch": "test"},
                "precision": "fp32",
                "autocast": {"enabled": False},
                "deterministic_kernels": True,
                "distributed_settings": {"world_size": 1},
            },
            "inference_protocol": {
                "prompt_contract_version": "v1",
                "context_fitting_policy": "truncate_left",
                "decoding_algorithm": "greedy",
                "temperature": 0,
                "top_p": 1,
                "top_k": 0,
                "repetition_controls": {"penalty": 1},
                "max_new_tokens": 64,
                "stop_eos_rules": ["eos"],
                "provider_defaults": {"pinned": True},
            },
        }
        self.protocol_digests = {
            name: hashlib.sha256(json.dumps(
                record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")).hexdigest()
            for name, record in self.protocol_records.items()
        }
        for arm, scores in {"A0": [0.50, 0.52, 0.48], "A1": [0.60, 0.52, 0.68]}.items():
            for seed, score in zip((11, 17, 23), scores):
                name = f"{arm}-{seed}.json"
                report = {
                    "schema": "adgi-t3-score-v1",
                    "dataset_id": "t3-main",
                    "split": "sealed_test",
                    "split_sha256": "a" * 64,
                    "prediction_artifact_sha256": str(seed % 10) * 64,
                    "example_count": 120,
                    "run_metadata": {
                        "checkpoint_sha256": (str(seed % 10) * 64),
                        "model_config_sha256": "b" * 64,
                        "tokenizer_sha256": "c" * 64,
                        "code_revision": "d" * 40,
                        "inference_protocol_sha256": self.protocol_digests["inference_protocol"],
                        "training_protocol_sha256": self.protocol_digests["training_protocol"],
                        "execution_environment_sha256": self.protocol_digests["execution_environment"],
                        "training_protocol": self.protocol_records["training_protocol"],
                        "execution_environment": self.protocol_records["execution_environment"],
                        "inference_protocol": self.protocol_records["inference_protocol"],
                        "seed": seed,
                    },
                    "exact_semantic_match_accuracy": score,
                    "expected_action_accuracy": score + 0.05,
                }
                (self.root / name).write_text(json.dumps(report), encoding="utf-8")
                self.paths[arm].append(name)
        self.bundle = self.root / "bundle.json"
        self.write_bundle()

    def write_bundle(self):
        self.bundle.write_text(json.dumps({
            "schema": "adgi-t3-experiment-bundle-v1",
            "baseline_arm": "A0",
            "arms": self.paths,
        }), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_matched_seed_comparison_reports_deltas_and_no_auto_promotion(self):
        result = compare_experiments(self.bundle)
        self.assertEqual(result["schema"], "adgi-t3-experiment-comparison-v1")
        self.assertEqual(result["arms"]["A1"]["seed_count"], 3)
        self.assertAlmostEqual(result["arms"]["A1"]["delta_vs_baseline"]["exact_semantic_match_accuracy"], 0.10)
        paired = result["arms"]["A1"]["paired_delta_vs_baseline"]["exact_semantic_match_accuracy"]
        self.assertAlmostEqual(paired["mean"], 0.10)
        self.assertEqual(paired["per_seed"], {"11": 0.10, "17": 0.0, "23": 0.20})
        self.assertEqual(paired["positive_seed_count"], 2)
        self.assertEqual(paired["tie_seed_count"], 1)
        self.assertEqual(paired["interpretation"], "descriptive_only_not_a_significance_test")
        self.assertAlmostEqual(paired["standard_error"], paired["sample_std"] / (3 ** 0.5))
        self.assertEqual(result["example_count"], 120)
        self.assertEqual(result["promotion_decision"], "NOT_AUTOMATIC")

    def test_paired_statistics_are_invariant_to_report_input_order(self):
        self.paths["A1"] = list(reversed(self.paths["A1"]))
        self.write_bundle()
        result = compare_experiments(self.bundle)
        paired = result["arms"]["A1"]["paired_delta_vs_baseline"]["exact_semantic_match_accuracy"]
        self.assertEqual(paired["per_seed"], {"11": 0.10, "17": 0.0, "23": 0.20})

    def test_rejects_seed_set_mismatch_between_arms(self):
        path = self.root / self.paths["A1"][0]
        report = json.loads(path.read_text(encoding="utf-8"))
        report["run_metadata"]["seed"] = 99
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "same seed set"):
            compare_experiments(self.bundle)

    def test_rejects_split_digest_mismatch(self):
        path = self.root / self.paths["A1"][0]
        report = json.loads(path.read_text(encoding="utf-8"))
        report["split_sha256"] = "e" * 64
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "share dataset, split digest"):
            compare_experiments(self.bundle)

    def test_rejects_training_protocol_mismatch_between_arms(self):
        path = self.root / self.paths["A1"][0]
        report = json.loads(path.read_text(encoding="utf-8"))
        report["run_metadata"]["training_protocol_sha256"] = "9" * 64
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "training protocol"):
            compare_experiments(self.bundle)

    def test_rejects_inference_protocol_mismatch_between_arms(self):
        path = self.root / self.paths["A1"][0]
        report = json.loads(path.read_text(encoding="utf-8"))
        report["run_metadata"]["inference_protocol_sha256"] = "7" * 64
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "inference protocol"):
            compare_experiments(self.bundle)

    def test_rejects_execution_environment_mismatch_between_arms(self):
        path = self.root / self.paths["A1"][0]
        report = json.loads(path.read_text(encoding="utf-8"))
        report["run_metadata"]["execution_environment_sha256"] = "8" * 64
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "execution environment"):
            compare_experiments(self.bundle)

    def test_rejects_denominator_mismatch_between_arms(self):
        path = self.root / self.paths["A1"][0]
        report = json.loads(path.read_text(encoding="utf-8"))
        report["example_count"] = 121
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "exact evaluation denominator"):
            compare_experiments(self.bundle)

    def test_rejects_missing_unhashed_protocol_record(self):
        path = self.root / self.paths["A1"][0]
        report = json.loads(path.read_text(encoding="utf-8"))
        report["run_metadata"].pop("training_protocol")
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "unhashed canonical record"):
            compare_experiments(self.bundle)

    def test_rejects_protocol_record_digest_mismatch(self):
        path = self.root / self.paths["A1"][0]
        report = json.loads(path.read_text(encoding="utf-8"))
        report["run_metadata"]["training_protocol"]["optimizer"]["weight_decay"] = 0.2
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "does not match canonical"):
            compare_experiments(self.bundle)

    def test_rejects_empty_nested_protocol_settings_even_with_matching_digest(self):
        path = self.root / self.paths["A1"][0]
        report = json.loads(path.read_text(encoding="utf-8"))
        record = report["run_metadata"]["training_protocol"]
        record["optimizer"] = {}
        report["run_metadata"]["training_protocol_sha256"] = hashlib.sha256(
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            .encode("utf-8")
        ).hexdigest()
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "object fields must be non-empty"):
            compare_experiments(self.bundle)

    def test_rejects_invalid_inference_sampling_range(self):
        path = self.root / self.paths["A1"][0]
        report = json.loads(path.read_text(encoding="utf-8"))
        record = report["run_metadata"]["inference_protocol"]
        record["top_p"] = 1.5
        report["run_metadata"]["inference_protocol_sha256"] = hashlib.sha256(
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            .encode("utf-8")
        ).hexdigest()
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "top_p must be in"):
            compare_experiments(self.bundle)

    def test_rejects_incomplete_protocol_record(self):
        path = self.root / self.paths["A1"][0]
        report = json.loads(path.read_text(encoding="utf-8"))
        report["run_metadata"]["inference_protocol"].pop("decoding_algorithm")
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(DatasetValidationError, "missing required fields"):
            compare_experiments(self.bundle)

    def test_rejects_path_traversal(self):
        self.paths["A1"][0] = "../outside.json"
        self.write_bundle()
        with self.assertRaisesRegex(DatasetValidationError, "escapes experiment bundle"):
            compare_experiments(self.bundle)


if __name__ == "__main__":
    unittest.main()
