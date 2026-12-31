import unittest
from types import SimpleNamespace

from adgi.native_semantic_evaluation import assert_holdout_is_disjoint, score_semantic_frames
from scripts.evaluate_native_semantic_holdout import _checkpoint_manifest_for_report


class NativeSemanticEvaluationTests(unittest.TestCase):
    def make_example(self, example_id="test-1", group_id="holdout-a", target=None):
        return SimpleNamespace(
            example_id=example_id,
            group_id=group_id,
            target=target or {
                "operation_hint": "查询",
                "arguments": {"employee_id": "E-100"},
                "speech_act": "request",
            },
        )

    def test_semantic_holdout_report_preserves_provider_checkpoint_manifest(self):
        manifest = {
            "schema": "adgi-native-inference-manifest-v1",
            "checkpoint_sha256": "checkpoint-digest",
            "model_version": "model-v1",
            "tokenizer": "utf8-byte-v1",
            "tokenizer_fingerprint": "a" * 64,
            "vocab_size": 260,
            "prompt_contract_version": "adgi-semantic-frame-v1",
        }
        provider = SimpleNamespace(checkpoint_manifest=manifest)
        self.assertEqual(_checkpoint_manifest_for_report(provider), manifest)
        self.assertIsNone(_checkpoint_manifest_for_report(SimpleNamespace()))

    def test_exact_frame_and_field_metrics(self):
        examples = [self.make_example(), self.make_example("test-2", "holdout-b")]
        predictions = [
            {"operation_hint": "查询", "arguments": {"employee_id": "E-100"}, "speech_act": "request"},
            {"operation_hint": "查询", "arguments": {"employee_id": "E-999"}, "speech_act": "request"},
        ]
        report = score_semantic_frames(examples, predictions)
        self.assertEqual(report["exact_frame_matches"], 1)
        self.assertEqual(report["exact_frame_accuracy"], 0.5)
        self.assertEqual(report["field_accuracy"]["operation_hint"]["accuracy"], 1.0)
        self.assertEqual(report["field_accuracy"]["arguments"]["accuracy"], 0.5)
        self.assertEqual(report["scenario_family_accuracy"]["holdout-a"]["accuracy"], 1.0)
        self.assertEqual(report["scenario_family_accuracy"]["holdout-b"]["accuracy"], 0.0)

    def test_unexpected_nonempty_semantic_field_breaks_exact_match(self):
        example = self.make_example(target={
            "operation_hint": "查询",
            "arguments": {"employee_id": "E-100"},
        })
        prediction = {
            "operation_hint": "查询",
            "arguments": {"employee_id": "E-100"},
            "constraints": [{"type": "unsupported_assumption", "value": "invented"}],
        }
        report = score_semantic_frames([example], [prediction])
        self.assertEqual(report["exact_frame_accuracy"], 0.0)
        self.assertEqual(
            report["results"][0]["unexpected_nonempty_fields"],
            ["constraints"],
        )

    def test_generation_error_counts_as_failed_exact_match(self):
        report = score_semantic_frames(
            [self.make_example()],
            [None],
            ["NativeLanguageProviderError: invalid JSON"],
        )
        self.assertEqual(report["exact_frame_accuracy"], 0.0)
        self.assertEqual(report["generation_or_parse_errors"], 1)

    def test_holdout_guard_rejects_example_and_group_leakage(self):
        example = self.make_example()
        metadata = {
            "train_example_ids": ["train-1"],
            "validation_example_ids": ["validation-1"],
            "train_group_ids": ["train-group"],
            "validation_group_ids": ["validation-group"],
        }
        manifest = {
            "benchmark_separation": {"test_holdout_used_for_training_or_tokenizer_fit": False},
            "test_holdout_groups": ["holdout-a"],
        }
        assert_holdout_is_disjoint([example], metadata, manifest)
        with self.assertRaisesRegex(ValueError, "example IDs overlap"):
            assert_holdout_is_disjoint(
                [example],
                {**metadata, "train_example_ids": ["test-1"]},
                manifest,
            )
        with self.assertRaisesRegex(ValueError, "scenario groups overlap"):
            assert_holdout_is_disjoint(
                [example],
                {**metadata, "train_group_ids": ["holdout-a"]},
                manifest,
            )

    def test_holdout_guard_requires_manifest_certification(self):
        with self.assertRaisesRegex(ValueError, "does not certify"):
            assert_holdout_is_disjoint(
                [self.make_example()],
                {
                    "train_example_ids": ["train-1"],
                    "validation_example_ids": ["validation-1"],
                    "train_group_ids": ["train-group"],
                    "validation_group_ids": ["validation-group"],
                },
                {
                    "benchmark_separation": {
                        "test_holdout_used_for_training_or_tokenizer_fit": True,
                    },
                    "test_holdout_groups": ["holdout-a"],
                },
            )


if __name__ == "__main__":
    unittest.main()
