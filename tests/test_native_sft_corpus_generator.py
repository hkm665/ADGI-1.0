import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adgi.native_language_provider import NativeTransformerLanguageProvider

from adgi.native_sft_data import load_semantic_sft_jsonl, split_semantic_sft_examples
from scripts.generate_native_semantic_sft_corpus import build_corpus, write_corpus
from scripts.train_native_semantic_sft import main as train_semantic_sft_main
from scripts.evaluate_native_semantic_holdout import main as evaluate_semantic_holdout_main


class NativeSemanticSFTCorpusGeneratorTests(unittest.TestCase):
    def test_generation_is_deterministic_and_family_disjoint(self):
        train_a, test_a, manifest_a = build_corpus(seed=29)
        train_b, test_b, manifest_b = build_corpus(seed=29)
        self.assertEqual(train_a, train_b)
        self.assertEqual(test_a, test_b)
        self.assertEqual(manifest_a, manifest_b)
        train_groups = {row["group_id"] for row in train_a}
        test_groups = {row["group_id"] for row in test_a}
        self.assertTrue(train_groups)
        self.assertTrue(test_groups)
        self.assertFalse(train_groups & test_groups)
        self.assertEqual(len({row["id"] for row in train_a + test_a}), len(train_a + test_a))
        self.assertFalse(manifest_a["benchmark_separation"]["production_benchmark_read"])
        self.assertEqual(manifest_a["schema_version"], "adgi-native-semantic-sft-corpus-v2")
        self.assertEqual(manifest_a["label_provenance"], "synthetic_templates_not_human_annotated")

    def test_correction_examples_supervise_provenance_bound_discourse_updates(self):
        train_pool, _, _ = build_corpus(seed=37)
        corrections = [row for row in train_pool if row["group_id"] == "explicit_correction"]
        self.assertEqual(len(corrections), 3)
        for row in corrections:
            self.assertEqual(len(row["target"]["discourse_updates"]), 1)
            update = row["target"]["discourse_updates"][0]
            self.assertEqual(update["update_type"], "correct")
            self.assertEqual(update["status"], "resolved")
            self.assertEqual(update["target_turn_id"], "t-user-1")
            self.assertEqual(update["target_field"], "department")
            self.assertEqual(update["previous_value"], "销售部")
            self.assertEqual(update["new_value"], "华南区市场部")
            prior_user_turns = [
                turn for turn in row["context"]["recent_turns"]
                if turn.get("turn_id") == update["target_turn_id"]
            ]
            self.assertEqual(len(prior_user_turns), 1)
            self.assertEqual(prior_user_turns[0]["role"], "user")
            self.assertEqual(prior_user_turns[0]["source"], "user_input")

    def test_scoped_correction_retraction_and_conditional_branches_are_supervised(self):
        train_pool, _, _ = build_corpus(seed=43)
        by_family = {
            family: [row for row in train_pool if row["group_id"] == family]
            for family in ("scoped_correction", "retraction", "conditional_constraint")
        }
        self.assertEqual({key: len(rows) for key, rows in by_family.items()}, {
            "scoped_correction": 3, "retraction": 3, "conditional_constraint": 3,
        })
        scoped = by_family["scoped_correction"][0]["target"]
        update = scoped["discourse_updates"][0]
        self.assertEqual(update["target_turn_id"], "t-user-1")
        self.assertEqual(update["target_field"], "owner")
        self.assertEqual(update["previous_value"], "李华")
        self.assertEqual(update["new_value"], "王明")
        self.assertIn("field:owner", update["scope"])
        self.assertEqual(scoped["constraints"][0]["field"], "deadline")
        retraction = by_family["retraction"][0]["target"]["discourse_updates"][0]
        self.assertEqual(retraction["update_type"], "retract")
        self.assertIsNone(retraction["new_value"])
        branches = by_family["conditional_constraint"][0]["target"]["constraints"][0]["branches"]
        self.assertEqual(len(branches), 2)
        self.assertEqual(branches[0]["if"]["value"], "在职")
        self.assertEqual(branches[1]["if"]["value"], "离职")

    def test_generated_train_pool_loads_and_can_be_split_by_scenario(self):
        train_pool, test_holdout, _ = build_corpus(seed=31)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train_validation_pool.jsonl"
            path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in train_pool),
                encoding="utf-8",
            )
            examples = load_semantic_sft_jsonl(path)
        train, validation = split_semantic_sft_examples(examples, validation_fraction=0.25, seed=13)
        self.assertEqual(len(examples), len(train_pool))
        self.assertTrue(train)
        self.assertTrue(validation)
        self.assertFalse({x.group_id for x in train} & {x.group_id for x in validation})
        self.assertFalse({x.group_id for x in examples} & {x["group_id"] for x in test_holdout})

    def test_generated_corpus_runs_through_sft_checkpoint_and_provider_loader(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corpus_dir = root / "corpus"
            manifest = write_corpus(corpus_dir, seed=53)
            checkpoint = root / "semantic-sft.pt"
            argv = [
                "train_native_semantic_sft.py",
                "--data", str(corpus_dir / "train_validation_pool.jsonl"),
                "--output", str(checkpoint),
                "--epochs", "1",
                "--batch-size", "4",
                "--max-steps", "1",
                "--max-seq-len", "1024",
                "--tokenizer-vocab-size", "320",
                "--d-model", "32",
                "--layers", "1",
                "--heads", "4",
                "--kv-heads", "2",
                "--ffn-dim", "64",
                "--seed", "53",
                "--allow-synthetic-smoke",
                "--allow-synthetic-smoke",
            ]
            output = io.StringIO()
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(output):
                train_semantic_sft_main()
            report = json.loads(output.getvalue())
            self.assertTrue(checkpoint.is_file())
            self.assertEqual(report["initialization_mode"], "random_from_scratch")
            self.assertEqual(report["training_data_authorization"]["mode"], "synthetic_smoke_only")
            self.assertFalse(report["training_data_authorization"]["deployment_eligible"])
            self.assertEqual(report["training_data_authorization"]["mode"], "synthetic_smoke_only")
            self.assertFalse(report["training_data_authorization"]["deployment_eligible"])
            self.assertEqual(report["example_count"], manifest["train_validation_pool_count"])
            self.assertIsNone(report["pretrained_checkpoint_sha256"])
            provider = NativeTransformerLanguageProvider.from_checkpoint(checkpoint)
            self.assertEqual(provider.tokenizer.vocab_size, provider.model.config.vocab_size)
            self.assertEqual(provider.model.config.d_model, 32)

            report_path = root / "holdout-report.json"
            eval_argv = [
                "evaluate_native_semantic_holdout.py",
                "--checkpoint", str(checkpoint),
                "--data", str(corpus_dir / "test_holdout.jsonl"),
                "--output", str(report_path),
                "--minimum-exact-match", "1.0",
                "--max-tokens", "32",
            ]
            with patch.object(sys, "argv", eval_argv), contextlib.redirect_stdout(io.StringIO()):
                exit_code = evaluate_semantic_holdout_main()
            holdout_report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(exit_code, 1)
            self.assertFalse(holdout_report["acceptance_passed"])
            self.assertTrue(holdout_report["split_provenance_verified"])
            self.assertTrue(holdout_report["manifest_verified"])
            self.assertTrue(holdout_report["holdout_group_membership_verified"])
            self.assertEqual(holdout_report["example_count"], manifest["test_holdout_count"])
            self.assertEqual(holdout_report["dataset_label_provenance"], "synthetic_templates_not_human_annotated")

    def test_writer_emits_hash_manifest_and_separate_holdout(self):
        with tempfile.TemporaryDirectory() as temp:
            manifest = write_corpus(temp, seed=41)
            train_path = Path(temp) / "train_validation_pool.jsonl"
            test_path = Path(temp) / "test_holdout.jsonl"
            saved_manifest = json.loads((Path(temp) / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(train_path.is_file())
            self.assertTrue(test_path.is_file())
            self.assertEqual(saved_manifest, manifest)
            self.assertEqual(manifest["files"]["train_validation_pool.jsonl"]["count"], 33)
            self.assertEqual(manifest["files"]["test_holdout.jsonl"]["count"], 6)
            self.assertEqual(len(manifest["files"]["train_validation_pool.jsonl"]["sha256"]), 64)
            self.assertEqual(len(manifest["files"]["test_holdout.jsonl"]["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
