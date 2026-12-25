import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    raise unittest.SkipTest("report verification tests require PyTorch")

from adgi.natural_language_codec import DICTIONARY_CODE_BASE, FixedWidthNaturalLanguageCodec, InformationUnit

from experiments.adgi_model_output.native_code_evaluation_contract import (
    evaluation_source_identity,
    trainer_source_for_report_schema,
)
from experiments.adgi_model_output.prepare_native_corpus_shards import prepare_shards
from experiments.adgi_model_output.verify_native_code_training_report import (
    verify_training_report,
)


class NativeTrainingReportVerifierTests(unittest.TestCase):
    def _write_case(self, root: Path, schema: str = "adgi-native-code-lm-training-report-v1"):
        history = [{"epoch": 1, "validation_nll_per_code": 0.4}, {"epoch": 2, "validation_nll_per_code": 0.5}]
        model_config = {"max_sequence_length": 16}
        training_config = {"batch_size": 2, "seed": 19}
        last = {"epoch": 2, "best_validation_nll": 0.4, "history": history, "model_state": {}, "model_config": model_config}
        best = {"best_epoch": 1, "best_validation": {"nll_per_code": 0.4}, "model_state": {}, "model_config": model_config}
        last_path = root / "last.pt"
        best_path = root / "best.pt"
        torch.save(last, last_path)
        torch.save(best, best_path)
        best_epoch_field = (
            {"best_epoch": 1}
            if schema == "adgi-native-code-lm-training-report-v1"
            else {"best_checkpoint": {"best_epoch": 1}}
        )
        report = {
            "schema": schema,
            "model_config": model_config,
            "training_config": training_config,
            "history": [{"epoch": 1, "validation_nll_per_code": 0.4}, {"epoch": 2, "validation_nll_per_code": 0.5}],
            **best_epoch_field,
            "test": {"nll_per_code": 0.5},
            "test_evaluated_checkpoint": {
                "file": "best.pt",
                "sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
                "epoch": 1,
            },
            "artifact_manifest": {
                "last_checkpoint": {
                    "file": "last.pt",
                    "sha256": hashlib.sha256(last_path.read_bytes()).hexdigest(),
                    "epoch": 2,
                },
                "best_checkpoint": {
                    "file": "best.pt",
                    "sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
                    "epoch": 1,
                },
            },
        }
        if schema == "adgi-native-code-lm-training-report-v1":
            report["best_validation"] = best["best_validation"]
        else:
            report["best_checkpoint"]["best_validation"] = best["best_validation"]
        codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("alpha", DICTIONARY_CODE_BASE + 501, language="en", kind="word")
        ])
        evidence_data = root / "test_evaluation_data.jsonl"
        evidence_data.write_text(json.dumps({"document_id": "test-1", "text": "alpha"}, ensure_ascii=False) + "\n", encoding="utf-8")
        evidence_codebook = root / "test_evaluation_codebook.json"
        evidence_codebook.write_text(json.dumps(codec.to_metadata(), ensure_ascii=False), encoding="utf-8")
        report["corpus_sha256"] = "source-corpus-digest"
        report["codebook_sha256"] = codec.codebook_sha256
        if schema == "adgi-native-code-lm-stream-report-v1":
            test_shard_digest = hashlib.sha256(evidence_data.read_bytes()).hexdigest()
            source_manifest = {"schema": "adgi-native-corpus-shards-v1", "shard_sha256": {"train": "train-digest", "validation": "validation-digest", "test": test_shard_digest}}
            source_manifest_path = root / "test_evaluation_source_manifest.json"
            source_manifest_path.write_text(json.dumps(source_manifest), encoding="utf-8")
            source_manifest_digest = hashlib.sha256(source_manifest_path.read_bytes()).hexdigest()
            report["shard_manifest_sha256"] = source_manifest_digest
            report["shard_sha256"] = {"test": test_shard_digest}
        report["test_evaluation_evidence"] = {
            "schema": "adgi-native-code-test-evidence-v2",
            "evaluator_version": "native-code-test-evaluator-v2",
            "runtime": {"device_type": "cpu", "torch_version": str(torch.__version__)},
            "evaluator_source": evaluation_source_identity(trainer_source_for_report_schema(schema)),
            "status": "inputs-preserved-replay-pending",
            "split": "test",
            "data": {"file": evidence_data.name, "sha256": hashlib.sha256(evidence_data.read_bytes()).hexdigest(), "records": 1, "bytes": evidence_data.stat().st_size},
            "codebook": {"file": evidence_codebook.name, "sha256": hashlib.sha256(evidence_codebook.read_bytes()).hexdigest()},
            "max_sequence_length": 16,
            "batch_size": 2,
            "evaluation_config": {"schema": "adgi-native-code-evaluation-config-v1", "batch_size": 2, "max_sequence_length": 16, "seed": 19, "record_order": "source", "drop_last": False, "shuffle_buffer_size": 0},
            **({"source_corpus_sha256": "source-corpus-digest", "test_split_sha256": hashlib.sha256(json.dumps([{"document_id": "test-1", "text": "alpha"}], ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()} if schema == "adgi-native-code-lm-training-report-v1" else {"source_manifest": {"file": source_manifest_path.name, "sha256": source_manifest_digest}, "source_shard_manifest_sha256": source_manifest_digest, "source_test_shard_sha256": hashlib.sha256(evidence_data.read_bytes()).hexdigest()}),
        }
        report_path = root / "training_report.json"
        report_path.write_text(json.dumps(report), encoding="utf-8")
        return report_path, report, last_path, best_path

    def test_verifies_regular_training_report_and_checkpoint_files(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, _, _, _ = self._write_case(Path(temp))
            result = verify_training_report(report_path)
            self.assertTrue(result["valid"])
            self.assertEqual(result["artifacts"]["last_checkpoint"]["epoch"], 2)
            self.assertEqual(result["artifacts"]["best_checkpoint"]["epoch"], 1)

    def test_verifies_streaming_training_report_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, _, _, _ = self._write_case(
                Path(temp), "adgi-native-code-lm-stream-report-v1"
            )
            result = verify_training_report(report_path)
            self.assertTrue(result["valid"])

    def _bind_real_v4_source_to_stream_report(self, root: Path, *, split_strategy="content_hash"):
        report_path, report, _, _ = self._write_case(
            root, "adgi-native-code-lm-stream-report-v1"
        )
        source = root / "original_corpus.jsonl"
        rows = [
            {"document_id": f"origin-{index}", "text": f"original corpus source record {index}"}
            for index in range(120)
        ]
        source.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        shard_root = root / "prepared_shards"
        manifest = prepare_shards(source, shard_root, split_strategy=split_strategy)
        generation = shard_root / "generations" / manifest["generation_id"]
        test_bytes = (generation / "test.jsonl").read_bytes()
        test_path = root / report["test_evaluation_evidence"]["data"]["file"]
        test_path.write_bytes(test_bytes)
        manifest_bytes = (generation / "manifest.json").read_bytes()
        manifest_path = root / report["test_evaluation_evidence"]["source_manifest"]["file"]
        manifest_path.write_bytes(manifest_bytes)
        manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
        test_digest = hashlib.sha256(test_bytes).hexdigest()
        evidence = report["test_evaluation_evidence"]
        evidence["data"].update({
            "sha256": test_digest,
            "records": sum(1 for line in test_bytes.splitlines() if line.strip()),
            "bytes": len(test_bytes),
        })
        evidence["source_manifest"]["sha256"] = manifest_digest
        evidence["source_shard_manifest_sha256"] = manifest_digest
        evidence["source_test_shard_sha256"] = test_digest
        evidence["source_corpus_sha256"] = manifest["source_corpus_sha256"]
        evidence["source_corpus_bytes"] = manifest["source_corpus_bytes"]
        evidence["source_generation_id"] = manifest["generation_id"]
        report["shard_manifest_sha256"] = manifest_digest
        report["shard_sha256"]["test"] = test_digest
        report_path.write_text(json.dumps(report), encoding="utf-8")
        return report_path, source, shard_root


    def test_binds_stream_report_to_v5_group_aware_source_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, source, shard_root = self._bind_real_v4_source_to_stream_report(
                Path(temp), split_strategy="group_aware"
            )
            result = verify_training_report(
                report_path, source_corpus_path=source, shard_dir=shard_root
            )
            self.assertTrue(result["valid"])
            self.assertTrue(result["source_to_shard_replay_verified"])
            self.assertTrue(result["source_to_shard_replay"]["group_aware_verified"])

    def test_binds_stream_report_to_independent_source_to_shard_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, source, shard_root = self._bind_real_v4_source_to_stream_report(Path(temp))
            advanced_source = Path(temp) / "later_corpus.jsonl"
            advanced_source.write_text(
                "".join(json.dumps({"document_id": f"later-{i}", "text": f"later corpus record {i}"}) + "\n" for i in range(120)),
                encoding="utf-8",
            )
            prepare_shards(advanced_source, shard_root)
            result = verify_training_report(
                report_path, source_corpus_path=source, shard_dir=shard_root
            )
            self.assertTrue(result["valid"])
            self.assertTrue(result["source_to_shard_replay_verified"])
            self.assertEqual(result["source_to_shard_replay"]["document_counts"]["test"],
                             result["test_evaluation_evidence"]["records"])

    def test_rejects_report_source_identity_different_from_preserved_v4_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report_path, _, _ = self._bind_real_v4_source_to_stream_report(root)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["test_evaluation_evidence"]["source_corpus_sha256"] = "0" * 64
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "original corpus identity does not match report evidence"):
                verify_training_report(report_path)

    def test_source_to_shard_replay_rejects_wrong_original_corpus(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report_path, source, shard_root = self._bind_real_v4_source_to_stream_report(root)
            wrong_source = root / "wrong_original_corpus.jsonl"
            wrong_source.write_bytes(source.read_bytes().replace(b"record 5", b"record X", 1))
            with self.assertRaisesRegex(ValueError, "source corpus SHA-256 does not match"):
                verify_training_report(
                    report_path, source_corpus_path=wrong_source, shard_dir=shard_root
                )

    def test_rejects_streaming_preserved_data_not_matching_source_shard_digest(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(
                Path(temp), "adgi-native-code-lm-stream-report-v1"
            )
            forged_digest = "0" * 64
            report["shard_sha256"]["test"] = forged_digest
            report["test_evaluation_evidence"]["source_test_shard_sha256"] = forged_digest
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "preserved test data does not match the preserved source manifest"):
                verify_training_report(report_path)

    def test_rejects_streaming_source_manifest_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(
                Path(temp), "adgi-native-code-lm-stream-report-v1"
            )
            manifest_path = Path(temp) / report["test_evaluation_evidence"]["source_manifest"]["file"]
            manifest_path.write_text('{"schema":"adgi-native-corpus-shards-v1","shard_sha256":{}}', encoding="utf-8")
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "evidence SHA-256 mismatch"):
                verify_training_report(report_path)

    def test_rejects_invalid_original_corpus_identity_in_v4_source_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(
                Path(temp), "adgi-native-code-lm-stream-report-v1"
            )
            evidence = report["test_evaluation_evidence"]
            data_digest = hashlib.sha256((Path(temp) / evidence["data"]["file"]).read_bytes()).hexdigest()
            manifest = {
                "schema": "adgi-native-corpus-shards-v4",
                "source_corpus_sha256": "invalid",
                "source_corpus_bytes": 100,
                "shard_sha256": {"test": data_digest},
            }
            manifest_path = Path(temp) / evidence["source_manifest"]["file"]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            evidence["source_manifest"]["sha256"] = manifest_digest
            evidence["source_shard_manifest_sha256"] = manifest_digest
            report["shard_manifest_sha256"] = manifest_digest
            report["shard_sha256"]["test"] = data_digest
            evidence["source_test_shard_sha256"] = data_digest
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "preserved source manifest corpus SHA-256 is invalid"):
                verify_training_report(report_path)

    def test_rejects_unsupported_evaluator_version(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["test_evaluation_evidence"]["evaluator_version"] = "unknown"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "evaluator version is unsupported"):
                verify_training_report(report_path)

    def test_rejects_evaluator_source_identity_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["test_evaluation_evidence"]["evaluator_source"]["files"][
                "experiments/adgi_model_output/train_native_code_lm.py"
            ] = "0" * 64
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "evaluator source identity mismatch"):
                verify_training_report(report_path)

    def test_rejects_missing_runtime_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["test_evaluation_evidence"].pop("runtime")
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "runtime identity must be an object"):
                verify_training_report(report_path)

    def test_rejects_evidence_batch_size_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["test_evaluation_evidence"]["batch_size"] = 3
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "batch_size does not match training_config"):
                verify_training_report(report_path)

    def test_rejects_evidence_max_sequence_length_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["test_evaluation_evidence"]["max_sequence_length"] = 32
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "max_sequence_length does not match model_config"):
                verify_training_report(report_path)

    def test_rejects_tampered_evaluation_order_or_shuffle_config(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["test_evaluation_evidence"]["evaluation_config"]["shuffle_buffer_size"] = 4
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "deterministic evaluation contract"):
                verify_training_report(report_path)

    def test_rejects_tampered_evaluation_seed(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["test_evaluation_evidence"]["evaluation_config"]["seed"] = 20
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "deterministic evaluation contract"):
                verify_training_report(report_path)

    def test_rejects_report_model_config_mismatch_with_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["model_config"]["max_sequence_length"] = 32
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model_config does not match best checkpoint"):
                verify_training_report(report_path)

    def test_rejects_test_evidence_data_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["test_evaluation_evidence"]["data"]["sha256"] = "0" * 64
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "test evaluation evidence SHA-256 mismatch"):
                verify_training_report(report_path)

    def test_rejects_missing_test_evaluation_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            del report["test_evaluation_evidence"]
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing versioned test evaluation evidence"):
                verify_training_report(report_path)

    def test_rejects_test_evidence_source_corpus_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["test_evaluation_evidence"]["source_corpus_sha256"] = "0" * 64
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source corpus identity mismatch"):
                verify_training_report(report_path)

    def test_rejects_test_evidence_codebook_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["codebook_sha256"] = "0" * 64
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "codebook does not match report"):
                verify_training_report(report_path)

    def test_rejects_checkpoint_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["artifact_manifest"]["last_checkpoint"]["sha256"] = "0" * 64
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_training_report(report_path)

    def test_rejects_manifest_epoch_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["artifact_manifest"]["last_checkpoint"]["epoch"] = 1
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifact epoch mismatch"):
                verify_training_report(report_path)

    def test_rejects_best_checkpoint_that_disagrees_with_report(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["best_epoch"] = 2
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "best epoch does not match minimum validation NLL"):
                verify_training_report(report_path)

    def test_rejects_nonconsecutive_history_epochs(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["history"][1]["epoch"] = 3
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "history epochs must be consecutive"):
                verify_training_report(report_path)

    def test_rejects_best_epoch_not_supported_by_history_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["history"][0]["validation_nll_per_code"] = 0.8
            report["history"][1]["validation_nll_per_code"] = 0.2
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "best epoch does not match minimum validation NLL"):
                verify_training_report(report_path)

    def test_rejects_report_best_metrics_that_disagree_with_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["best_validation"] = {"nll_per_code": 0.9}
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "report best_validation does not match best checkpoint"):
                verify_training_report(report_path)

    def test_rejects_last_checkpoint_history_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, last_path, _ = self._write_case(Path(temp))
            torch.save(
                {
                    "epoch": 2,
                    "best_validation_nll": 0.4,
                    "history": [
                        {"epoch": 1, "validation_nll_per_code": 0.4},
                        {"epoch": 2, "validation_nll_per_code": 0.7},
                    ],
                    "model_state": {},
                },
                last_path,
            )
            report["artifact_manifest"]["last_checkpoint"]["sha256"] = hashlib.sha256(
                last_path.read_bytes()
            ).hexdigest()
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "last checkpoint history does not match report history"):
                verify_training_report(report_path)

    def test_rejects_best_checkpoint_validation_loss_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, best_path = self._write_case(Path(temp))
            torch.save(
                {"best_epoch": 1, "best_validation": {"nll_per_code": 0.9}, "model_state": {}},
                best_path,
            )
            report["artifact_manifest"]["best_checkpoint"]["sha256"] = hashlib.sha256(
                best_path.read_bytes()
            ).hexdigest()
            report["test_evaluated_checkpoint"]["sha256"] = report["artifact_manifest"]["best_checkpoint"]["sha256"]
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "best checkpoint validation loss"):
                verify_training_report(report_path)

    def test_rejects_last_checkpoint_best_loss_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, last_path, _ = self._write_case(Path(temp))
            torch.save({"epoch": 2, "best_validation_nll": 0.9, "model_state": {}}, last_path)
            report["artifact_manifest"]["last_checkpoint"]["sha256"] = hashlib.sha256(
                last_path.read_bytes()
            ).hexdigest()
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "last checkpoint best validation loss"):
                verify_training_report(report_path)

    def test_rejects_path_traversal_in_manifest_filename(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["artifact_manifest"]["last_checkpoint"]["file"] = "../last.pt"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "plain filename"):
                verify_training_report(report_path)

    def test_rejects_test_metrics_bound_to_another_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["test_evaluated_checkpoint"]["epoch"] = 2
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not bound to the verified best checkpoint"):
                verify_training_report(report_path)

    def test_rejects_boolean_report_best_epoch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["best_epoch"] = True
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "best epoch is invalid"):
                verify_training_report(report_path)

    def test_rejects_non_integer_evaluated_epoch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, report, _, _ = self._write_case(Path(temp))
            report["test_evaluated_checkpoint"]["epoch"] = 1.0
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not bound to the verified best checkpoint"):
                verify_training_report(report_path)

    def test_rejects_boolean_checkpoint_epoch(self):
        with tempfile.TemporaryDirectory() as temp:
            report_path, _, last_path, _ = self._write_case(Path(temp))
            torch.save({"epoch": True}, last_path)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["artifact_manifest"]["last_checkpoint"]["sha256"] = hashlib.sha256(
                last_path.read_bytes()
            ).hexdigest()
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "epoch is invalid"):
                verify_training_report(report_path)


if __name__ == "__main__":
    unittest.main()
