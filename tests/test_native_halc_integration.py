import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch  # noqa: F401
except ImportError:
    raise unittest.SkipTest("Native HALC integration requires PyTorch")

from adgi.halc import DictionaryEntry, HALCTokenizer
from adgi.native_data import build_text_dataloaders, load_text_documents, split_text_documents
from adgi.native_pretrain import (
    _load_halc_dictionary, _validate_halc_dictionary_corpus, build_parser, main,
)
from adgi.native_tokenizer_artifact import load_tokenizer_artifact, save_tokenizer_artifact
from adgi.native_language_provider import NativeLanguageProviderError, NativeTransformerLanguageProvider


class NativeHALCIntegrationTests(unittest.TestCase):
    def _tokenizer(self):
        return HALCTokenizer([
            DictionaryEntry("经理审批", frequency=12, language="zh"),
            DictionaryEntry("employee", kind="word", frequency=8, language="en"),
        ])

    def test_halctokenizer_flows_through_native_dataloader(self):
        tokenizer = self._tokenizer()
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus.jsonl"
            rows = [
                {"id": "train-a", "text": "经理审批 employee 新字符🙂"},
                {"id": "train-b", "text": "employee 经理审批 新组合"},
                {"id": "valid-a", "text": "未见字符𠮷"},
                {"id": "valid-b", "text": "未见搭配🙂"},
            ]
            corpus.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            train, validation, manifest = build_text_dataloaders(
                corpus, batch_size=2, max_seq_len=128, validation_fraction=0.5,
                seed=3, tokenizer=tokenizer,
            )
            batch = next(iter(train))
            self.assertLess(int(batch["input_ids"].max()), tokenizer.vocab_size)
            self.assertEqual(manifest["tokenizer"], HALCTokenizer.tokenizer_id)
            self.assertEqual(manifest["vocab_size"], tokenizer.vocab_size)
            self.assertGreaterEqual(len(validation.dataset), 1)

    def test_halctokenizer_artifact_round_trip(self):
        tokenizer = self._tokenizer()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "halc-tokenizer.json"
            saved = save_tokenizer_artifact(tokenizer, path)
            restored, metadata = load_tokenizer_artifact(
                path, expected_sha256=saved["tokenizer_sha256"],
            )
            self.assertEqual(restored.to_metadata(), tokenizer.to_metadata())
            sample = "经理审批 + unseen🙂"
            self.assertEqual(restored.decode(restored.encode(sample)), sample)
            self.assertEqual(metadata["tokenizer_sha256"], saved["tokenizer_sha256"])

    def test_halc_dictionary_loader_rejects_unreviewed_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dictionary.json"
            path.write_text(json.dumps([
                {"surface": "经理审批", "frequency": 4, "admission_status": "candidate"}
            ], ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                _load_halc_dictionary(str(path))

    def test_halc_dictionary_loader_accepts_only_approved_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dictionary.json"
            path.write_text(json.dumps([
                {"surface": "经理审批", "frequency": 4, "admission_status": "approved"}
            ], ensure_ascii=False), encoding="utf-8")
            tokenizer = _load_halc_dictionary(str(path))
            self.assertEqual(tokenizer.decode(tokenizer.encode("经理审批+新词")), "经理审批+新词")

    def test_dictionary_rows_must_be_observed_in_training_partition(self):
        tokenizer = self._tokenizer()
        documents = [
            type("Doc", (), {"text": "经理审批", "context": ()})(),
            type("Doc", (), {"text": "employee", "context": ()})(),
        ]
        _validate_halc_dictionary_corpus(tokenizer, documents)
        missing = HALCTokenizer([
            DictionaryEntry("未见搭配", frequency=1),
        ])
        with self.assertRaisesRegex(ValueError, "absent from the training partition"):
            _validate_halc_dictionary_corpus(missing, documents)

    def test_native_halc_pretrain_checkpoint_resume_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            dictionary = root / "dictionary.json"
            checkpoint = root / "native-halc.pt"
            rows = [
                {"id": "doc-1", "text": "经理审批 甲"},
                {"id": "doc-2", "text": "经理审批 乙"},
                {"id": "doc-3", "text": "经理审批 丙"},
                {"id": "doc-4", "text": "经理审批 丁"},
            ]
            corpus.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            dictionary.write_text(json.dumps([
                {"surface": "经理审批", "frequency": 4, "admission_status": "approved"}
            ], ensure_ascii=False), encoding="utf-8")
            common = [
                "--data", str(corpus), "--output", str(checkpoint),
                "--profile", "smoke", "--max-seq-len", "32",
                "--batch-size", "2", "--epochs", "1", "--max-steps", "100",
                "--tokenizer-backend", "halc", "--halc-dictionary", str(dictionary),
                "--validation-fraction", "0.25", "--seed", "23", "--device", "cpu",
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(common), 0)
            self.assertTrue(checkpoint.is_file())
            resume_args = [
                value for index, value in enumerate(common)
                if value != "--halc-dictionary"
                and (index == 0 or common[index - 1] != "--halc-dictionary")
            ] + ["--resume", str(checkpoint)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(resume_args), 0)
            with self.assertRaisesRegex(ValueError, "cannot be combined with --resume"):
                main(common + ["--resume", str(checkpoint)])
            provider = NativeTransformerLanguageProvider.from_checkpoint(checkpoint)
            self.assertIsInstance(provider.tokenizer, HALCTokenizer)
            probe = "经理审批 + 推理端未见字符🙂"
            self.assertEqual(
                provider.tokenizer.decode(provider.tokenizer.encode(probe)),
                probe,
            )
            tampered = root / "tampered-halc.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            # Keep the vocabulary size unchanged and recompute the tokenizer's
            # own digest. This forces the checkpoint-level frozen fingerprint
            # (not merely HALC's self-integrity check) to reject the remapping.
            payload["tokenizer_metadata"]["entries"][0]["surface"] = "篡改后的词条"
            payload["tokenizer_metadata"]["dictionary_sha256"] = hashlib.sha256(
                json.dumps(
                    payload["tokenizer_metadata"]["entries"],
                    ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest()
            torch.save(payload, tampered)
            with self.assertRaisesRegex(NativeLanguageProviderError, "could not be loaded"):
                NativeTransformerLanguageProvider.from_checkpoint(tampered)

            # A HALC checkpoint without the manifest must not silently fall
            # back to the legacy-checkpoint compatibility path.
            missing_manifest_payload = torch.load(
                checkpoint, map_location="cpu", weights_only=True,
            )
            missing_manifest_payload.pop("base_fingerprint_manifest", None)
            missing_manifest = root / "missing-halc-fingerprint.pt"
            torch.save(missing_manifest_payload, missing_manifest)
            with self.assertRaisesRegex(
                NativeLanguageProviderError, "missing its frozen base fingerprint"
            ):
                NativeTransformerLanguageProvider.from_checkpoint(missing_manifest)

    def test_candidate_report_uses_training_split_only_and_never_auto_approves(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            report = root / "candidates.json"
            rows = [
                {"id": f"doc-{index}", "text": f"经理审批 经理审批 固定搭配 文档编号{index}"}
                for index in range(12)
            ]
            corpus.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            args = [
                "--data", str(corpus), "--output", str(root / "unused.pt"),
                "--validation-fraction", "0.25", "--seed", "31",
                "--halc-mine-candidates", "--halc-candidate-output", str(report),
                "--halc-min-frequency", "3", "--halc-max-chars", "8",
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 0)
            payload = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(payload["source_split"], "train_only")
            self.assertEqual(payload["admission_status"], "candidate_only")
            self.assertFalse(payload["model_training_allowed"])
            self.assertEqual(payload["training_document_count"], 9)
            expected_train, _ = split_text_documents(
                load_text_documents(corpus), validation_fraction=0.25, seed=31,
            )
            self.assertEqual(
                payload["training_document_ids"],
                [document.document_id for document in expected_train],
            )
            self.assertGreater(payload["candidate_count"], 0)
            self.assertEqual(
                payload["diagnostic_train_byte_fallback_token_count"],
                payload["training_utf8_bytes"],
            )
            self.assertLessEqual(
                payload["diagnostic_train_halc_token_count"],
                payload["diagnostic_train_byte_fallback_token_count"],
            )
            self.assertTrue(all(row["admission_status"] == "candidate" for row in payload["candidates"]))
            self.assertTrue(all(row["review_required"] for row in payload["candidates"]))
            decisions_path = root / "decisions.json"
            reviewed_path = root / "approved-dictionary.json"
            selected_surface = payload["candidates"][0]["surface"]
            decisions_path.write_text(
                json.dumps({
                    row["surface"]: ("approved" if row["surface"] == selected_surface else "rejected")
                    for row in payload["candidates"]
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            review_args = [
                "--data", str(corpus), "--output", str(root / "unused.pt"),
                "--validation-fraction", "0.25", "--seed", "31",
                "--halc-review-report", str(report),
                "--halc-review-decisions", str(decisions_path),
                "--halc-review-output", str(reviewed_path),
            ]
            mismatched_review_args = list(review_args)
            mismatched_review_args[mismatched_review_args.index("--seed") + 1] = "32"
            with self.assertRaisesRegex(ValueError, "training partition does not match"):
                main(mismatched_review_args)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(review_args), 0)
            reviewed = json.loads(reviewed_path.read_text(encoding="utf-8"))
            self.assertEqual(reviewed["approved_entry_count"], 1)
            self.assertEqual(reviewed["rejected_entry_count"], payload["candidate_count"] - 1)
            self.assertEqual(reviewed["entries"][0]["surface"], selected_surface)
            self.assertEqual(reviewed["entries"][0]["admission_status"], "approved")
            loaded = _load_halc_dictionary(str(reviewed_path))
            self.assertEqual([entry.surface for entry in loaded.entries], [selected_surface])
            with self.assertRaises(FileExistsError):
                with contextlib.redirect_stdout(io.StringIO()):
                    main(args)

    def test_cli_exposes_explicit_halc_backend(self):
        args = build_parser().parse_args([
            "--data", "corpus.jsonl", "--output", "model.pt",
            "--tokenizer-backend", "halc", "--halc-dictionary", "dictionary.json",
        ])
        self.assertEqual(args.tokenizer_backend, "halc")
        self.assertEqual(args.halc_dictionary, "dictionary.json")


if __name__ == "__main__":
    unittest.main()
