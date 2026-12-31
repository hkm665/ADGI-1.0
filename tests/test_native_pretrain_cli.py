import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from adgi.native_pretrain import main, _tokenizer_sample_sha256


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativePretrainCliResumeTests(unittest.TestCase):
    def test_tokenizer_sample_fingerprint_is_ordered_and_unambiguous(self):
        samples = ["中文 sample", "emoji 🙂", "a"]
        fingerprint = _tokenizer_sample_sha256(samples)
        self.assertEqual(len(fingerprint), 64)
        self.assertEqual(fingerprint, _tokenizer_sample_sha256(list(samples)))
        self.assertNotEqual(fingerprint, _tokenizer_sample_sha256(list(reversed(samples))))
        self.assertNotEqual(fingerprint, _tokenizer_sample_sha256(["中文", " sampleemoji 🙂", "a"]))
        with self.assertRaises(TypeError):
            _tokenizer_sample_sha256(["valid", 3])

    def test_native_pretrain_cli_commits_and_resumes_from_checkpoint_store(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            checkpoint = root / "native-pretrain.pt"
            store_path = root / "checkpoint-store"
            rows = [
                {
                    "id": f"store-document-{index}",
                    "text": ("ADGI object-store native pretraining resumes safely. " * 8)
                    + f"record {index}",
                }
                for index in range(10)
            ]
            corpus.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            common = [
                "--data", str(corpus),
                "--output", str(checkpoint),
                "--epochs", "1",
                "--batch-size", "2",
                "--max-seq-len", "16",
                "--validation-fraction", "0.2",
                "--language-sampling", "none",
                "--seed", "47",
                "--learning-rate", "0.001",
                "--d-model", "32",
                "--layers", "1",
                "--heads", "4",
                "--kv-heads", "2",
                "--d-ff", "64",
                "--tokenizer-vocab-size", "280",
                "--tokenizer-sample-bytes", "50000",
                "--device", "cpu",
                "--checkpoint-store", str(store_path),
                "--session-id", "cli-store-session",
            ]

            first_output = io.StringIO()
            with contextlib.redirect_stdout(first_output):
                self.assertEqual(
                    main(common + ["--lease-owner", "cli-store-writer-1"]), 0
                )
            first_report = json.loads(first_output.getvalue())
            self.assertEqual(first_report["checkpoint_store"]["generation"], 1)
            self.assertFalse(first_report["data_source_state_restored"])

            resumed_output = io.StringIO()
            with contextlib.redirect_stdout(resumed_output):
                self.assertEqual(
                    main(common + ["--lease-owner", "cli-store-writer-2"]), 0
                )
            resumed_report = json.loads(resumed_output.getvalue())
            self.assertEqual(resumed_report["checkpoint_store"]["generation"], 2)
            self.assertTrue(resumed_report["data_source_state_restored"])
            self.assertTrue(resumed_report["data_source_preflight_performed"])
            self.assertEqual(len(resumed_report["history"]), 2)


    def test_native_pretrain_cli_reports_max_steps_as_interrupted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            checkpoint = root / "interrupted.pt"
            rows = [
                {
                    "id": f"document-{index}",
                    "text": ("ADGI max-step interruption must not claim epoch completion. " * 8)
                    + f"record {index}",
                }
                for index in range(10)
            ]
            corpus.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            output = io.StringIO()
            args = [
                "--data", str(corpus),
                "--output", str(checkpoint),
                "--epochs", "2",
                "--batch-size", "2",
                "--max-seq-len", "16",
                "--validation-fraction", "0.2",
                "--language-sampling", "none",
                "--seed", "59",
                "--learning-rate", "0.001",
                "--max-steps", "1",
                "--d-model", "32",
                "--layers", "1",
                "--heads", "4",
                "--kv-heads", "2",
                "--d-ff", "64",
                "--tokenizer-vocab-size", "280",
                "--tokenizer-sample-bytes", "50000",
                "--device", "cpu",
            ]
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(args), 0)
            report = json.loads(output.getvalue())
            self.assertEqual(report["status"], "training_interrupted")
            self.assertTrue(report["stopped_at_max_steps"])
            self.assertTrue(report["checkpoint_may_be_stale"])
            self.assertEqual(report["completed_epochs"], 0)
            self.assertEqual(report["history"], [])

    def test_native_pretrain_cli_trains_with_pair_aware_dialogue_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "oasst1-like.jsonl"
            checkpoint = root / "pair-aware.pt"
            rows = []
            for index in range(10):
                user = f"question {index}"
                answer = f"answer {index}"
                text_value = f"User:\n{user}\n\nAssistant:\n{answer}"
                user_start = len("User:\n")
                user_end = user_start + len(user)
                assistant_start = user_end + 2
                assistant_body_start = assistant_start + len("Assistant:\n")
                answer_end = assistant_body_start + len(answer)
                rows.append({
                    "id": f"dialogue-{index}", "text": text_value,
                    "message_spans": [
                        {"role": "User", "header_start": 0, "body_start": user_start,
                         "body_end": user_end, "message_end": user_end},
                        {"role": "Assistant", "header_start": assistant_start,
                         "body_start": assistant_body_start, "body_end": answer_end,
                         "message_end": answer_end},
                    ],
                })
            corpus.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            output = io.StringIO()
            args = [
                "--data", str(corpus), "--output", str(checkpoint),
                "--epochs", "1", "--batch-size", "2", "--max-seq-len", "64",
                "--validation-fraction", "0.2", "--seed", "71",
                "--learning-rate", "0.001", "--d-model", "32", "--layers", "1",
                "--heads", "4", "--kv-heads", "2", "--d-ff", "64",
                "--tokenizer-vocab-size", "300", "--tokenizer-sample-bytes", "50000",
                "--device", "cpu", "--pair-aware-dialogue",
                "--dialogue-history-cap", "16",
                "--dialogue-continuation-context-cap", "8",
                "--gradient-accumulation-steps", "2",
            ]
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(args), 0)
            report = json.loads(output.getvalue())
            self.assertEqual(report["status"], "training_completed")
            tokenizer_metadata = torch.load(checkpoint, map_location="cpu", weights_only=True)["tokenizer_metadata"]
            self.assertEqual(len(tokenizer_metadata["tokenizer_sampling"]["sample_sha256"]), 64)
            self.assertTrue(report["corpus"]["pair_aware_dialogue"])
            self.assertEqual(report["corpus"]["dialogue_history_cap"], 16)
            self.assertTrue(checkpoint.exists())
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(
                payload["training_state"]["training_config"]["gradient_accumulation_steps"], 2
            )

    def test_native_pretrain_cli_saves_and_restores_stateful_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            checkpoint = root / "native-pretrain.pt"
            rows = [
                {
                    "id": f"document-{index}",
                    "text": ("ADGI learns causal language structure and resumes training. " * 8)
                    + f"record {index}",
                }
                for index in range(10)
            ]
            corpus.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )

            common = [
                "--data", str(corpus),
                "--output", str(checkpoint),
                "--epochs", "1",
                "--batch-size", "2",
                "--max-seq-len", "16",
                "--validation-fraction", "0.2",
                "--language-sampling", "none",
                "--seed", "43",
                "--learning-rate", "0.001",
                "--d-model", "32",
                "--layers", "1",
                "--heads", "4",
                "--kv-heads", "2",
                "--d-ff", "64",
                "--tokenizer-vocab-size", "280",
                "--tokenizer-sample-bytes", "50000",
                "--device", "cpu",
            ]

            first_output = io.StringIO()
            with contextlib.redirect_stdout(first_output):
                self.assertEqual(main(common), 0)
            first_report = json.loads(first_output.getvalue())
            self.assertEqual(first_report["status"], "training_completed")
            self.assertFalse(first_report["data_source_state_restored"])
            self.assertTrue(checkpoint.exists())

            resumed_output = io.StringIO()
            with contextlib.redirect_stdout(resumed_output):
                self.assertEqual(main(common + ["--resume", str(checkpoint)]), 0)
            resumed_report = json.loads(resumed_output.getvalue())
            self.assertEqual(resumed_report["status"], "training_completed")
            self.assertTrue(resumed_report["data_source_state_restored"])
            self.assertTrue(resumed_report["data_source_preflight_performed"])
            self.assertEqual(len(resumed_report["history"]), 2)


if __name__ == "__main__":
    unittest.main()
