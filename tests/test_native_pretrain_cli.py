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

from adgi.native_pretrain import build_parser, main


class NativePretrainCliArgumentTests(unittest.TestCase):
    def test_question_truncation_strategy_is_available_in_cli(self):
        args = build_parser().parse_args([
            "--data", "corpus", "--output", "checkpoint.pt",
            "--dialogue-windowing", "turn_anchored",
            "--question-truncation-strategy", "head_tail",
        ])
        self.assertEqual(args.question_truncation_strategy, "head_tail")


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativePretrainCliResumeTests(unittest.TestCase):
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


    def test_native_pretrain_cli_runs_turn_anchored_assistant_only_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "dialogue-corpus.jsonl"
            checkpoint = root / "turn-anchored.pt"
            rows = []
            for index in range(10):
                user_text = f"Explain the concept of number {index}."
                assistant_text = f"Number {index} is a test concept. " * 8
                prefix = f"User:\n{user_text}\n\n"
                assistant_header = "Assistant:\n"
                text_value = prefix + assistant_header + assistant_text
                rows.append({
                    "id": f"turn-anchored-{index}",
                    "text": text_value,
                    "assistant_turn_start_offsets": [len(prefix)],
                    "assistant_turn_end_offsets": [len(text_value)],
                })
            corpus.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                result = main([
                    "--data", str(corpus),
                    "--output", str(checkpoint),
                    "--layers", "1",
                    "--d-model", "32",
                    "--heads", "4",
                    "--kv-heads", "2",
                    "--d-ff", "64",
                    "--max-seq-len", "64",
                    "--batch-size", "2",
                    "--epochs", "1",
                    "--tokenizer-vocab-size", "260",
                    "--validation-fraction", "0.2",
                    "--seed", "17",
                    "--learning-rate", "1e-3",
                    "--device", "cpu",
                    "--dialogue-windowing", "turn_anchored",
                    "--question-context-tokens", "24",
                    "--answer-history-tokens", "8",
                ])
            self.assertEqual(result, 0)
            self.assertTrue(checkpoint.is_file())
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            corpus_manifest = payload["tokenizer_metadata"]["corpus"]
            self.assertEqual(corpus_manifest["dialogue_windowing"], "turn_anchored")
            self.assertEqual(
                corpus_manifest["loss_target_policy"],
                "assistant_response_tokens_and_turn_eos_only",
            )
            self.assertGreater(corpus_manifest["train_target_tokens_by_language"].get("en", 0), 0)


if __name__ == "__main__":
    unittest.main()
