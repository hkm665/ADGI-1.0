import contextlib
import io
import json
import random
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from adgi.native_pretrain import main


def _independent_training_rows(prefix):
    topics = [
        "Astronomy observations compare stellar spectra, orbital periods, and telescope calibration.",
        "Database indexing evaluates query plans, transaction isolation, and recovery checkpoints.",
        "Network routing studies packet loss, congestion windows, and redundant path selection.",
        "Compiler analysis examines type inference, control flow, and optimization boundaries.",
        "Distributed storage checks replica consistency, quorum reads, and partition recovery.",
        "Robotics planning combines sensor calibration, obstacle maps, and actuator constraints.",
        "Numerical analysis compares matrix conditioning, iterative solvers, and error bounds.",
        "Operating systems coordinate process scheduling, virtual memory, and device interrupts.",
        "Security engineering reviews authentication protocols, key rotation, and audit evidence.",
        "Data engineering validates schema evolution, columnar layouts, and incremental ingestion.",
    ]
    return [
        {
            "id": f"{prefix}-{index}",
            "text": (
                f"Independent ADGI training record {index}. {topic} "
                "This fixture represents a separate source document for split validation."
            ),
        }
        for index, topic in enumerate(topics)
    ]


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativePretrainCliResumeTests(unittest.TestCase):
    def test_native_pretrain_cli_commits_and_resumes_from_checkpoint_store(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            checkpoint = root / "native-pretrain.pt"
            store_path = root / "checkpoint-store"
            rows = _independent_training_rows("store-document")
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
            rows = _independent_training_rows("max-step-document")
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
            rows = _independent_training_rows("stateful-document")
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


    def test_preflight_rejection_does_not_mutate_process_rng(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "unapproved.jsonl"
            rows = [
                {"id": f"unapproved-{index}", "text": "Unreviewed source data. " * 8}
                for index in range(10)
            ]
            corpus.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            args = [
                "--data", str(corpus),
                "--output", str(root / "should-not-exist.pt"),
                "--require-provenance",
                "--profile", "smoke",
            ]
            python_rng_before = random.getstate()
            torch_rng_before = torch.get_rng_state().clone()
            with self.assertRaises(PermissionError):
                main(args)
            self.assertEqual(random.getstate(), python_rng_before)
            self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng_before))


    def test_checkpoint_store_resume_survives_real_process_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            store_path = root / "checkpoint-store"
            checkpoint = root / "native-pretrain.pt"
            rows = _independent_training_rows("process-document")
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
                "--seed", "71",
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
                "--session-id", "process-restart-session",
            ]
            repo_root = Path(__file__).resolve().parents[1]
            env = os.environ.copy()
            env["PYTHONPATH"] = str(repo_root) + os.pathsep + env.get("PYTHONPATH", "")
            command = [
                sys.executable,
                "-c",
                "from adgi.native_pretrain import main; raise SystemExit(main())",
            ]

            first = subprocess.run(
                command + common + ["--lease-owner", "process-writer-1"],
                cwd=repo_root,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(first.returncode, 0, msg=first.stderr)
            first_report = json.loads(first.stdout)
            self.assertEqual(first_report["checkpoint_store"]["generation"], 1)
            self.assertFalse(first_report["data_source_state_restored"])

            # The first interpreter has exited. A new OS process must reopen
            # the same store, restore its state and commit the next generation.
            resumed = subprocess.run(
                command + common + ["--lease-owner", "process-writer-2"],
                cwd=repo_root,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(resumed.returncode, 0, msg=resumed.stderr)
            resumed_report = json.loads(resumed.stdout)
            self.assertEqual(resumed_report["checkpoint_store"]["generation"], 2)
            self.assertTrue(resumed_report["data_source_state_restored"])
            self.assertTrue(resumed_report["data_source_preflight_performed"])
            self.assertEqual(len(resumed_report["history"]), 2)


if __name__ == "__main__":
    unittest.main()
