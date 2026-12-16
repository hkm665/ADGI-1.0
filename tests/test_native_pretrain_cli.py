import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_pretrain import _resolve_layer_count, build_parser, main


class LongContextPretrainCliTests(unittest.TestCase):
    def test_pretrain_cli_resolves_48_layer_default_and_small_smoke_profile(self):
        args = build_parser().parse_args(["--data", "corpus", "--output", "checkpoint.pt"])
        self.assertIsNone(args.layers)
        self.assertEqual(_resolve_layer_count(None, args.layers), 48)
        self.assertEqual(_resolve_layer_count("adgi_48l", args.layers), 48)
        self.assertEqual(_resolve_layer_count("smoke", args.layers), 4)
        self.assertEqual(_resolve_layer_count("smoke", 2), 2)

    def test_long_context_objective_runs_causal_trainer_and_writes_identity_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus"
            corpus.mkdir()
            (corpus / "one-document.txt").write_text(
                "ADGI causal training preserves document order across chunk boundaries. " * 4,
                encoding="utf-8",
            )
            (corpus / "two-document.txt").write_text(
                "The second document warms the cognitive memory gate before gradient audit. " * 4,
                encoding="utf-8",
            )
            checkpoint = root / "long-context.pt"
            report_stream = io.StringIO()
            with contextlib.redirect_stdout(report_stream):
                exit_code = main([
                    "--data", str(corpus),
                    "--output", str(checkpoint),
                    "--objective", "LONG_CONTEXT_CAUSAL_LM",
                    "--profile", "smoke",
                    "--epochs", "1",
                    "--batch-size", "1",
                    "--max-seq-len", "32",
                    "--chunk-size", "8",
                    "--memory-slots", "2",
                    "--chunk-latent-count", "2",
                    "--d-model", "16",
                    "--layers", "2",
                    "--heads", "4",
                    "--kv-heads", "2",
                    "--d-ff", "32",
                    "--tokenizer-vocab-size", "260",
                    "--tokenizer-sample-bytes", "1024",
                    "--validation-fraction", "0",
                    "--full-bptt",
                    "--max-steps", "2",
                    "--device", "cpu",
                ])
            self.assertEqual(exit_code, 0)
            report = json.loads(report_stream.getvalue())
            self.assertEqual(report["objective_id"], "LONG_CONTEXT_CAUSAL_LM")
            self.assertEqual(report["gradient_mode"], "FULL_BPTT")
            self.assertEqual(report["backward_strategy"], "FULL_BPTT")
            self.assertEqual(report["global_step"], 2)
            self.assertEqual(report["train_documents"], 2)
            self.assertEqual(report["validation_documents"], 0)
            self.assertEqual(report["validation_status"], "DISABLED_EXPLICITLY")
            self.assertTrue(all(item["target_coverage_exactly_once"] for item in report["history"]))
            self.assertGreater(report["history"][1]["target_tokens"], 1)
            self.assertGreater(report["source_bytes_trained"], 0)
            self.assertEqual(report["target_tokens"], sum(item["target_tokens"] for item in report["history"]))
            self.assertGreater(report["elapsed_seconds"], 0)
            gradients = report["history"][1]["gradient_health"]
            self.assertEqual(gradients["physical_layer_count"], 2)
            self.assertEqual(gradients["layers_with_finite_nonzero_grad"], 2)
            self.assertTrue(gradients["chunk_compressor"]["finite_nonzero_gradient"])
            self.assertTrue(gradients["memory_reducer"]["finite_nonzero_gradient"])
            self.assertTrue(checkpoint.is_file())
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(payload["identity"]["objective_id"], "LONG_CONTEXT_CAUSAL_LM")
            self.assertEqual(payload["identity"]["gradient_mode"], "FULL_BPTT")
            self.assertEqual(payload["global_step"], 2)

            # Resume must supply the same tokenizer metadata used when saving;
            # otherwise the strengthened checkpoint identity must reject it.
            resumed_stream = io.StringIO()
            with contextlib.redirect_stdout(resumed_stream):
                resumed_exit = main([
                    "--data", str(corpus),
                    "--output", str(checkpoint),
                    "--resume", str(checkpoint),
                    "--objective", "LONG_CONTEXT_CAUSAL_LM",
                    "--profile", "smoke",
                    "--epochs", "1",
                    "--batch-size", "1",
                    "--max-seq-len", "32",
                    "--chunk-size", "8",
                    "--memory-slots", "2",
                    "--chunk-latent-count", "2",
                    "--d-model", "16",
                    "--layers", "2",
                    "--heads", "4",
                    "--kv-heads", "2",
                    "--d-ff", "32",
                    "--tokenizer-vocab-size", "260",
                    "--tokenizer-sample-bytes", "1024",
                    "--validation-fraction", "0",
                    "--full-bptt",
                    "--max-steps", "3",
                    "--device", "cpu",
                ])
            self.assertEqual(resumed_exit, 0)
            resumed_report = json.loads(resumed_stream.getvalue())
            self.assertEqual(resumed_report["global_step"], 3)


    def test_long_context_cli_uses_streaming_tbptt_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "streamed-corpus"
            corpus.mkdir()
            (corpus / "streamed-document.txt").write_text(
                "ADGI causal memory should carry useful context across training windows. " * 8,
                encoding="utf-8",
            )
            (corpus / "second-streamed-document.txt").write_text(
                "A second sequence verifies the learned recurrent memory path. " * 8,
                encoding="utf-8",
            )
            checkpoint = root / "streamed-long-context.pt"
            report_stream = io.StringIO()
            with contextlib.redirect_stdout(report_stream):
                exit_code = main([
                    "--data", str(corpus),
                    "--output", str(checkpoint),
                    "--objective", "LONG_CONTEXT_CAUSAL_LM",
                    "--profile", "smoke",
                    "--epochs", "1",
                    "--batch-size", "1",
                    "--max-seq-len", "32",
                    "--chunk-size", "8",
                    "--memory-slots", "2",
                    "--chunk-latent-count", "2",
                    "--d-model", "16",
                    "--layers", "2",
                    "--heads", "4",
                    "--kv-heads", "2",
                    "--d-ff", "32",
                    "--tokenizer-vocab-size", "260",
                    "--tokenizer-sample-bytes", "2048",
                    "--validation-fraction", "0",
                    "--gradient-horizon-chunks", "2",
                    "--max-steps", "2",
                    "--device", "cpu",
                ])
            self.assertEqual(exit_code, 0)
            report = json.loads(report_stream.getvalue())
            self.assertEqual(report["gradient_mode"], "TBPTT")
            self.assertEqual(report["gradient_horizon_chunks"], 2)
            self.assertEqual(report["backward_strategy"], "WINDOWED_TBPTT")
            self.assertGreater(report["history"][1]["streaming_backward_windows"], 1)
            self.assertTrue(all(item["target_coverage_exactly_once"] for item in report["history"]))
            gradients = report["history"][1]["gradient_health"]
            self.assertEqual(gradients["layers_with_finite_nonzero_grad"], 2)
            self.assertTrue(gradients["chunk_compressor"]["finite_nonzero_gradient"])
            self.assertTrue(gradients["memory_reducer"]["finite_nonzero_gradient"])
            self.assertTrue(checkpoint.is_file())
            self.assertEqual(report["global_step"], 2)


    def test_long_context_cli_defaults_to_streaming_tbptt_horizon_eight(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "default-tbptt-corpus"
            corpus.mkdir()
            (corpus / "long-document.txt").write_text(
                "ADGI default streaming TBPTT must process every chunk exactly once. " * 6,
                encoding="utf-8",
            )
            (corpus / "second-long-document.txt").write_text(
                "The next document verifies exactly one optimizer step per stream. " * 6,
                encoding="utf-8",
            )
            checkpoint = root / "default-tbptt.pt"
            report_stream = io.StringIO()
            with contextlib.redirect_stdout(report_stream):
                exit_code = main([
                    "--data", str(corpus),
                    "--output", str(checkpoint),
                    "--objective", "LONG_CONTEXT_CAUSAL_LM",
                    "--profile", "smoke",
                    "--epochs", "1",
                    "--batch-size", "1",
                    "--max-seq-len", "512",
                    "--chunk-size", "8",
                    "--memory-slots", "2",
                    "--chunk-latent-count", "2",
                    "--d-model", "16",
                    "--layers", "2",
                    "--heads", "4",
                    "--kv-heads", "2",
                    "--d-ff", "32",
                    "--tokenizer-vocab-size", "260",
                    "--tokenizer-sample-bytes", "4096",
                    "--validation-fraction", "0",
                    "--max-steps", "2",
                    "--device", "cpu",
                ])
            self.assertEqual(exit_code, 0)
            report = json.loads(report_stream.getvalue())
            self.assertEqual(report["gradient_mode"], "TBPTT")
            self.assertEqual(report["gradient_horizon_chunks"], 8)
            self.assertEqual(report["backward_strategy"], "WINDOWED_TBPTT")
            self.assertEqual(report["global_step"], 2)
            self.assertEqual(report["train_documents"], 2)
            self.assertGreater(report["history"][0]["chunks"], 8)
            self.assertGreater(report["history"][1]["chunks"], 8)
            self.assertGreater(report["history"][0]["streaming_backward_windows"], 1)
            self.assertGreater(report["history"][1]["streaming_backward_windows"], 1)
            self.assertTrue(all(item["target_coverage_exactly_once"] for item in report["history"]))
            self.assertEqual(
                report["target_tokens"], sum(item["target_tokens"] for item in report["history"])
            )
            gradients = report["history"][1]["gradient_health"]
            self.assertEqual(gradients["physical_layer_count"], 2)
            self.assertEqual(gradients["layers_with_finite_nonzero_grad"], 2)
            self.assertTrue(gradients["chunk_compressor"]["finite_nonzero_gradient"])
            self.assertTrue(gradients["memory_reducer"]["finite_nonzero_gradient"])
            self.assertTrue(checkpoint.is_file())

    def test_long_context_cli_evaluates_held_out_validation_loss_without_optimizer_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "validation-corpus"
            corpus.mkdir()
            (corpus / "train-candidate-a.txt").write_text(
                "ADGI training stream learns causal language patterns. " * 3,
                encoding="utf-8",
            )
            (corpus / "validation-candidate-b.txt").write_text(
                "Held out evaluation measures next token prediction on unseen documents. " * 3,
                encoding="utf-8",
            )
            checkpoint = root / "validation-long-context.pt"
            report_stream = io.StringIO()
            with contextlib.redirect_stdout(report_stream):
                exit_code = main([
                    "--data", str(corpus),
                    "--output", str(checkpoint),
                    "--objective", "LONG_CONTEXT_CAUSAL_LM",
                    "--profile", "smoke",
                    "--epochs", "1",
                    "--batch-size", "1",
                    "--max-seq-len", "128",
                    "--chunk-size", "16",
                    "--memory-slots", "2",
                    "--chunk-latent-count", "2",
                    "--d-model", "16",
                    "--layers", "2",
                    "--heads", "4",
                    "--kv-heads", "2",
                    "--d-ff", "32",
                    "--tokenizer-vocab-size", "260",
                    "--tokenizer-sample-bytes", "2048",
                    "--validation-fraction", "0.5",
                    "--gradient-horizon-chunks", "2",
                    "--max-steps", "1",
                    "--device", "cpu",
                ])
            self.assertEqual(exit_code, 0)
            report = json.loads(report_stream.getvalue())
            self.assertEqual(report["train_documents"], 1)
            self.assertEqual(report["validation_documents"], 1)
            self.assertEqual(report["validation_documents_evaluated"], 1)
            self.assertEqual(report["validation_status"], "EVALUATED")
            self.assertGreater(report["validation_target_tokens"], 1)
            self.assertTrue(torch.isfinite(torch.tensor(report["validation_loss"])).item())
            self.assertEqual(report["global_step"], 1)
            self.assertEqual(len(report["history"]), 1)
            self.assertTrue(checkpoint.is_file())


if __name__ == "__main__":
    unittest.main()
