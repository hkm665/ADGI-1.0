import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from adgi.native_training import NativeTrainingConfig, save_native_checkpoint, train_native_transformer, load_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model


class NativeRetrievalTrainingCliTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_cli_finetunes_existing_native_checkpoint_and_evaluates_sealed_split(self):
        def target(index):
            return {
                "schema": "adgi-native-retrieval-plan-v1",
                "action": "retrieve",
                "query": f"python exception handling topic {index}",
                "domain": "python",
                "knowledge_kind": "procedural_skill",
                "entities": [f"topic-{index}"],
                "max_results": 3,
                "reason": "The answer requires verified technical knowledge.",
            }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_path = root / "base.pt"
            output_path = root / "retrieval.pt"
            data_path = root / "retrieval.jsonl"
            report_path = root / "report.json"
            model = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=2048, dropout=0.0,
            ))
            save_native_checkpoint(
                base_path, model,
                tokenizer_metadata={"kind": "byte-utf8-v1"},
            )
            base_digest = hashlib.sha256(base_path.read_bytes()).hexdigest()
            examples = []
            for index in range(8):
                examples.append({
                    "user_request": f"Explain Python exception handling for case {index}.",
                    "target_plan": target(index),
                    "split_family_id": f"reviewed-family-{index}",
                    "source_ref": f"reviewed-source:{index}",
                    "license_status": "cc0",
                    "license_ref": "https://example.org/adgi-original-cc0",
                    "review_status": "approved",
                    "verification_status": "passed",
                    "training_approved": True,
                })
            data_path.write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in examples),
                encoding="utf-8",
            )
            command = [
                sys.executable, "scripts/train_native_retrieval.py",
                "--data", str(data_path),
                "--pretrained", str(base_path),
                "--output", str(output_path),
                "--report", str(report_path),
                "--authorize-reviewed-data",
                "--epochs", "1",
                "--batch-size", "2",
                "--max-steps", "1",
                "--max-seq-len", "2048",
                "--device", "cpu",
            ]
            completed = subprocess.run(
                command, cwd=Path(__file__).resolve().parents[1],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + "\n" + completed.stderr)
            self.assertTrue(output_path.is_file())
            self.assertTrue(report_path.is_file())
            self.assertEqual(hashlib.sha256(base_path.read_bytes()).hexdigest(), base_digest)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["training"]["global_step"], 1)
            self.assertFalse(report["training"]["resume_supported"])
            self.assertTrue(report["manifest"]["training_authorized_by_caller"])
            self.assertGreater(report["sealed_test"]["batch_count"], 0)
            restored = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=2048, dropout=0.0,
            ))
            metadata = load_native_checkpoint(output_path, restored)
            self.assertIn("retrieval_sft", metadata["tokenizer_metadata"])
            training_state = metadata["training_state"]
            self.assertEqual(training_state["completed_epochs"], 0)
            self.assertEqual(training_state["global_step"], 1)
            self.assertTrue(training_state["partial_epoch"])
            self.assertEqual(
                training_state["resume_policy"],
                "inference_only",
            )
            self.assertFalse(training_state["resume_supported"])
            self.assertEqual(training_state["checkpoint_kind"], "partial_inference_snapshot")
            payload = torch.load(output_path, map_location="cpu", weights_only=True)
            self.assertIsNone(payload["optimizer_state"])
            resume_model = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=2048, dropout=0.0,
            ))
            before_resume = {
                name: value.detach().clone()
                for name, value in resume_model.state_dict().items()
            }
            with self.assertRaisesRegex(ValueError, "inference-only partial snapshot"):
                train_native_transformer(
                    resume_model,
                    [],
                    config=NativeTrainingConfig(epochs=1),
                    resume_from=output_path,
                )
            self.assertTrue(all(
                torch.equal(value, resume_model.state_dict()[name])
                for name, value in before_resume.items()
            ))


if __name__ == "__main__":
    unittest.main()
