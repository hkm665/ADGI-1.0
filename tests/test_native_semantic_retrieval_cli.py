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

from adgi.native_training import save_native_checkpoint, load_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_semantic_retrieval import NativeSemanticRetrievalHead, load_native_semantic_retrieval_checkpoint


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeSemanticRetrievalCliTests(unittest.TestCase):
    def test_cli_trains_and_saves_separate_projection_bound_to_base_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base.pt"
            data = root / "pairs.jsonl"
            output = root / "retrieval-head.pt"
            report = root / "report.json"
            model = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=128, dropout=0.0,
            ))
            save_native_checkpoint(base, model, tokenizer_metadata={"kind": "byte-utf8-v1"})
            base_sha = hashlib.sha256(base.read_bytes()).hexdigest()
            examples = []
            for i in range(10):
                examples.append({
                    "query": f"How does Python concept {i} work?",
                    "positive_document": f"Python concept {i} works through a distinct reusable mechanism.",
                    "positive_document_id": f"doc-{i}",
                    "split_family_id": f"family-{i}",
                    "source_ref": f"reviewed-source-{i}",
                    "license_status": "cc0",
                    "license_ref": "https://example.org/license",
                    "review_status": "approved",
                    "verification_status": "passed",
                    "training_approved": True,
                })
            data.write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in examples),
                encoding="utf-8",
            )
            command = [
                sys.executable, "scripts/train_native_semantic_retrieval.py",
                "--data", str(data), "--pretrained", str(base),
                "--output", str(output), "--report", str(report),
                "--authorize-reviewed-data", "--projection-dim", "8",
                "--epochs", "1", "--batch-size", "2",
                "--max-seq-len", "128", "--device", "cpu",
            ]
            completed = subprocess.run(
                command, cwd=Path(__file__).resolve().parents[1],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + "\n" + completed.stderr)
            self.assertTrue(output.is_file())
            self.assertTrue(report.is_file())
            self.assertEqual(hashlib.sha256(base.read_bytes()).hexdigest(), base_sha)
            artifact = torch.load(output, map_location="cpu", weights_only=True)
            self.assertEqual(artifact["schema"], "adgi-native-semantic-retrieval-checkpoint-v1")
            self.assertEqual(artifact["base_checkpoint_sha256"], base_sha)
            self.assertEqual(artifact["projection_dim"], 8)
            self.assertTrue(artifact["training"]["backbone_frozen"])
            restored_backbone = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=128, dropout=0.0,
            ))
            metadata = load_native_checkpoint(base, restored_backbone)
            restored_head = NativeSemanticRetrievalHead(restored_backbone, projection_dim=8)
            loaded = load_native_semantic_retrieval_checkpoint(
                output, restored_head, base_checkpoint_path=base,
                expected_tokenizer_metadata=metadata["tokenizer_metadata"],
            )
            self.assertEqual(loaded["base_checkpoint_sha256"], base_sha)
            wrong_base = root / "wrong-base.pt"
            wrong_base.write_bytes(b"not-the-trained-base")
            with self.assertRaisesRegex(ValueError, "different base checkpoint"):
                load_native_semantic_retrieval_checkpoint(
                    output, restored_head, base_checkpoint_path=wrong_base,
                    expected_tokenizer_metadata=metadata["tokenizer_metadata"],
                )
            self.assertGreater(artifact["sealed_test_metrics"]["query_count"], 0)
            report_value = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(
                report_value["capability_status"],
                "trained_retrieval_projection_sealed_metrics_reported_not_generalized",
            )


if __name__ == "__main__":
    unittest.main()
