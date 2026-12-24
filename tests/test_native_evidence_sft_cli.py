import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_training import NativeTrainingConfig, save_native_checkpoint, train_native_transformer
from adgi.native_transformer import NativeTransformerConfig, build_model


class NativeEvidenceSFTCliTests(unittest.TestCase):
    def test_cli_trains_from_exact_base_checkpoint_without_overwriting_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_path = root / "base.pt"
            output_path = root / "evidence-sft.pt"
            data_path = root / "reviewed.jsonl"
            config = NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=1024, dropout=0.0,
            )
            base_model = build_model(config)
            save_native_checkpoint(
                base_path, base_model,
                tokenizer_metadata={
                    "tokenizer": "utf8-byte-v1", "kind": "byte-utf8-v1",
                    "vocab_size": 260, "pad": 0, "bos": 1, "eos": 2, "unk": 3,
                },
                training_state={
                    "model_version": "base-evidence-sft-test",
                    "global_step": 2,
                    "completed_epochs": 1,
                },
            )
            base_bytes = base_path.read_bytes()
            base_digest = hashlib.sha256(base_bytes).hexdigest()
            rows = []
            for index in range(3):
                rows.append({
                    "id": f"case-{index}",
                    "group_id": f"family-{index}",
                    "question": f"问题{index}是什么？",
                    "as_of": "2026-12-15T00:00:00+00:00",
                    "evidence": [{
                        "record_id": f"doc-{index}",
                        "content": f"事实{index}",
                        "source_ref": f"source://{index}",
                        "domain": "benchmark",
                        "verification_status": "verified",
                        "license_status": "approved",
                        "license_ref": f"license://{index}",
                    }],
                    "target_answer": f"根据证据，事实{index}。",
                    "review": {
                        "training_authorized": True,
                        "license_status": "approved",
                        "license_ref": "license://dataset",
                        "expert_review_status": "approved",
                        "independent_verification_status": "passed",
                        "verification_ref": "review://passed",
                        "reviewer_ref": "reviewer://expert",
                    },
                })
            data_path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
                encoding="utf-8",
            )
            approval_path = root / "approval.json"
            approval = {
                "schema": "adgi-evidence-sft-approval-v1",
                "approval_status": "approved",
                "training_rights_approved": True,
                "approved_by": "test-review-board",
                "approval_ref": "review://dataset-approval",
                "approved_at": "2026-12-24T00:00:00+00:00",
                "jurisdictions": ["NL"],
                "permitted_uses": ["model_training"],
                "dataset_sha256": "0" * 64,
            }
            approval_path.write_text(json.dumps(approval), encoding="utf-8")
            command = [
                sys.executable, "scripts/train_native_evidence_sft.py",
                "--data", str(data_path),
                "--approval-manifest", str(approval_path),
                "--pretrained", str(base_path),
                "--output", str(output_path),
                "--epochs", "1",
                "--batch-size", "1",
                "--max-steps", "1",
                "--learning-rate", "0.001",
                "--seed", "7",
            ]
            rejected = subprocess.run(
                command, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("SHA-256 does not match", rejected.stderr)
            self.assertFalse(output_path.exists())

            approval["dataset_sha256"] = hashlib.sha256(data_path.read_bytes()).hexdigest()
            approval_path.write_text(json.dumps(approval), encoding="utf-8")
            completed = subprocess.run(
                command, capture_output=True, text=True, check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr + completed.stdout)
            self.assertTrue(output_path.is_file())
            self.assertEqual(base_path.read_bytes(), base_bytes)
            payload = torch.load(output_path, map_location="cpu", weights_only=True)
            metadata = payload["tokenizer_metadata"]
            self.assertEqual(metadata["objective"], "native-evidence-conditioned-answer-sft-v1")
            self.assertEqual(metadata["pretrained_checkpoint_sha256"], base_digest)
            self.assertEqual(metadata["pretrained_global_step"], 2)
            training_state = payload["training_state"]
            self.assertEqual(training_state["completed_epochs"], 0)
            self.assertEqual(training_state["global_step"], 1)
            self.assertTrue(training_state["partial_epoch"])
            self.assertEqual(
                training_state["resume_policy"],
                "inference_only",
            )
            self.assertFalse(training_state["resume_supported"])
            self.assertEqual(training_state["checkpoint_kind"], "partial_inference_snapshot")
            self.assertIsNone(payload["optimizer_state"])
            resume_model = build_model(config)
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
            self.assertEqual(len(metadata["train_group_ids"]) + len(metadata["validation_group_ids"]), 3)
            self.assertEqual(json.loads(completed.stdout)["global_step"], 1)


if __name__ == "__main__":
    unittest.main()
