import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_oasst1_optimizer_exposure.py"
SPEC = importlib.util.spec_from_file_location("audit_oasst1_optimizer_exposure", SCRIPT)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class OptimizerExposureAuditTests(unittest.TestCase):
    def test_concentration_handles_empty_and_skewed_exposure(self):
        self.assertEqual(AUDIT.concentration({})["unique_dialogues"], 0)
        result = AUDIT.concentration({"dominant": 90, "small": 10})
        self.assertEqual(result["unique_dialogues"], 2)
        self.assertAlmostEqual(result["gini"], 0.4)
        self.assertAlmostEqual(result["top_1pct_share"], 0.9)

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_cli_audits_native_pair_aware_batches_and_accumulation(self):
        rows = []
        for index in range(8):
            user = f"question {index}"
            answer = f"answer {index}"
            text_value = f"User:\n{user}\n\nAssistant:\n{answer}"
            user_start = len("User:\n")
            user_end = user_start + len(user)
            assistant_start = user_end + 2
            assistant_body_start = assistant_start + len("Assistant:\n")
            answer_end = assistant_body_start + len(answer)
            rows.append({
                "id": f"dialogue-{index}",
                "text": text_value,
                "message_spans": [
                    {"role": "User", "header_start": 0, "body_start": user_start,
                     "body_end": user_end, "message_end": user_end},
                    {"role": "Assistant", "header_start": assistant_start,
                     "body_start": assistant_body_start, "body_end": answer_end,
                     "message_end": answer_end},
                ],
            })
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dialogues.jsonl"
            output = Path(directory) / "audit.json"
            source.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            argv = [
                "audit", "--source", str(source), "--output", str(output),
                "--batch-size", "2", "--max-seq-len", "64",
                "--gradient-accumulation-steps", "2", "--seed", "17",
            ]
            with patch.object(sys, "argv", argv):
                AUDIT.main()
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["audit_type"], "data_loader_and_accumulation_simulation_no_training")
            self.assertGreater(report["counts"]["train_batches"], 0)
            self.assertEqual(
                report["counts"]["optimizer_updates_simulated"],
                (report["counts"]["train_batches"] + 1) // 2,
            )
            self.assertGreater(report["counts"]["supervised_target_tokens"], 0)
            self.assertGreater(report["dialogue_exposure"]["unique_dialogues"], 0)
            self.assertEqual(
                report["dialogue_window_exposure"]["total"],
                report["counts"]["train_windows"],
            )
            self.assertGreater(report["dialogue_window_exposure"]["max"], 0)
            target_distribution = report["window_target_token_distribution"]
            self.assertEqual(target_distribution["samples"], report["counts"]["train_windows"])
            self.assertEqual(
                target_distribution["target_tokens"],
                report["counts"]["supervised_target_tokens"],
            )
            self.assertGreaterEqual(
                target_distribution["windows_at_most_4"], 0
            )
            self.assertEqual(
                report["user_context_window_diagnostics"]["windows_with_truncated_user"], 0
            )
            self.assertEqual(
                report["dialogue_structure"]["assistant_turn_count_distribution"]["total"],
                7,
            )
            self.assertTrue(all(
                row["assistant_turn_count"] >= 1
                for row in report["dialogue_structure"]["top_20_by_window_count"]
            ))
            self.assertTrue(all(row["microbatch_count"] in (1, 2)
                                for row in report["per_update"]))


if __name__ == "__main__":
    unittest.main()
