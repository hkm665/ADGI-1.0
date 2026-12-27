import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch


class ContinuousScratchEndToEndSmokeTests(unittest.TestCase):
    def test_cpu_training_writes_resumable_accounting_v2_checkpoint(self):
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="adgi-scratch-smoke-") as temporary:
            root = Path(temporary)
            corpus = root / "dialogues.jsonl"
            output = root / "run"
            rows = []
            for index in range(6):
                rows.append({
                    "id": f"smoke-{index}",
                    "tree_id": f"smoke-tree-{index}",
                    "language": "en",
                    "turns": [
                        {"role": "user", "content": f"Tell me about topic {index}."},
                        {"role": "assistant", "content": f"Topic {index} is useful and interesting."},
                    ],
                })
            corpus.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            command = [
                sys.executable,
                "build/continuous_scratch.py",
                "--train-jsonl", str(corpus),
                "--out-dir", str(output),
                "--layers", "1",
                "--d-model", "32",
                "--heads", "4",
                "--kv-heads", "2",
                "--ffn-dim", "64",
                "--max-seq-len", "64",
                "--batch-size", "1",
                "--lr", "0.001",
                "--warmup-steps", "1",
                "--token-budget", "1",
                "--max-examples", "0",
                "--vocab-size", "300",
                "--tokenizer-examples", "6",
                "--log-every", "1",
                "--save-every", "1",
                "--amp", "none",
                "--device", "cpu",
                "--seed", "17",
            ]
            completed = subprocess.run(
                command,
                cwd=repo_root,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=180,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout)
            self.assertIn("DONE steps=", completed.stdout)

            checkpoint_path = output / "m.pt"
            self.assertTrue(checkpoint_path.is_file(), completed.stdout)
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.assertEqual(state["token_accounting_version"], 2)
            self.assertGreaterEqual(state["step"], 1)
            self.assertGreaterEqual(state["tokens"], 1)
            self.assertGreater(state["input_tokens"], 0)
            self.assertIn("sampler", state)
            self.assertIn("rng_state", state)
            self.assertIn("scaler", state)
            self.assertEqual(state["precision_contract"]["device_type"], "cpu")
            tokenizer = json.loads((output / "tokenizer.json").read_text(encoding="utf-8"))
            self.assertEqual(
                tokenizer["_adgi_training_contract"]["training_example_selection"],
                "deterministic-global-random-v2",
            )


if __name__ == "__main__":
    unittest.main()
