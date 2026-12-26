import json
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.diagnose_layer_attention_ablation import load_cases, random_direction_hook


class LayerAttentionDiagnosticCaseTests(unittest.TestCase):
    def write_cases(self, rows):
        handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False)
        try:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        finally:
            handle.close()
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)
        return handle.name

    def row(self, **updates):
        value = {
            "case_id": "zh-coreference-001",
            "language": "zh",
            "relation_family": "coreference_ellipsis",
            "context": "小王把书放在桌上。后来他离开了。",
            "question": "谁离开了？",
            "positive": "小王。",
            "negative": "桌子。",
        }
        value.update(updates)
        return value

    def test_random_direction_control_preserves_per_token_norm_and_is_reproducible(self):
        source = torch.tensor([[[3.0, 4.0], [1.0, 2.0]]])
        hook_a = random_direction_hook(17, torch.device("cpu"))
        hook_b = random_direction_hook(17, torch.device("cpu"))
        result_a = hook_a(None, None, source)
        result_b = hook_b(None, None, source)
        self.assertTrue(torch.allclose(result_a.norm(dim=-1), source.norm(dim=-1), atol=1e-6))
        self.assertTrue(torch.equal(result_a, result_b))
        self.assertFalse(torch.equal(result_a, source))

    def test_loads_valid_bilingual_relation_cases(self):
        path = self.write_cases([
            self.row(),
            self.row(case_id="en-negation-001", language="en", relation_family="scope_negation_condition",
                     context="Mia did not open the door.",
                     question="Did Mia open it?", positive="No.", negative="Yes."),
        ])
        cases = load_cases(path)
        self.assertEqual(len(cases), 2)
        self.assertEqual({row["language"] for row in cases}, {"zh", "en"})

    def test_rejects_missing_required_field(self):
        row = self.row()
        del row["negative"]
        with self.assertRaisesRegex(ValueError, "non-empty string fields"):
            load_cases(self.write_cases([row]))

    def test_rejects_duplicate_case_ids(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            load_cases(self.write_cases([self.row(), self.row()]))

    def test_rejects_unsupported_language_and_identical_candidates(self):
        with self.assertRaisesRegex(ValueError, "language must be zh or en"):
            load_cases(self.write_cases([self.row(language="fr")]))
        with self.assertRaisesRegex(ValueError, "must differ"):
            load_cases(self.write_cases([self.row(negative="小王。")]))


if __name__ == "__main__":
    unittest.main()
