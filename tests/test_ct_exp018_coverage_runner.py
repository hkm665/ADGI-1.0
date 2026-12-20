"""Contract tests for the CT-EXP-018 formal runner and artifact validator."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiments.causal_transportability.run_ct_exp018_coverage import (
    clopper_pearson_lower,
    run_study,
)
from experiments.causal_transportability.validate_ct_exp018_coverage_artifacts import (
    EXPECTED_CELLS,
    validate,
)


class CTExp018CoverageContractTests(unittest.TestCase):
    def test_exact_cp_lower_bound_is_conservative(self):
        lower = clopper_pearson_lower(5000, 5000, 0.05 / 6)
        self.assertGreater(lower, 0.998)
        self.assertLess(lower, 1.0)

    def test_formal_mode_rejects_non_preregistered_parameters(self):
        with self.assertRaises(ValueError):
            run_study(5, 20261220, 512, formal=True)

    def test_validator_accepts_complete_six_cell_fixture(self):
        rows = []
        for cell in EXPECTED_CELLS:
            for replicate in range(2):
                old_upper = 0.30
                new_upper = 0.25
                old_width = 0.50 + 0.40 * old_upper
                new_width = 0.50 + 0.40 * new_upper
                rows.append({
                    "cell": cell,
                    "replicate": replicate,
                    "population_mmd": 0.10,
                    "mcdiarmid_mmd_upper": old_upper,
                    "candidate_mmd_upper": new_upper,
                    "mcdiarmid_mmd_covers": True,
                    "candidate_mmd_covers": True,
                    "mcdiarmid_target_covers": True,
                    "candidate_target_covers": True,
                    "mcdiarmid_target_width": old_width,
                    "candidate_target_width": new_width,
                    "paired_width_difference": new_width - old_width,
                    "weighted_empirical_mmd": 0.08,
                    "candidate_source_radius": 0.1,
                    "candidate_target_radius": 0.1,
                })
        summary = {
            "replicates_per_cell": 2,
            "expected_cells": list(EXPECTED_CELLS),
            "raw_row_count": len(rows),
            "formal": False,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary_path = root / "summary.json"
            rows_path = root / "rows.jsonl"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            rows_path.write_text(
                "".join(json.dumps(row) + "\\n" for row in rows), encoding="utf-8"
            )
            result = validate(summary_path, rows_path)
        self.assertEqual(result["status"], "VALIDATED_COMPLETE")
        self.assertEqual(result["raw_row_count"], 12)

    def test_validator_rejects_duplicate_replicate_key(self):
        row = {
            "cell": EXPECTED_CELLS[0], "replicate": 0,
            "population_mmd": 0.1, "mcdiarmid_mmd_upper": 0.3,
            "candidate_mmd_upper": 0.25, "mcdiarmid_mmd_covers": True,
            "candidate_mmd_covers": True, "mcdiarmid_target_covers": True,
            "candidate_target_covers": True, "mcdiarmid_target_width": 0.62,
            "candidate_target_width": 0.60, "paired_width_difference": -0.02,
            "weighted_empirical_mmd": 0.1, "candidate_source_radius": 0.1,
            "candidate_target_radius": 0.1,
        }
        rows = [row, dict(row)]
        summary = {
            "replicates_per_cell": 1,
            "expected_cells": list(EXPECTED_CELLS),
            "raw_row_count": 2,
            "formal": False,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary_path, rows_path = root / "summary.json", root / "rows.jsonl"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            rows_path.write_text("".join(json.dumps(x) + "\\n" for x in rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate(summary_path, rows_path)


if __name__ == "__main__":
    unittest.main()
