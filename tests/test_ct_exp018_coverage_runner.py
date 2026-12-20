"""Contract tests for the CT-EXP-018 formal runner and artifact validator."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from experiments.causal_transportability import run_ct_exp018_coverage as runner_module
from experiments.causal_transportability.run_ct_exp018_coverage import (
    clopper_pearson_lower,
    run_study,
)
from experiments.causal_transportability.run_hilbert_eb_pilot import run_pilot
from experiments.causal_transportability.analytic_truth_audit import truth_for
from experiments.causal_transportability.validate_ct_exp018_failure_artifacts import validate as validate_failure
from experiments.causal_transportability.validate_ct_exp018_failure_artifacts import _load_jsonl as load_failure_jsonl
from experiments.causal_transportability.validate_ct_exp018_coverage_artifacts import (
    EXPECTED_CELLS,
    _coverage,
    _width_summary,
    validate,
    _load_jsonl as load_complete_jsonl,
)


class CTExp018CoverageContractTests(unittest.TestCase):
    def test_exact_cp_lower_bound_is_conservative(self):
        lower = clopper_pearson_lower(5000, 5000, 0.05 / 6)
        self.assertGreater(lower, 0.998)
        self.assertLess(lower, 1.0)

    def test_preregistered_coverage_families_have_exact_six_cell_thresholds(self):
        # The preregistration controls the six cells separately for each
        # coverage family: MMD and target ATE are not pooled into one 12-test
        # family. Freeze the exact minimum success counts at n=5,000.
        cases = (
            ("candidate_mmd_covers", 0.975, 4856),
            ("candidate_target_covers", 0.950, 4740),
        )
        for flag, nominal, minimum_successes in cases:
            with self.subTest(flag=flag):
                records = [
                    {flag: index < minimum_successes}
                    for index in range(5000)
                ]
                runner_result = runner_module.coverage_summary(
                    records, flag, nominal
                )
                validator_result = _coverage(records, flag, nominal)
                floor = nominal - 0.01
                self.assertEqual(runner_result, validator_result)
                self.assertEqual(runner_result["successes"], minimum_successes)
                self.assertGreaterEqual(
                    runner_result["exact_one_sided_cp_lower_bonferroni"],
                    floor,
                )
                previous = clopper_pearson_lower(
                    minimum_successes - 1, 5000, 0.05 / 6
                )
                self.assertLess(previous, floor)

    def test_pilot_checkpoint_preserves_completed_rows_and_failure_position(self):
        captured = []
        progress = {}
        from experiments.causal_transportability import run_hilbert_eb_pilot as pilot_module
        original_draw = pilot_module.draw_replicate
        calls = {"count": 0}

        def fail_on_second_replicate(*args):
            calls["count"] += 1
            if calls["count"] == 2:
                raise RuntimeError("injected replicate failure")
            return original_draw(*args)

        with patch(
            "experiments.causal_transportability.run_hilbert_eb_pilot.draw_replicate",
            side_effect=fail_on_second_replicate,
        ):
            with self.assertRaisesRegex(RuntimeError, "injected replicate failure"):
                run_pilot(
                    replicates=5, seed=20261220, subsample=512,
                    on_record=lambda cell, record: captured.append((cell, dict(record))),
                    progress=progress,
                )
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0][1]["replicate"], 0)
        self.assertEqual(progress["replicate"], 1)
        self.assertEqual(progress["data_seed"], 20261221 + 10_000_000)

    def test_runner_main_persists_failure_artifacts_and_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary_path = root / "summary.json"
            rows_path = root / "rows.jsonl"
            partial_path = root / "partial_rows.jsonl"
            failures_path = root / "failures.json"
            summary_path.write_text('{"stale": true}', encoding="utf-8")
            rows_path.write_text('{"stale": true}\n', encoding="utf-8")
            partial_path.write_text('{"stale": true}\n', encoding="utf-8")
            failures_path.write_text('{"stale": true}', encoding="utf-8")

            def injected_failure(*args, on_record=None, progress=None):
                on_record(EXPECTED_CELLS[0], {"replicate": 0, "data_seed": 30261220})
                progress.update({
                    "phase": "replicate", "cell": EXPECTED_CELLS[0],
                    "replicate": 1, "data_seed": 30261221,
                })
                raise RuntimeError("injected runner failure")

            with patch.object(sys, "argv", [
                "run_ct_exp018_coverage", "--replicates", "5",
                "--summary", str(summary_path), "--rows", str(rows_path),
            ]), patch.object(runner_module, "run_study", side_effect=injected_failure):
                with self.assertRaises(SystemExit) as raised:
                    runner_module.main()
            self.assertEqual(raised.exception.code, 1)
            failure_result = validate_failure(
                summary_path, root / "partial_rows.jsonl", root / "failures.json"
            )
            self.assertEqual(failure_result["status"], "VALIDATED_FAILURE_ARTIFACT_NO_COVERAGE_DECISION")
            self.assertFalse(rows_path.exists())
            self.assertNotIn("stale", summary_path.read_text(encoding="utf-8"))
            self.assertNotIn("stale", partial_path.read_text(encoding="utf-8"))
            self.assertNotIn("stale", failures_path.read_text(encoding="utf-8"))

    def test_failure_validator_rejects_duplicate_out_of_order_wrong_seed_and_cross_cell_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary_path, partial_path, failures_path = root / "summary.json", root / "partial.jsonl", root / "failures.json"
            summary_path.write_text(json.dumps({
                "status": "FAILED_INCOMPLETE_NO_COVERAGE_DECISION",
                "formal": False,
                "candidate_all_cell_coverage_gate_passes": None, "results": {},
                "root_seed": 20261220, "replicates_per_cell": 5,
                "subsample_per_domain": 512, "raw_row_count": 2,
            }), encoding="utf-8")
            failures_path.write_text(json.dumps({
                "status": "FAILED_STOPPED_NO_COVERAGE_DECISION", "failure_count": 1,
                "partial_row_count": 2, "formal": False, "root_seed": 20261220,
                "replicates_per_cell_requested": 5, "subsample_per_domain": 512,
                "failure": {"phase": "replicate", "cell": EXPECTED_CELLS[0],
                    "replicate": 2, "data_seed": 30261222,
                    "exception_type": "RuntimeError", "message": "stop"},
            }), encoding="utf-8")
            good = [
                {"cell": EXPECTED_CELLS[0], "replicate": 0, "data_seed": 30261220},
                {"cell": EXPECTED_CELLS[0], "replicate": 1, "data_seed": 30261221},
            ]
            for bad in (
                [good[0], good[0]],
                [good[1], good[0]],
                [good[0], {**good[1], "data_seed": 999}],
                [good[0], {**good[1], "cell": EXPECTED_CELLS[1], "data_seed": 40261220}],
            ):
                partial_path.write_text("".join(json.dumps(row) + "\n" for row in bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    validate_failure(summary_path, partial_path, failures_path)

    def test_failure_validator_accepts_preflight_failure_without_cell_position(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary_path, partial_path, failures_path = root / "summary.json", root / "partial.jsonl", root / "failures.json"
            summary_path.write_text(json.dumps({
                "status": "FAILED_INCOMPLETE_NO_COVERAGE_DECISION",
                "formal": False,
                "candidate_all_cell_coverage_gate_passes": None, "results": {},
                "root_seed": 20261220, "replicates_per_cell": 5,
                "subsample_per_domain": 512, "raw_row_count": 0,
            }), encoding="utf-8")
            partial_path.write_text("", encoding="utf-8")
            failures_path.write_text(json.dumps({
                "status": "FAILED_STOPPED_NO_COVERAGE_DECISION", "failure_count": 1,
                "partial_row_count": 0, "formal": False, "root_seed": 20261220,
                "replicates_per_cell_requested": 5, "subsample_per_domain": 512,
                "failure": {"phase": "preflight", "cell": None, "replicate": None,
                    "data_seed": None, "exception_type": "ArithmeticError", "message": "audit failed"},
            }), encoding="utf-8")
            self.assertEqual(validate_failure(summary_path, partial_path, failures_path)["phase"], "preflight")
            malformed = json.loads(failures_path.read_text(encoding="utf-8"))
            malformed["failure"].update({"phase": "runner_summary", "cell": EXPECTED_CELLS[0], "replicate": 0, "data_seed": 30261220})
            failures_path.write_text(json.dumps(malformed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must not carry a replicate position"):
                validate_failure(summary_path, partial_path, failures_path)

    def test_failure_artifact_validator_rejects_coverage_decision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary_path = root / "summary.json"
            partial_path = root / "partial_rows.jsonl"
            failures_path = root / "failures.json"
            summary_path.write_text(json.dumps({
                "status": "FAILED_INCOMPLETE_NO_COVERAGE_DECISION",
                "formal": False,
                "candidate_all_cell_coverage_gate_passes": True,
                "results": {}, "raw_row_count": 1,
                "root_seed": 20261220, "replicates_per_cell": 5,
                "subsample_per_domain": 512,
            }), encoding="utf-8")
            partial_path.write_text(json.dumps({
                "cell": EXPECTED_CELLS[0], "replicate": 0, "data_seed": 30261220,
            }) + "\n", encoding="utf-8")
            failures_path.write_text(json.dumps({
                "status": "FAILED_STOPPED_NO_COVERAGE_DECISION", "failure_count": 1,
                "partial_row_count": 1, "formal": False, "root_seed": 20261220,
                "replicates_per_cell_requested": 5, "subsample_per_domain": 512,
                "failure": {
                    "phase": "replicate", "cell": EXPECTED_CELLS[0], "replicate": 1,
                    "data_seed": 30261221, "exception_type": "RuntimeError",
                    "message": "injected failure",
                },
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must not publish coverage decisions"):
                validate_failure(summary_path, partial_path, failures_path)

    def test_formal_mode_rejects_non_preregistered_parameters(self):
        with self.assertRaises(ValueError):
            run_study(5, 20261220, 512, formal=True)

    def test_validator_accepts_complete_six_cell_fixture(self):
        rows = []
        for cell in EXPECTED_CELLS:
            scenario, ell_text = cell.split("|ell=", 1)
            truth = truth_for(scenario, float(ell_text))
            for replicate in range(2):
                old_upper = 0.30
                new_upper = 0.25
                old_width = 0.50 + 0.40 * old_upper
                new_width = 0.50 + 0.40 * new_upper
                rows.append({
                    "cell": cell,
                    "replicate": replicate,
                    "data_seed": 20261220 + (EXPECTED_CELLS.index(cell) // 2) * 1_000_000 + (1 + EXPECTED_CELLS.index(cell) % 2) * 10_000_000 + replicate,
                    "source_ate_truth": truth["source_ate_truth"],
                    "target_ate_truth": truth["target_ate_truth"],
                    "source_ate_estimate": 0.0,
                    "source_ate_low": -0.25,
                    "source_ate_high": 0.25,
                    "source_ate_radius": 0.25,
                    "old_target_low": -0.25 - 0.20 * old_upper,
                    "old_target_high": 0.25 + 0.20 * old_upper,
                    "candidate_target_low": -0.25 - 0.20 * new_upper,
                    "candidate_target_high": 0.25 + 0.20 * new_upper,
                    "population_mmd": truth["population_mmd"],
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
        results = {}
        for cell in EXPECTED_CELLS:
            cell_rows = [row for row in rows if row["cell"] == cell]
            results[cell] = {
                "replicates": 2,
                "candidate_mmd_coverage": _coverage(cell_rows, "candidate_mmd_covers", 0.975),
                "candidate_target_ate_coverage": _coverage(cell_rows, "candidate_target_covers", 0.950),
                "mcdiarmid_mmd_coverage": _coverage(cell_rows, "mcdiarmid_mmd_covers", 0.975),
                "mcdiarmid_target_ate_coverage": _coverage(cell_rows, "mcdiarmid_target_covers", 0.950),
                "paired_width": _width_summary(cell_rows),
            }
        summary = {
            "replicates_per_cell": 2,
            "root_seed": 20261220,
            "subsample_per_domain": 512,
            "expected_cells": list(EXPECTED_CELLS),
            "raw_row_count": len(rows),
            "formal": False,
            "results": results,
            "candidate_all_cell_coverage_gate_passes": None,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary_path = root / "summary.json"
            rows_path = root / "rows.jsonl"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            rows_path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            result = validate(summary_path, rows_path)
        self.assertEqual(result["status"], "VALIDATED_COMPLETE_AND_RECOMPUTED")
        self.assertEqual(result["raw_row_count"], 12)
        self.assertTrue(result["summary_recomputed_from_raw_flags"])

    def test_validator_rejects_summary_not_recomputed_from_raw_rows(self):
        rows = []
        for cell in EXPECTED_CELLS:
            scenario, ell_text = cell.split("|ell=", 1)
            truth = truth_for(scenario, float(ell_text))
            for replicate in range(2):
                old_upper, new_upper = 0.30, 0.25
                old_width, new_width = 0.62, 0.60
                rows.append({
                    "cell": cell, "replicate": replicate,
                    "data_seed": 20261220 + (EXPECTED_CELLS.index(cell) // 2) * 1_000_000 + (1 + EXPECTED_CELLS.index(cell) % 2) * 10_000_000 + replicate,
                    "source_ate_truth": truth["source_ate_truth"], "target_ate_truth": truth["target_ate_truth"],
                    "source_ate_estimate": 0.0, "source_ate_low": -0.25,
                    "source_ate_high": 0.25, "source_ate_radius": 0.25,
                    "old_target_low": -0.25 - 0.20 * old_upper,
                    "old_target_high": 0.25 + 0.20 * old_upper,
                    "candidate_target_low": -0.25 - 0.20 * new_upper,
                    "candidate_target_high": 0.25 + 0.20 * new_upper,
                    "population_mmd": truth["population_mmd"],
                    "mcdiarmid_mmd_upper": old_upper, "candidate_mmd_upper": new_upper,
                    "mcdiarmid_mmd_covers": True, "candidate_mmd_covers": True,
                    "mcdiarmid_target_covers": True, "candidate_target_covers": True,
                    "mcdiarmid_target_width": old_width, "candidate_target_width": new_width,
                    "paired_width_difference": new_width-old_width, "weighted_empirical_mmd": 0.08,
                    "candidate_source_radius": 0.1, "candidate_target_radius": 0.1,
                })
        results = {}
        for cell in EXPECTED_CELLS:
            group = [row for row in rows if row["cell"] == cell]
            results[cell] = {
                "replicates": 2,
                "candidate_mmd_coverage": _coverage(group, "candidate_mmd_covers", 0.975),
                "candidate_target_ate_coverage": _coverage(group, "candidate_target_covers", 0.950),
                "mcdiarmid_mmd_coverage": _coverage(group, "mcdiarmid_mmd_covers", 0.975),
                "mcdiarmid_target_ate_coverage": _coverage(group, "mcdiarmid_target_covers", 0.950),
                "paired_width": _width_summary(group),
            }
        results[EXPECTED_CELLS[0]]["candidate_mmd_coverage"]["successes"] = 0
        summary = {
            "replicates_per_cell": 2, "root_seed": 20261220, "expected_cells": list(EXPECTED_CELLS),
            "raw_row_count": len(rows), "formal": False, "results": results,
            "candidate_all_cell_coverage_gate_passes": None,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary_path, rows_path = root / "summary.json", root / "rows.jsonl"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            rows_path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate(summary_path, rows_path)

    def test_validator_rejects_coverage_flag_inconsistent_with_endpoints(self):
        summary, rows = run_study(5, 20261220, 512, formal=False)
        corrupted = [dict(row) for row in rows]
        corrupted[0]["candidate_mmd_covers"] = not corrupted[0]["candidate_mmd_covers"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary_path, rows_path = root / "summary.json", root / "rows.jsonl"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            rows_path.write_text("".join(json.dumps(x) + "\n" for x in corrupted), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disagrees with interval endpoints"):
                validate(summary_path, rows_path)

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
            rows_path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate(summary_path, rows_path)


    def test_complete_validator_rejects_truncation_duplicate_keys_boolean_numbers_and_row_reordering(self):
        summary, rows = run_study(5, 20261220, 512, formal=False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary_path = root / "summary.json"
            rows_path = root / "rows.jsonl"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")

            valid_lines = [json.dumps(row, allow_nan=False) for row in rows]
            rows_path.write_text("\n".join(valid_lines) + "\n", encoding="utf-8")
            self.assertEqual(validate(summary_path, rows_path)["raw_row_count"], 30)

            rows_path.write_text("\n".join(valid_lines), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "newline-terminated"):
                validate(summary_path, rows_path)

            duplicate_line = valid_lines[0].replace('{"cell":', '{"cell":"duplicate","cell":', 1)
            rows_path.write_text(duplicate_line + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate JSON object key"):
                validate(summary_path, rows_path)

            corrupted = [dict(row) for row in rows]
            corrupted[0]["data_seed"] = True
            rows_path.write_text("".join(json.dumps(row) + "\n" for row in corrupted), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "data_seed must be an integer"):
                validate(summary_path, rows_path)

            reordered = list(rows)
            reordered[0], reordered[1] = reordered[1], reordered[0]
            rows_path.write_text("".join(json.dumps(row) + "\n" for row in reordered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exact ordered cell/replicate schedule"):
                validate(summary_path, rows_path)

            corrupted = [dict(row) for row in rows]
            corrupted[0]["population_mmd"] = -0.01
            rows_path.write_text("".join(json.dumps(row) + "\n" for row in corrupted), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "negative MMD value or upper bound"):
                validate(summary_path, rows_path)

            rows_path.write_text('{"value":NaN}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-standard JSON numeric constant"):
                load_complete_jsonl(rows_path)


    def test_failure_jsonl_parser_rejects_truncated_and_duplicate_key_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.jsonl"
            path.write_text('{"cell":"x"}\n', encoding="utf-8")
            self.assertEqual(load_failure_jsonl(path), [{"cell": "x"}])
            path.write_text('{"cell":"x"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "newline-terminated"):
                load_failure_jsonl(path)
            path.write_text('{"cell":"x","cell":"y"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate JSON object key"):
                load_failure_jsonl(path)

    def test_workflow_preserves_interruption_sentinel_and_fails_missing_summary(self):
        workflow = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ct-exp018-preregistered-coverage.yml").read_text(encoding="utf-8")
        self.assertGreaterEqual(workflow.count("touch artifacts/ct_exp018/runner_interrupted.marker"), 2)
        self.assertGreaterEqual(workflow.count('rm -f artifacts/ct_exp018/runner_interrupted.marker'), 2)
        self.assertIn("ERROR: runner summary is missing", workflow)
        self.assertIn("exit 1", workflow)
        self.assertIn("if: always()", workflow)
        self.assertIn("actions/upload-artifact@v4", workflow)
        self.assertIn("default: false", workflow)


if __name__ == "__main__":
    unittest.main()
