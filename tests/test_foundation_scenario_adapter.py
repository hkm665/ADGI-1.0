import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from adgi.foundation_scenario_adapter import generate_scenario_task_candidates


class FoundationScenarioAdapterTests(unittest.TestCase):
    def record(self, **overrides):
        row = {
            "id": "PY-001", "domain": "Python", "scenario": "A task runs twice",
            "context": "Two threads race on a shared boolean flag.",
            "task": {"type": "diagnose_design_verify", "prompt": "Explain the race and fix it."},
            "expected_solution": "Use a lock around the check-and-set; use a cross-process primitive when needed.",
            "failure_modes": ["A non-atomic check-then-set permits both callers to enter."],
            "verification": {"method": "Barrier-started concurrent test", "acceptance": "At most one worker enters."},
            "learning_objective": "thread synchronization", "difficulty": "intermediate",
            "provenance": {"authoring": "ADGI-original-human-authored-scenario", "license": "CC0-1.0",
                           "third_party_text": False, "reuse_allowed": True,
                           "license_evidence_url": "https://example.invalid/declarations/cc0",
                           "review_status": "needs_domain_expert_review"},
            "split": "train_candidate",
        }
        row.update(overrides)
        return row

    def test_adapts_scenario_without_promoting_review_or_verification(self):
        result = generate_scenario_task_candidates(
            {"version": "1.0.0", "license": "CC0-1.0", "records": [self.record()]},
            source_url="https://github.com/example/repo/blob/abc/scenarios.json",
        )
        self.assertEqual(result["candidate_count"], 1)
        row = result["candidates"][0]
        self.assertEqual(row["id"], "PY-001-TASK-01")
        self.assertEqual(row["task_type"], "diagnose_design_verify")
        self.assertTrue(row["license"]["reuse_allowed"])
        self.assertEqual(row["review"]["status"], "pending")
        self.assertEqual(row["verification"]["status"], "not_run")
        self.assertEqual(row["split_family"], "scenario-family:python:thread synchronization")

    def test_same_concept_family_never_crosses_splits(self):
        rows = [self.record(id=f"PY-{i:03d}") for i in range(1, 8)]
        result = generate_scenario_task_candidates(
            {"license": "CC0-1.0", "records": rows},
            source_url="https://example.invalid/scenarios.json",
        )
        by_family = {}
        for row in result["candidates"]:
            by_family.setdefault(row["split_family"], set()).add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in by_family.values()))

    def test_unknown_or_non_original_license_is_not_approved(self):
        provenance = {"authoring": "external", "license": "NOASSERTION", "third_party_text": True}
        result = generate_scenario_task_candidates(
            {"license": "CC0-1.0", "records": [self.record(provenance=provenance)]},
            source_url="https://example.invalid/scenarios.json",
        )
        self.assertFalse(result["candidates"][0]["license"]["reuse_allowed"])
        self.assertEqual(result["candidates"][0]["license"]["status"], "review_required")

    def test_dataset_level_license_cannot_replace_missing_record_license(self):
        row = self.record()
        del row["provenance"]["license"]
        result = generate_scenario_task_candidates(
            {"license": "CC0-1.0", "records": [row]},
            source_url="https://example.invalid/scenarios.json")
        self.assertFalse(result["candidates"][0]["license"]["reuse_allowed"])
        self.assertEqual(result["candidates"][0]["license"]["spdx"], "NOASSERTION")

    def test_cc0_without_explicit_reuse_permission_is_not_approved(self):
        row = self.record()
        row["provenance"]["reuse_allowed"] = False
        result = generate_scenario_task_candidates(
            {"license": "CC0-1.0", "records": [row]},
            source_url="https://example.invalid/scenarios.json")
        self.assertFalse(result["candidates"][0]["license"]["reuse_allowed"])
        self.assertEqual(result["candidates"][0]["license"]["status"], "review_required")

    def test_generic_cc0_license_text_is_not_record_evidence(self):
        row = self.record()
        row["provenance"]["license_evidence_url"] = "https://creativecommons.org/publicdomain/zero/1.0/"
        result = generate_scenario_task_candidates(
            {"license": "CC0-1.0", "records": [row]},
            source_url="https://example.invalid/scenarios.json")
        self.assertFalse(result["candidates"][0]["license"]["reuse_allowed"])
        self.assertEqual(result["candidates"][0]["license"]["status"], "review_required")

    def test_missing_record_license_evidence_is_not_approved(self):
        row = self.record()
        row["provenance"].pop("license_evidence_url", None)
        result = generate_scenario_task_candidates(
            {"license": "CC0-1.0", "records": [row]},
            source_url="https://example.invalid/scenarios.json")
        self.assertFalse(result["candidates"][0]["license"]["reuse_allowed"])

    def test_task_specific_constraints_are_included_in_task_hash(self):
        first = self.record()
        first["task"]["constraints"] = {"python": "3.12", "must_be_thread_safe": True}
        second = self.record(id="PY-002")
        second["task"]["constraints"] = {"python": "3.13", "must_be_thread_safe": True}
        result = generate_scenario_task_candidates(
            {"license": "CC0-1.0", "records": [first, second]},
            source_url="https://example.invalid/scenarios.json")
        self.assertEqual(result["candidate_count"], 2)
        self.assertNotEqual(result["candidates"][0]["provenance"]["content_hash"],
                            result["candidates"][1]["provenance"]["content_hash"])
        self.assertEqual(result["candidates"][0]["constraints"]["task_specific_constraints"],
                         {"python": "3.12", "must_be_thread_safe": True})

    def test_malformed_task_constraints_are_rejected(self):
        row = self.record()
        row["task"]["constraints"] = "not-an-object"
        result = generate_scenario_task_candidates(
            {"license": "CC0-1.0", "records": [row]},
            source_url="https://example.invalid/scenarios.json")
        self.assertEqual(result["candidate_count"], 0)
        self.assertEqual(result["rejected"][0]["reason"], "invalid_task_constraints")

    def test_task_content_hash_is_distinct_from_source_record_hash(self):
        result = generate_scenario_task_candidates(
            {"license": "CC0-1.0", "records": [self.record()]},
            source_url="https://example.invalid/scenarios.json")
        provenance = result["candidates"][0]["provenance"]
        self.assertEqual(len(provenance["content_hash"]), 64)
        self.assertEqual(len(provenance["source_record_sha256"]), 64)
        self.assertNotEqual(provenance["content_hash"], provenance["source_record_sha256"])

    def test_rejects_malformed_records(self):
        result = generate_scenario_task_candidates(
            {"records": [{"id": "broken"}]}, source_url="https://example.invalid/scenarios.json")
        self.assertEqual(result["candidate_count"], 0)
        self.assertEqual(result["rejected_count"], 1)

    def test_cli_writes_candidates_and_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.json"
            output = root / "out.jsonl"
            report = root / "report.json"
            source.write_text(json.dumps({"license": "CC0-1.0", "records": [self.record()]}), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-m", "adgi.foundation_scenario_adapter", str(source),
                 "--source-url", "https://example.invalid/scenarios.json",
                 "--output", str(output), "--report", str(report)],
                text=True, capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertEqual(len(output.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["candidate_count"], 1)


if __name__ == "__main__":
    unittest.main()
