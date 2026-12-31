import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git_status():
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=ROOT, text=True, capture_output=True,
    )
    if result.returncode:
        raise unittest.SkipTest("git worktree status is unavailable")
    return result.stdout


class FoundationAuditWorktreeTests(unittest.TestCase):
    def test_audit_cli_outputs_stay_outside_repository_worktree(self):
        before = git_status()
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            scenario = {
                "records": [
                    {
                        "id": f"case-{i}", "domain": "Python",
                        "scenario": f"Unique incident {i}", "context": f"Context {i}",
                        "task": {"type": ["diagnose", "repair", "test"][i % 3],
                                 "prompt": f"Investigate distinct issue {i}"},
                        "expected_solution": f"Independent solution {i}",
                        "pitfalls": [f"Distinct failure mode {i}"],
                        "verification": {"status": "passed", "method": f"test method {i}",
                                         "acceptance": f"unique acceptance {i}"},
                        "difficulty": f"L{i % 3 + 1}",
                        "provenance": {"review_status": "approved"},
                    } for i in range(3)
                ]
            }
            curriculum = {
                "lessons": [
                    {"id": f"lesson-{i}", "domain": f"domain-{i}",
                     "concept": f"concept {i}", "explanation": f"explanation {i}",
                     "pitfall": f"pitfall {i}",
                     "practice": {"task_type": f"type-{i % 3}", "question": f"question {i}",
                                  "expected_answer": f"answer {i}"}}
                    for i in range(15)
                ]
            }
            scenario_path = temp / "scenario.json"
            curriculum_path = temp / "curriculum.json"
            scenario_report = temp / "scenario-report.json"
            curriculum_report = temp / "curriculum-report.json"
            scenario_path.write_text(json.dumps(scenario), encoding="utf-8")
            curriculum_path.write_text(json.dumps(curriculum), encoding="utf-8")
            first = subprocess.run(
                [sys.executable, str(ROOT / "scripts/audit_foundation_scenario_corpus.py"),
                 str(scenario_path), "--output", str(scenario_report)],
                cwd=ROOT, text=True, capture_output=True,
            )
            second = subprocess.run(
                [sys.executable, str(ROOT / "scripts/audit_foundation_curriculum_quality.py"),
                 str(curriculum_path), "--output", str(curriculum_report)],
                cwd=ROOT, text=True, capture_output=True,
            )
            self.assertEqual(first.returncode, 0, msg=first.stdout + first.stderr)
            self.assertEqual(second.returncode, 0, msg=second.stdout + second.stderr)
            self.assertTrue(scenario_report.is_file())
            self.assertTrue(curriculum_report.is_file())
        self.assertEqual(git_status(), before)


if __name__ == "__main__":
    unittest.main()
