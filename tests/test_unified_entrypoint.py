import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from adgi import run_workflow, __version__, start_controller, resume_controller, controller_status
from adgi.runtime import _HANDLERS

ROOT = Path(__file__).resolve().parents[1]


class UnifiedEntryPointTests(unittest.TestCase):
    def test_package_exports_runtime_api(self):
        self.assertTrue(callable(run_workflow))
        self.assertTrue(callable(start_controller))
        self.assertTrue(callable(resume_controller))
        self.assertTrue(callable(controller_status))
        self.assertEqual(__version__, "1.0-alpha.87")

    def test_core_discovery_is_reachable_from_runtime(self):
        self.assertIn("exact_symbolic_discovery", _HANDLERS)

    def test_discovery_verify_holdout_pipeline(self):
        workflow = json.loads((ROOT / "examples/workflows/adgi_discovery_verify_holdout.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="alpha52-test")
        self.assertEqual(report["status"], "succeeded")
        output = report["tasks"][0]["output"]
        self.assertEqual(output["status"], "discovery_found")
        self.assertEqual(output["provenance"]["training_ids"], ["a1", "a2", "a3", "a4"])
        self.assertEqual(output["provenance"]["holdout_ids"], ["a5", "a6"])
        self.assertTrue(output["results"])
        self.assertTrue(all(item["holdout_pass"] for item in output["results"]))
        self.assertEqual([x["stage"] for x in output["pipeline"]], [
            "problem_and_data_validation", "candidate_generation_and_exact_fit",
            "independent_training_replay", "untouched_holdout_evaluation"])
        self.assertEqual(report["cognitive_state"]["claim_status_counts"]["conditional"], 1)

    def test_python_m_adgi_default_runs_integrated_pipeline(self):
        with tempfile.TemporaryDirectory() as temp:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT)
            result = subprocess.run(
                [sys.executable, "-m", "adgi"], cwd=temp, env=env,
                text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            report_path = Path(temp) / "artifacts/runtime_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "succeeded")
            self.assertEqual(report["summary"]["succeeded"], 1)

    def test_discovery_runtime_requires_predeclared_holdout(self):
        workflow = json.loads((ROOT / "examples/workflows/adgi_discovery_verify_holdout.json").read_text(encoding="utf-8"))
        workflow["tasks"][0]["input"]["dataset"].pop("holdout_ids")
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="missing-holdout")
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["tasks"][0]["status"], "failed")
        self.assertIn("predeclared holdout_ids", report["tasks"][0]["error"]["message"])

    def test_chinese_tax_business_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT)
            output = Path(temp) / "tax.json"
            result = subprocess.run(
                [sys.executable, "-m", "adgi", "tax-zh",
                 "居民个人，本年度累计金额：工资收入十二万元，劳务报酬两万元，专项扣除一万八千元，专项附加扣除两万四千元，已确认符合全年一次性奖金条件，年终奖三万元，已预缴税额五千元。",
                 "--bonus-mode", "compare", "--output", str(output)],
                cwd=ROOT, env=env, text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["calculation"]["selected_bonus_mode"], "separate")
            self.assertEqual(report["calculation"]["settlement_amount"], "-3080.00")

    def test_legacy_cli_problem_invocation_still_works(self):
        with tempfile.TemporaryDirectory() as temp:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT)
            result = subprocess.run(
                [sys.executable, "-m", "adgi.cli", "examples/jug_3l5l.json",
                 "--history", str(Path(temp) / "runs.jsonl")],
                cwd=ROOT, env=env, text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            self.assertIn("验证：validated", result.stdout)


if __name__ == "__main__":
    unittest.main()
