import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adgi.cognitive_controller import (
    ControllerError, controller_status, resume_controller, start_controller, _select_admissible_probe,
)

ROOT = Path(__file__).resolve().parents[1]


def mission_fixture():
    return {
        "schema_version": 1,
        "mission_id": "controller-test",
        "controller_max_rounds": 4,
        "dataset": {
            "variables": ["x"],
            "holdout_ids": ["h1"],
            "observations": [
                {"id": "t1", "state": {"x": 1}, "value": 2, "source": "train"},
                {"id": "t2", "state": {"x": 2}, "value": 4, "source": "train"},
                {"id": "t3", "state": {"x": 3}, "value": 6, "source": "train"},
                {"id": "t4", "state": {"x": 4}, "value": 8, "source": "train"},
                {"id": "h1", "state": {"x": 5}, "value": 10, "source": "holdout"},
            ],
        },
        "probe_states": [{"x": 6}, {"x": 7}],
    }


def analysis(proposal, survivors=None):
    return {"rounds": [{"survivors": survivors or [{"generated_features": ["x^2"], "coefficients": {"x": "2"}}],
                        "probe_design": {"proposal": proposal}}]}


class CognitiveControllerTests(unittest.TestCase):
    def test_start_pauses_and_does_not_invent_observation(self):
        proposal = {"state": {"x": "6"}, "prediction_spread": "4"}
        with tempfile.TemporaryDirectory() as temp, patch(
            "adgi.cognitive_controller._analyze", return_value=analysis(proposal)
        ):
            path = Path(temp) / "controller.json"
            result = start_controller(mission_fixture(), controller_path=path)
            saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "awaiting_external_observation")
        self.assertEqual(result["proposal"]["state"], {"x": "6"})
        self.assertEqual(len(saved["mission"]["dataset"]["observations"]), 5)
        self.assertTrue(saved["assurance"]["controller_never_generates_measurements"])

    def test_resume_requires_exact_proposed_state_and_external_source(self):
        proposal = {"state": {"x": "6"}}
        with tempfile.TemporaryDirectory() as temp, patch(
            "adgi.cognitive_controller._analyze", return_value=analysis(proposal)
        ):
            path = Path(temp) / "controller.json"
            start_controller(mission_fixture(), controller_path=path)
            with self.assertRaisesRegex(ControllerError, "does not match"):
                resume_controller({"id": "obs1", "state": {"x": 7}, "value": 12, "source": "meter"}, controller_path=path)
            with self.assertRaisesRegex(ControllerError, "source"):
                resume_controller({"id": "obs1", "state": {"x": 6}, "value": 12}, controller_path=path)

    def test_external_observation_updates_model_and_keeps_holdout_immutable(self):
        first = {"state": {"x": "6"}, "prediction_spread": "4"}
        second = {"state": {"x": "7"}, "prediction_spread": "2"}
        reports = [analysis(first, [{"generated_features": ["x^2"]}]),
                   analysis(second, [{"generated_features": ["x^2"]}, {"generated_features": ["x^3"]}])]
        with tempfile.TemporaryDirectory() as temp, patch(
            "adgi.cognitive_controller._analyze", side_effect=reports
        ):
            path = Path(temp) / "controller.json"
            start_controller(mission_fixture(), controller_path=path)
            result = resume_controller({"id": "external-1", "state": {"x": 6}, "value": 12,
                                        "source": "independent measurement station"}, controller_path=path)
            saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "awaiting_external_observation")
        self.assertEqual(result["round"], 2)
        self.assertEqual(saved["mission"]["dataset"]["observations"][-1]["id"], "external-1")
        self.assertEqual(saved["mission"]["dataset"]["holdout_ids"], ["h1"])
        self.assertTrue(saved["events"][-1]["holdout_fingerprint_unchanged"])
        self.assertEqual(saved["events"][-1]["hypothesis_change"]["added"], 1)

    def test_duplicate_observation_id_is_rejected(self):
        proposal = {"state": {"x": "6"}}
        with tempfile.TemporaryDirectory() as temp, patch(
            "adgi.cognitive_controller._analyze", return_value=analysis(proposal)
        ):
            path = Path(temp) / "controller.json"
            start_controller(mission_fixture(), controller_path=path)
            with self.assertRaisesRegex(ControllerError, "duplicate"):
                resume_controller({"id": "t1", "state": {"x": 6}, "value": 12, "source": "meter"}, controller_path=path)

    def test_scripted_feedback_batches_are_rejected(self):
        mission = mission_fixture()
        mission["feedback_batches"] = [[{"id": "fake", "state": {"x": 6}, "value": 12, "source": "x"}]]
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ControllerError, "pre-scripted"):
                start_controller(mission, controller_path=Path(temp) / "controller.json")

    def test_status_reads_persisted_controller(self):
        with tempfile.TemporaryDirectory() as temp, patch(
            "adgi.cognitive_controller._analyze", return_value=analysis(None)
        ):
            path = Path(temp) / "controller.json"
            start_controller(mission_fixture(), controller_path=path)
            result = controller_status(controller_path=path)
        self.assertEqual(result["status"], "no_discriminating_experiment")

    def test_controller_state_is_not_silently_overwritten(self):
        with tempfile.TemporaryDirectory() as temp, patch(
            "adgi.cognitive_controller._analyze", return_value=analysis(None)
        ):
            path = Path(temp) / "controller.json"
            start_controller(mission_fixture(), controller_path=path)
            with self.assertRaisesRegex(ControllerError, "already exists"):
                start_controller(mission_fixture(), controller_path=path)

    def test_extrapolation_is_not_selected_without_explicit_permission(self):
        report = {"rounds": [{"probe_design": {
            "proposal": {"state": {"x": "100"}, "is_extrapolation": True},
            "ranked_alternatives": [
                {"state": {"x": "100"}, "is_extrapolation": True},
                {"state": {"x": "2"}, "is_extrapolation": False},
            ],
        }}]}
        selected = _select_admissible_probe(report, allow_extrapolation=False)
        self.assertEqual(selected["state"], {"x": "2"})

    def test_extrapolation_requires_explicit_opt_in_when_only_probe(self):
        report = {"rounds": [{"probe_design": {
            "proposal": {"state": {"x": "100"}, "is_extrapolation": True}
        }}]}
        self.assertIsNone(_select_admissible_probe(report, allow_extrapolation=False))
        report = {"rounds": [{"probe_design": {
            "proposal": {"state": {"x": "100"}, "is_extrapolation": True}
        }}]}
        self.assertIsNotNone(_select_admissible_probe(report, allow_extrapolation=True))

    def test_real_mission_without_discriminating_candidates_stops_safely(self):
        mission = json.loads((ROOT / "examples/missions/alpha40_closed_loop_discovery.json").read_text(encoding="utf-8"))
        mission.pop("feedback_batches", None)
        with tempfile.TemporaryDirectory() as temp:
            result = start_controller(mission, controller_path=Path(temp) / "real.json")
        self.assertEqual(result["status"], "no_discriminating_experiment")
        self.assertIsNone(result["proposal"])


if __name__ == "__main__":
    unittest.main()
