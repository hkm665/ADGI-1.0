import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adgi.cognitive_controller import (
    ControllerError, controller_status, resume_controller, start_controller, finalize_controller,
    _select_admissible_probe, _deterministic_belief_update, _gaussian_belief_update,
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


    def test_three_way_controller_excludes_sealed_rows_from_analysis(self):
        mission = mission_fixture(); ds = mission["dataset"]
        ds["train_ids"], ds["validation_ids"], ds["sealed_test_ids"] = ["t1","t2","t3"], ["t4"], ["h1"]
        ds.pop("holdout_ids")
        seen=[]
        def analyze(mission, cognition_path, round_number):
            seen.append({r["id"] for r in mission["dataset"]["observations"]})
            return analysis(None)
        with tempfile.TemporaryDirectory() as temp, patch("adgi.cognitive_controller._analyze", side_effect=analyze):
            path=Path(temp)/"controller.json"; start_controller(mission, controller_path=path)
            saved=json.loads(path.read_text())
        self.assertEqual(seen,[{"t1","t2","t3","t4"}])
        self.assertEqual(saved["protocol_mode"],"three_way_sealed")
        self.assertEqual(saved["assurance"]["sealed_test_policy"],"one-time post-lock evaluation; no sealed values enter model selection")

    def test_three_way_resume_adds_observation_to_train_only(self):
        mission=mission_fixture(); ds=mission["dataset"]
        ds["train_ids"],ds["validation_ids"],ds["sealed_test_ids"]=["t1","t2","t3"],["t4"],["h1"]; ds.pop("holdout_ids")
        seen=[]
        def analyze(mission,cognition_path,round_number):
            seen.append({r["id"] for r in mission["dataset"]["observations"]})
            return analysis({"state":{"x":"6"}} if round_number==1 else None)
        with tempfile.TemporaryDirectory() as temp, patch("adgi.cognitive_controller._analyze",side_effect=analyze):
            path=Path(temp)/"controller.json"; start_controller(mission,controller_path=path)
            resume_controller({"id":"external-1","state":{"x":6},"value":12,"source":"lab"},controller_path=path)
            saved=json.loads(path.read_text())
        self.assertEqual(seen,[{"t1","t2","t3","t4"},{"t1","t2","t3","t4","external-1"}])
        self.assertIn("external-1",saved["mission"]["dataset"]["train_ids"])
        self.assertEqual(saved["mission"]["dataset"]["validation_ids"],["t4"])
        self.assertEqual(saved["mission"]["dataset"]["sealed_test_ids"],["h1"])

    def test_three_way_controller_freezes_and_unseals_once_after_model_lock(self):
        mission=mission_fixture(); ds=mission["dataset"]
        ds["train_ids"],ds["validation_ids"],ds["sealed_test_ids"]=["t1","t2","t3"],["t4"],["h1"]; ds.pop("holdout_ids")
        candidate={"generated_features":[],"coefficients":{"x":"2"}}
        report=analysis(None,[candidate]); report["search_complete"]=True
        with tempfile.TemporaryDirectory() as temp, patch("adgi.cognitive_controller._analyze",return_value=report):
            path=Path(temp)/"controller.json"; start_controller(mission,controller_path=path)
            result=finalize_controller(controller_path=path,code_commit="a"*40)
            self.assertEqual(result["status"],"sealed_test_evaluated")
            self.assertTrue(result["finalization"]["sealed_test_opened"])
            self.assertEqual(result["finalization"]["pass_count"],1)
            self.assertEqual(result["finalization"]["candidate_results"][0]["predictions"][0]["observation_id"],"h1")
            with self.assertRaisesRegex(ControllerError,"already been finalized"):
                finalize_controller(controller_path=path,code_commit="a"*40)

    def test_three_way_controller_refuses_model_lock_with_pending_probe(self):
        mission=mission_fixture(); ds=mission["dataset"]
        ds["train_ids"],ds["validation_ids"],ds["sealed_test_ids"]=["t1","t2","t3"],["t4"],["h1"]; ds.pop("holdout_ids")
        with tempfile.TemporaryDirectory() as temp, patch("adgi.cognitive_controller._analyze",return_value=analysis({"state":{"x":"6"}})):
            path=Path(temp)/"controller.json"; start_controller(mission,controller_path=path)
            with self.assertRaisesRegex(ControllerError,"awaiting observation"):
                finalize_controller(controller_path=path,code_commit="a"*40)

    def test_three_way_controller_detects_sealed_partition_tampering(self):
        mission=mission_fixture(); ds=mission["dataset"]
        ds["train_ids"],ds["validation_ids"],ds["sealed_test_ids"]=["t1","t2","t3"],["t4"],["h1"]; ds.pop("holdout_ids")
        report=analysis(None,[{"generated_features":[],"coefficients":{"x":"2"}}]); report["search_complete"]=True
        with tempfile.TemporaryDirectory() as temp, patch("adgi.cognitive_controller._analyze",return_value=report):
            path=Path(temp)/"controller.json"; start_controller(mission,controller_path=path)
            saved=json.loads(path.read_text()); saved["mission"]["dataset"]["observations"][-1]["value"]=999
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ControllerError,"SEALED_TEST integrity"):
                finalize_controller(controller_path=path,code_commit="a"*40)

    def test_real_mission_without_discriminating_candidates_stops_safely(self):
        mission = json.loads((ROOT / "examples/missions/alpha40_closed_loop_discovery.json").read_text(encoding="utf-8"))
        mission.pop("feedback_batches", None)
        with tempfile.TemporaryDirectory() as temp:
            result = start_controller(mission, controller_path=Path(temp) / "real.json")
        self.assertEqual(result["status"], "no_discriminating_experiment")
        self.assertIsNone(result["proposal"])


if __name__ == "__main__":
    unittest.main()


class DeterministicBeliefUpdateTests(unittest.TestCase):
    def test_exact_observation_reweights_surviving_hypotheses(self):
        proposal = {"predictions": {"h1": "12", "h2": "12", "h3": "18", "h4": "20"}}
        result = _deterministic_belief_update(proposal, "12")
        self.assertEqual(result["status"], "updated")
        self.assertEqual(result["posterior"], {"h1": "1/2", "h2": "1/2"})
        self.assertEqual(result["rejected_hypotheses"], ["h3", "h4"])

    def test_observation_matching_no_hypothesis_fails_closed(self):
        proposal = {"predictions": {"h1": "12", "h2": "18"}}
        result = _deterministic_belief_update(proposal, "13")
        self.assertEqual(result["status"], "model_misspecification_detected")
        self.assertEqual(result["posterior"], {})
        self.assertEqual(set(result["rejected_hypotheses"]), {"h1", "h2"})

    def test_belief_update_does_not_claim_noise_model(self):
        proposal = {"predictions": {"h1": "12", "h2": "18"}}
        result = _deterministic_belief_update(proposal, "12")
        self.assertEqual(result["observation_model"], "deterministic_exact_no_measurement_noise")


class ControllerBeliefIntegrationTests(unittest.TestCase):
    def test_resume_persists_posterior_and_keeps_external_measurement_gate(self):
        proposal = {"state": {"x": "6"}, "predictions": {"h1": "12", "h2": "12", "h3": "18"}}
        with tempfile.TemporaryDirectory() as temp, patch(
            "adgi.cognitive_controller._analyze", return_value=analysis(proposal)
        ):
            path = Path(temp) / "controller.json"
            start_controller(mission_fixture(), controller_path=path)
            result = resume_controller({"id": "obs-belief", "state": {"x": 6}, "value": 12,
                                        "source": "independent instrument"}, controller_path=path)
            saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "awaiting_external_observation")
        self.assertEqual(saved["belief_state"]["weights"], {"h1": "1/2", "h2": "1/2"})
        self.assertEqual(saved["events"][-1]["belief_update"]["status"], "updated")
        self.assertTrue(saved["events"][-1]["holdout_fingerprint_unchanged"])

    def test_unexplained_observation_stops_controller_instead_of_fabricating_model(self):
        proposal = {"state": {"x": "6"}, "predictions": {"h1": "12", "h2": "18"}}
        with tempfile.TemporaryDirectory() as temp, patch(
            "adgi.cognitive_controller._analyze", return_value=analysis(proposal)
        ):
            path = Path(temp) / "controller.json"
            start_controller(mission_fixture(), controller_path=path)
            result = resume_controller({"id": "obs-mismatch", "state": {"x": 6}, "value": 13,
                                        "source": "independent instrument"}, controller_path=path)
            saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "model_misspecification_detected")
        self.assertIsNone(saved["current_proposal"])
        self.assertEqual(saved["belief_state"]["weights"], {})
        self.assertEqual(saved["events"][-1]["event"], "model_misspecification_detected")


class GaussianBeliefUpdateTests(unittest.TestCase):
    def test_gaussian_likelihood_prefers_nearest_prediction(self):
        result = _gaussian_belief_update(
            {"predictions": {"near": "10", "far": "20"}}, "11", 1.0
        )
        self.assertEqual(result["status"], "updated")
        self.assertGreater(result["posterior"]["near"], result["posterior"]["far"])
        self.assertAlmostEqual(sum(result["posterior"].values()), 1.0)
        self.assertEqual(result["observation_model"], "gaussian_known_sigma")
        self.assertTrue(math.isfinite(result["log_evidence"]))

    def test_gaussian_update_uses_nonuniform_prior(self):
        result = _gaussian_belief_update(
            {"predictions": {"a": "10", "b": "10"}}, "10", 2.0,
            prior_weights={"a": 3, "b": 1},
        )
        self.assertAlmostEqual(result["posterior"]["a"], 0.75)
        self.assertAlmostEqual(result["posterior"]["b"], 0.25)

    def test_gaussian_update_is_stable_for_extreme_residuals(self):
        result = _gaussian_belief_update(
            {"predictions": {"a": "0", "b": "1000"}}, "100000", 0.01
        )
        self.assertAlmostEqual(sum(result["posterior"].values()), 1.0)
        self.assertEqual(result["posterior"]["b"], 1.0)

    def test_gaussian_update_rejects_invalid_sigma_and_prior(self):
        proposal = {"predictions": {"a": "1", "b": "2"}}
        for sigma in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ControllerError):
                _gaussian_belief_update(proposal, "1", sigma)
        for prior in ({"a": -1, "b": 2}, {"a": 0, "b": 0}, {"a": 1}, {"a": float("nan"), "b": 1}):
            with self.assertRaises(ControllerError):
                _gaussian_belief_update(proposal, "1", 1, prior_weights=prior)

    def test_gaussian_update_requires_exact_candidate_prior_keys(self):
        with self.assertRaisesRegex(ControllerError, "exactly"):
            _gaussian_belief_update(
                {"predictions": {"a": "1", "b": "2"}}, "1", 1,
                prior_weights={"a": 1, "stale-id": 1},
            )


class ModelRevisionProposalTests(unittest.TestCase):
    def test_mismatch_produces_reviewable_revision_without_auto_adoption(self):
        proposal = {"state": {"x": "6"}, "predictions": {"h1": "12", "h2": "18"}}
        with tempfile.TemporaryDirectory() as temp, patch(
            "adgi.cognitive_controller._analyze", return_value=analysis(proposal)
        ):
            path = Path(temp) / "controller.json"
            start_controller(mission_fixture(), controller_path=path)
            result = resume_controller({"id": "obs-revision", "state": {"x": 6}, "value": 13,
                                        "source": "independent instrument"}, controller_path=path)
            saved = json.loads(path.read_text(encoding="utf-8"))
        revision = saved["model_revision_proposal"]
        self.assertEqual(result["status"], "model_misspecification_detected")
        self.assertFalse(revision["automatic_adoption"])
        self.assertFalse(revision["candidate_added_automatically"])
        self.assertFalse(revision["sealed_test_accessed"])
        self.assertIn("omitted_variable_or_missing_interaction", revision["possible_causes"])
        self.assertIsNone(result["proposal"])
        self.assertEqual(result["model_revision_proposal"], revision)


class GaussianControllerIntegrationTests(unittest.TestCase):
    def test_resume_uses_explicit_noise_sigma_and_persists_posterior(self):
        proposal = {"state": {"x": "6"}, "predictions": {"h1": "12", "h2": "14", "h3": "20"}}
        with tempfile.TemporaryDirectory() as temp, patch(
            "adgi.cognitive_controller._analyze", return_value=analysis(proposal)
        ):
            path = Path(temp) / "controller.json"
            start_controller(mission_fixture(), controller_path=path)
            result = resume_controller({"id": "obs-noisy", "state": {"x": 6}, "value": 13,
                                        "noise_sigma": 1.0, "source": "independent instrument"},
                                       controller_path=path)
            saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "awaiting_external_observation")
        self.assertEqual(saved["belief_state"]["last_update"]["observation_model"], "gaussian_known_sigma")
        self.assertAlmostEqual(sum(saved["belief_state"]["weights"].values()), 1.0)
        self.assertEqual(saved["events"][-1]["belief_update"]["sigma"], 1.0)

    def test_mission_noise_sigma_is_explicitly_used(self):
        proposal = {"state": {"x": "6"}, "predictions": {"h1": "12", "h2": "14"}}
        mission = mission_fixture()
        mission["measurement_noise_sigma"] = 0.5
        with tempfile.TemporaryDirectory() as temp, patch(
            "adgi.cognitive_controller._analyze", return_value=analysis(proposal)
        ):
            path = Path(temp) / "controller.json"
            start_controller(mission, controller_path=path)
            resume_controller({"id": "obs-noisy-mission", "state": {"x": 6}, "value": 13,
                               "source": "independent instrument"}, controller_path=path)
            saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["belief_state"]["last_update"]["sigma"], 0.5)

