import json
from fractions import Fraction
import tempfile
import unittest
from pathlib import Path

from adgi.autonomous_discovery import (
    DiscoveryMissionError, _design_probe, _normalize_probe_states,
    run_discovery_mission,
)

ROOT = Path(__file__).resolve().parents[1]


def sample_mission():
    dataset = json.loads((ROOT / 'examples/discovery/alpha38_composite_representation.json').read_text(encoding='utf-8'))
    return {
        'schema_version': 1,
        'mission_id': 'alpha40_closed_loop_demo',
        'dataset': dataset,
        'probe_states': [
            {'x': 0, 'z': 0}, {'x': 1, 'z': 0}, {'x': 2, 'z': 1},
            {'x': 6, 'z': 1}, {'x': 7, 'z': 3}
        ],
        'max_features': 2,
        'max_candidates': 300,
        'allow_ratio': True,
        'feedback_batches': [[
            {'id': 'external_1', 'state': {'x': 6, 'z': 1}, 'value': 49,
             'source': 'explicitly supplied synthetic measurement'}
        ]]
    }


class AutonomousDiscoveryTests(unittest.TestCase):

    def _three_way_mission(self):
        mission = sample_mission()
        mission["mission_id"] = "three_way_closed_loop"
        mission["dataset"].pop("holdout_ids", None)
        mission["dataset"]["train_ids"] = ["o0", "o1", "o2", "o3"]
        mission["dataset"]["validation_ids"] = ["o4"]
        mission["dataset"]["sealed_test_ids"] = ["o5"]
        mission["code_commit"] = "e" * 40
        return mission

    def test_sealed_unseal_failure_does_not_commit_mission_cognitive_state(self):
        from unittest.mock import patch
        from adgi.cognition import CognitiveStateStore
        mission = self._three_way_mission()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            state_path = root / "state.json"
            existing = CognitiveStateStore(state_path)
            existing.add_evidence("preexisting", "baseline evidence", "test-source", "test-group")
            existing.commit()
            before = state_path.read_bytes()
            mission["freeze_path"] = str(root / "freeze.json")
            mission["unseal_path"] = str(root / "unseal.json")
            with patch("adgi.autonomous_discovery.unseal_sealed_test", side_effect=RuntimeError("simulated unseal failure")):
                with self.assertRaisesRegex(RuntimeError, "simulated unseal failure"):
                    run_discovery_mission(mission, state_path=state_path)
            self.assertEqual(state_path.read_bytes(), before)
            self.assertTrue((root / "freeze.json").exists())
            self.assertFalse((root / "unseal.json").exists())
            saved = CognitiveStateStore(state_path).snapshot()
            self.assertEqual(set(saved["evidence"]), {"preexisting"})

    def test_autonomous_mission_freezes_candidates_before_one_time_sealed_evaluation(self):
        mission = self._three_way_mission()
        with tempfile.TemporaryDirectory() as temp:
            mission["freeze_path"] = str(Path(temp) / "freeze.json")
            mission["unseal_path"] = str(Path(temp) / "unseal.json")
            report = run_discovery_mission(mission, state_path=Path(temp) / "state.json")
        self.assertEqual(report["sealed_test_evaluation"]["role"], "SEALED_TEST")
        self.assertEqual(report["sealed_test_evaluation"]["status"], "EVALUATED_NOT_USED_FOR_SELECTION")
        self.assertTrue(report["three_way_experiment_protocol"]["candidate_manifest_complete"])
        self.assertTrue(report["three_way_experiment_protocol"]["unseal_record"])
        self.assertFalse(report["sealed_test_evaluation"]["used_for_candidate_selection"])
        self.assertNotIn("o5", report["rounds"][-1]["training_observation_ids"])
        self.assertEqual(report["rounds"][-1]["holdout_observation_ids"], ["o4"])

    def test_sealed_values_cannot_change_autonomous_candidates_or_strategy(self):
        mission_a = self._three_way_mission()
        mission_b = self._three_way_mission()
        mission_a["mission_id"] = "three_way_sealed_invariance_A"
        mission_b["mission_id"] = "three_way_sealed_invariance_B"
        for row in mission_b["dataset"]["observations"]:
            if row["id"] == "o5":
                row["value"] = "999999"
        with tempfile.TemporaryDirectory() as left, tempfile.TemporaryDirectory() as right:
            for mission, root in ((mission_a, Path(left)), (mission_b, Path(right))):
                mission["freeze_path"] = str(root / "freeze.json")
                mission["unseal_path"] = str(root / "unseal.json")
            report_a = run_discovery_mission(mission_a, state_path=Path(left) / "state.json")
            report_b = run_discovery_mission(mission_b, state_path=Path(right) / "state.json")
        self.assertEqual(
            report_a["three_way_experiment_protocol"]["candidate_manifest"],
            report_b["three_way_experiment_protocol"]["candidate_manifest"],
        )
        self.assertEqual(report_a["adaptive_strategy"]["history"], report_b["adaptive_strategy"]["history"])
        self.assertEqual(
            [r["research_diagnosis"] for r in report_a["rounds"]],
            [r["research_diagnosis"] for r in report_b["rounds"]],
        )
        self.assertNotEqual(
            report_a["sealed_test_evaluation"]["candidate_results"],
            report_b["sealed_test_evaluation"]["candidate_results"],
        )

    def test_autonomous_feedback_cannot_reuse_sealed_test_id(self):
        mission = self._three_way_mission()
        mission["feedback_batches"] = [[
            {"id": "o5", "state": {"x": 6, "z": 1}, "value": 49, "source": "forbidden sealed reuse"}
        ]]
        with tempfile.TemporaryDirectory() as temp:
            mission["freeze_path"] = str(Path(temp) / "freeze.json")
            mission["unseal_path"] = str(Path(temp) / "unseal.json")
            with self.assertRaises(DiscoveryMissionError):
                run_discovery_mission(mission, state_path=Path(temp) / "state.json")
            self.assertFalse((Path(temp) / "state.json").exists())

    def test_autonomous_incomplete_candidate_manifest_does_not_unseal(self):
        mission = self._three_way_mission()
        mission["max_candidates"] = 1
        mission["max_candidates_ceiling"] = 2
        with tempfile.TemporaryDirectory() as temp:
            mission["freeze_path"] = str(Path(temp) / "freeze.json")
            mission["unseal_path"] = str(Path(temp) / "unseal.json")
            report = run_discovery_mission(mission, state_path=Path(temp) / "state.json")
            self.assertTrue((Path(temp) / "freeze.json").exists())
            self.assertFalse((Path(temp) / "unseal.json").exists())
        self.assertEqual(
            report["three_way_experiment_protocol"]["status"],
            "sealed_test_blocked_incomplete_candidate_manifest",
        )
        self.assertIsNone(report["three_way_experiment_protocol"]["unseal_record"])

    def test_end_to_end_closed_loop_with_external_feedback(self):
        with tempfile.TemporaryDirectory() as temp:
            report = run_discovery_mission(sample_mission(), state_path=Path(temp) / 'state.json')
        self.assertEqual(report['round_count'], 2)
        self.assertEqual(report['feedback_observation_count'], 1)
        self.assertEqual(report['status'], 'awaiting_external_observation')
        self.assertEqual(report['rounds'][-1]['probe_design']['status'], 'probe_proposed')
        self.assertTrue(report['rounds'][-1]['probe_design']['proposal']['is_extrapolation'])
        self.assertGreater(report['rounds'][-1]['survivor_count'], 1)
        self.assertEqual(report['holdout_ids_immutable'], ['o4', 'o5'])
        self.assertIn("validation screens candidate survival", report["holdout_integrity"])
        self.assertIn("does not influence candidate generation", report["holdout_integrity"])
        self.assertEqual(report['rounds'][0]['probe_selection_basis'],
                         'TRAIN_CONSISTENT_CANDIDATES_ONLY')
        self.assertEqual(report['rounds'][1]['training_observation_ids'][-1], 'external_1')
        self.assertEqual(report['rounds'][1]['holdout_observation_ids'], ['o4', 'o5'])

    def test_holdout_values_cannot_change_strategy_diagnostics_or_learning(self):
        mission_a = sample_mission()
        mission_b = sample_mission()
        mission_a["mission_id"] = "holdout_policy_isolation_A"
        mission_b["mission_id"] = "holdout_policy_isolation_B"
        for row in mission_b["dataset"]["observations"]:
            if row["id"] in set(mission_b["dataset"]["holdout_ids"]):
                row["value"] = str(int(row["value"]) + 987654)
        with tempfile.TemporaryDirectory() as temp_a, tempfile.TemporaryDirectory() as temp_b:
            report_a = run_discovery_mission(mission_a, state_path=Path(temp_a) / "state.json")
            report_b = run_discovery_mission(mission_b, state_path=Path(temp_b) / "state.json")
            from adgi.cognition import CognitiveStateStore
            ledger_a = CognitiveStateStore(Path(temp_a) / "state.json").snapshot()["strategy_experiences"]
            ledger_b = CognitiveStateStore(Path(temp_b) / "state.json").snapshot()["strategy_experiences"]
        self.assertEqual([r["research_diagnosis"] for r in report_a["rounds"]],
                         [r["research_diagnosis"] for r in report_b["rounds"]])
        self.assertEqual([r.get("next_round_strategy") for r in report_a["rounds"]],
                         [r.get("next_round_strategy") for r in report_b["rounds"]])
        self.assertEqual([(x["outcome"], x["assessment"]) for x in ledger_a],
                         [(x["outcome"], x["assessment"]) for x in ledger_b])
        self.assertTrue(all(x["assessment"]["assessment_version"] == 2 for x in ledger_a))
        self.assertTrue(all(x["assessment"]["candidate_diagnostic_basis"] == "TRAIN_FITTED_CANDIDATES_ONLY" for x in ledger_a))
        self.assertTrue(all(not x["assessment"]["holdout_used_for_assessment"] for x in ledger_a))

    def test_holdout_values_cannot_change_probe_design(self):
        mission_a = sample_mission()
        mission_b = sample_mission()
        for row in mission_b["dataset"]["observations"]:
            if row["id"] in {"o4", "o5"}:
                row["value"] = str(int(row["value"]) + 1000)
        with tempfile.TemporaryDirectory() as temp_a, tempfile.TemporaryDirectory() as temp_b:
            report_a = run_discovery_mission(
                mission_a, state_path=Path(temp_a) / "state.json"
            )
            report_b = run_discovery_mission(
                mission_b, state_path=Path(temp_b) / "state.json"
            )
        probe_a = report_a["rounds"][0]["probe_design"]
        probe_b = report_b["rounds"][0]["probe_design"]
        self.assertEqual(probe_a["status"], probe_b["status"])
        self.assertEqual(probe_a.get("proposal"), probe_b.get("proposal"))
        self.assertIn("holdout results do not affect probe selection",
                      probe_a.get("selection_rule", ""))

    def test_adaptive_strategy_expands_candidate_budget_after_incomplete_search(self):
        from unittest.mock import patch
        from adgi.adaptive_representation import discover_adaptive_representation as real_discover

        mission = sample_mission()
        mission["mission_id"] = "adaptive_budget_escalation"
        mission["max_candidates"] = 10
        mission["max_candidates_ceiling"] = 80
        calls = []
        def observe(data, max_features=2, max_candidates=300, allow_ratio=True):
            calls.append(max_candidates)
            result = real_discover(data, max_features, max_candidates, allow_ratio)
            if len(calls) == 1:
                result["search_complete"] = False
                result["search_truncated"] = True
            return result
        with tempfile.TemporaryDirectory() as temp:
            with patch("adgi.autonomous_discovery.discover_adaptive_representation", side_effect=observe):
                report = run_discovery_mission(mission, state_path=Path(temp) / "state.json")
        self.assertEqual(calls, [10, 20])
        self.assertEqual(report["adaptive_strategy"]["history"][0]["action"], "increase_candidate_budget")
        self.assertEqual(report["rounds"][1]["strategy_used"]["max_candidates"], 20)

    def test_adaptive_strategy_expands_grammar_after_complete_zero_survivor_search(self):
        from unittest.mock import patch
        from adgi.adaptive_representation import discover_adaptive_representation as real_discover

        mission = sample_mission()
        mission["mission_id"] = "adaptive_grammar_escalation"
        mission["max_features"] = 1
        mission["max_features_ceiling"] = 3
        calls = []
        def observe(data, max_features=2, max_candidates=300, allow_ratio=True):
            calls.append(max_features)
            result = real_discover(data, max_features, max_candidates, allow_ratio)
            if len(calls) == 1:
                result["survivors"] = []
                result["ranked_candidates"] = []
                result["search_complete"] = True
                result["search_truncated"] = False
            return result
        with tempfile.TemporaryDirectory() as temp:
            with patch("adgi.autonomous_discovery.discover_adaptive_representation", side_effect=observe):
                report = run_discovery_mission(mission, state_path=Path(temp) / "state.json")
        self.assertEqual(calls, [1, 2])
        self.assertEqual(report["adaptive_strategy"]["history"][0]["action"], "expand_representation_grammar")
        self.assertEqual(report["rounds"][1]["strategy_used"]["max_features"], 2)

    def test_feedback_without_candidate_change_expands_grammar(self):
        from unittest.mock import patch
        from adgi.adaptive_representation import discover_adaptive_representation as real_discover

        mission = sample_mission()
        mission["mission_id"] = "adaptive_feedback_no_candidate_change"
        mission["max_features"] = 1
        mission["max_features_ceiling"] = 3
        mission["feedback_batches"].append([
            {"id": "external_2", "state": {"x": 5, "z": 2}, "value": 53,
             "source": "second explicitly supplied synthetic measurement"}
        ])
        calls = []
        first_result = {"value": None}
        def stable_candidates(data, max_features=2, max_candidates=300, allow_ratio=True):
            result = real_discover(data, max_features, max_candidates, allow_ratio)
            calls.append(max_features)
            if len(calls) == 1:
                first_result["value"] = result
            else:
                result["survivors"] = first_result["value"].get("survivors", [])
                result["ranked_candidates"] = first_result["value"].get("ranked_candidates", [])
                result["search_complete"] = True
                result["search_truncated"] = False
            return result
        with tempfile.TemporaryDirectory() as temp:
            with patch("adgi.autonomous_discovery.discover_adaptive_representation", side_effect=stable_candidates):
                report = run_discovery_mission(mission, state_path=Path(temp) / "state.json")
        diagnosis = report["rounds"][1]["research_diagnosis"]
        self.assertEqual(diagnosis["classification"], "feedback_added_but_no_candidate_change")
        self.assertFalse(diagnosis["candidate_set_changed"])
        self.assertEqual(report["rounds"][1]["next_round_strategy"]["trigger"],
                         "feedback_added_but_no_candidate_change")
        self.assertEqual(report["rounds"][1]["next_round_strategy"]["action"],
                         "expand_representation_grammar")
        self.assertEqual(calls, [1, 1, 2])

    def test_repeatedly_ineffective_strategy_changes_next_mission_policy(self):
        from unittest.mock import patch
        from adgi.adaptive_representation import discover_adaptive_representation as real_discover
        from adgi.cognition import CognitiveStateStore

        mission = sample_mission()
        mission.update({"mission_id": "strategy_policy_replacement", "max_features": 1,
                        "max_features_ceiling": 3, "max_candidates": 10,
                        "max_candidates_ceiling": 80})
        with tempfile.TemporaryDirectory() as temp:
            state_path = Path(temp) / "state.json"
            seed = CognitiveStateStore(state_path)
            for mission_id in ("prior-A", "prior-B"):
                seed.record_strategy_experience(
                    mission_id=mission_id, trigger="search_incomplete",
                    action="increase_candidate_budget",
                    context={"max_features": 1, "max_candidates": 10, "allow_ratio": True},
                    outcome="ineffective", assessment={"assessment_version": 2})
            calls = []
            def force_first_round_incomplete(data, max_features=2, max_candidates=300, allow_ratio=True):
                result = real_discover(data, max_features, max_candidates, allow_ratio)
                calls.append((max_features, max_candidates))
                if len(calls) == 1:
                    result["search_complete"] = False
                    result["search_truncated"] = True
                return result
            with patch("adgi.autonomous_discovery.discover_adaptive_representation",
                       side_effect=force_first_round_incomplete):
                report = run_discovery_mission(mission, state_path=state_path)
            change = report["rounds"][0]["next_round_strategy"]
            self.assertEqual(change["action"], "increase_candidate_budget_and_grammar")
            self.assertEqual(change["selection_basis"],
                             "repeated_negative_signal_across_independent_missions")
            self.assertEqual(report["rounds"][1]["strategy_used"]["max_features"], 2)
            self.assertEqual(report["rounds"][1]["strategy_used"]["max_candidates"], 20)

    def test_strategy_effectiveness_uses_search_completion_not_candidate_change_alone(self):
        from unittest.mock import patch
        from adgi.adaptive_representation import discover_adaptive_representation as real_discover
        from adgi.cognition import CognitiveStateStore

        mission = sample_mission()
        mission["mission_id"] = "strategy_completion_progress"
        calls = []
        def incomplete_then_complete(data, max_features=2, max_candidates=300, allow_ratio=True):
            result = real_discover(data, max_features, max_candidates, allow_ratio)
            calls.append(result)
            if len(calls) == 1:
                result["search_complete"] = False
                result["search_truncated"] = True
            else:
                result["search_complete"] = True
                result["search_truncated"] = False
                result["survivors"] = calls[0].get("survivors", [])
                result["ranked_candidates"] = calls[0].get("ranked_candidates", [])
            return result
        with tempfile.TemporaryDirectory() as temp:
            state_path = Path(temp) / "state.json"
            with patch("adgi.autonomous_discovery.discover_adaptive_representation",
                       side_effect=incomplete_then_complete):
                run_discovery_mission(mission, state_path=state_path)
            ledger = CognitiveStateStore(state_path).snapshot()["strategy_experiences"]
        self.assertEqual(len(ledger), 1)
        self.assertEqual(ledger[0]["outcome"], "effective")
        self.assertEqual(ledger[0]["assessment"]["effectiveness_basis"], "search_completion_improved")
        self.assertFalse(ledger[0]["assessment"]["holdout_used_for_assessment"])

    def test_adaptive_strategy_can_be_disabled(self):
        mission = sample_mission()
        mission["mission_id"] = "adaptive_strategy_disabled"
        mission["adaptive_strategy"] = False
        with tempfile.TemporaryDirectory() as temp:
            report = run_discovery_mission(mission, state_path=Path(temp) / "state.json")
        self.assertFalse(report["adaptive_strategy"]["enabled"])
        self.assertTrue(all(item["action"] == "keep_strategy"
                            for item in report["adaptive_strategy"]["history"]))

    def test_incomplete_search_never_claims_no_surviving_hypothesis(self):
        mission = sample_mission()
        mission["feedback_batches"] = []
        mission["max_candidates"] = 1
        with tempfile.TemporaryDirectory() as temp:
            report = run_discovery_mission(
                mission, state_path=Path(temp) / "state.json"
            )
            saved = json.loads((Path(temp) / "state.json").read_text(encoding="utf-8"))
        self.assertFalse(report["search_complete"])
        self.assertEqual(report["status"], "search_incomplete")
        self.assertEqual(report["rounds"][0]["claim_status"], "unknown")
        self.assertTrue(all(c["status"] == "unknown" for c in saved["claims"].values()))

    def test_holdout_ids_never_promoted_to_training(self):
        mission = sample_mission()
        with tempfile.TemporaryDirectory() as temp:
            report = run_discovery_mission(mission, state_path=Path(temp) / 'state.json')
        for item in report['rounds']:
            self.assertNotIn('o4', item['training_observation_ids'])
            self.assertNotIn('o5', item['training_observation_ids'])

    def test_two_survivors_generate_maximum_spread_probe(self):
        survivors = [
            {'coefficients': {'x': 0, 'z': 0, '(x+z)^2': 1, '1': 0}, 'generated_features': ['(x+z)^2']},
            {'coefficients': {'x': 0, 'z': 0, '(x-z)^2': 1, '1': 0}, 'generated_features': ['(x-z)^2']},
        ]
        result = _design_probe(['x', 'z'], survivors,
                               [{'x': 1, 'z': 1}, {'x': 2, 'z': 0}], True)
        self.assertEqual(result['status'], 'probe_proposed')
        self.assertEqual(result['proposal']['state'], {'x': '1', 'z': '1'})
        self.assertEqual(result['proposal']['prediction_spread'], '4')

    def test_probe_design_never_recommends_an_already_observed_training_state(self):
        survivors = [
            {'coefficients': {'x': 0, 'z': 0, '(x+z)^2': 1, '1': 0}, 'generated_features': ['(x+z)^2']},
            {'coefficients': {'x': 0, 'z': 0, '(x-z)^2': 1, '1': 0}, 'generated_features': ['(x-z)^2']},
        ]
        result = _design_probe(
            ['x', 'z'], survivors,
            [{'x': 1, 'z': 1}, {'x': 2, 'z': 1}], True,
            training_states=[{'x': 1, 'z': 1}],
        )
        self.assertEqual(result['status'], 'probe_proposed')
        self.assertEqual(result['proposal']['state'], {'x': '2', 'z': '1'})
        self.assertEqual(result['skipped_observed_probe_count'], 1)

    def test_probe_design_accepts_fraction_training_states(self):
        survivors = [
            {'coefficients': {'x': 0, 'z': 0, '(x+z)^2': 1, '1': 0}, 'generated_features': ['(x+z)^2']},
            {'coefficients': {'x': 0, 'z': 0, '(x-z)^2': 1, '1': 0}, 'generated_features': ['(x-z)^2']},
        ]
        result = _design_probe(
            ['x', 'z'], survivors,
            [{'x': 1, 'z': 1}, {'x': 2, 'z': 1}], True,
            training_states=[{'x': Fraction(1), 'z': Fraction(1)}],
        )
        self.assertEqual(result['status'], 'probe_proposed')
        self.assertEqual(result['proposal']['state'], {'x': '2', 'z': '1'})

    def test_probe_design_ignores_undefined_unused_ratio_feature(self):
        survivors = [
            {'coefficients': {'x': 0, 'z': 0, '(x+z)^2': 1, '1': 0}, 'generated_features': ['(x+z)^2']},
            {'coefficients': {'x': 1, 'z': 0, '1': 0}, 'generated_features': []},
        ]
        result = _design_probe(['x', 'z'], survivors, [{'x': 2, 'z': 0}], True)
        self.assertEqual(result['status'], 'probe_proposed')
        self.assertEqual(result['proposal']['prediction_spread'], '2')

    def test_probe_design_stops_when_every_probe_state_was_already_observed(self):
        survivors = [
            {'coefficients': {'x': 0, 'z': 0, '(x+z)^2': 1, '1': 0}, 'generated_features': ['(x+z)^2']},
            {'coefficients': {'x': 0, 'z': 0, '(x-z)^2': 1, '1': 0}, 'generated_features': ['(x-z)^2']},
        ]
        result = _design_probe(
            ['x', 'z'], survivors, [{'x': 1, 'z': 1}], True,
            training_states=[{'x': 1, 'z': 1}],
        )
        self.assertEqual(result['status'], 'no_discriminating_probe')
        self.assertIsNone(result['proposal'])
        self.assertEqual(result['skipped_observed_probe_count'], 1)
        self.assertIn("already been observed", result['reason'])

    def test_one_survivor_does_not_invent_disagreement(self):
        survivor = [{'coefficients': {'x': 0, '(x+z)^2': 1, '1': 0}, 'generated_features': ['(x+z)^2']}]
        result = _design_probe(['x', 'z'], survivor, [{'x': 1, 'z': 1}], True)
        self.assertEqual(result['status'], 'no_competing_hypotheses')
        self.assertIsNone(result['proposal'])

    def test_probe_states_must_match_declared_variables(self):
        with self.assertRaises(DiscoveryMissionError):
            _normalize_probe_states(['x', 'z'], [{'x': 1}])

    def test_duplicate_probe_states_are_deduplicated(self):
        result = _normalize_probe_states(['x'], [{'x': 1}, {'x': '1'}, {'x': 2}])
        self.assertEqual(len(result), 2)

    def test_feedback_duplicate_id_rejected(self):
        mission = sample_mission()
        mission['feedback_batches'][0][0]['id'] = 'o4'
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(DiscoveryMissionError):
                run_discovery_mission(mission, state_path=Path(temp) / 'state.json')

    def test_feedback_requires_source_and_full_state(self):
        mission = sample_mission()
        mission['feedback_batches'][0][0].pop('source')
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(DiscoveryMissionError):
                run_discovery_mission(mission, state_path=Path(temp) / 'state.json')

    def test_feedback_does_not_change_holdout_partition(self):
        mission = sample_mission()
        mission['feedback_batches'][0][0]['state'] = {'x': 8, 'z': 1}
        with tempfile.TemporaryDirectory() as temp:
            report = run_discovery_mission(mission, state_path=Path(temp) / 'state.json')
        self.assertEqual(report['holdout_ids_immutable'], ['o4', 'o5'])
        self.assertEqual(report['rounds'][-1]['holdout_observation_ids'], ['o4', 'o5'])

    def test_runtime_failure_rolls_back_all_mission_ledger_writes(self):
        from unittest.mock import patch
        from adgi.adaptive_representation import discover_adaptive_representation

        mission = sample_mission()
        mission["mission_id"] = "alpha40_runtime_rollback"
        original = discover_adaptive_representation
        calls = {"count": 0}

        def fail_on_second_round(*args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                return original(*args, **kwargs)
            raise RuntimeError("simulated second-round failure")

        with tempfile.TemporaryDirectory() as temp:
            state_path = Path(temp) / "state.json"
            from adgi.cognition import CognitiveStateStore
            seed = CognitiveStateStore(state_path)
            seed.add_evidence("unrelated:seed", "pre-existing durable knowledge",
                              "archive-A", "archive-A")
            before = state_path.read_bytes()
            with patch("adgi.autonomous_discovery.discover_adaptive_representation",
                       side_effect=fail_on_second_round):
                with self.assertRaises(RuntimeError):
                    run_discovery_mission(mission, state_path=state_path)
            self.assertEqual(state_path.read_bytes(), before)

    def test_mission_scope_filters_prior_knowledge_before_reporting(self):
        from adgi.cognition import CognitiveStateStore

        mission = sample_mission()
        mission["mission_id"] = "alpha40_scope_target"
        mission["knowledge_query"] = "pressure drift"
        mission["knowledge_target_scope"] = {"machine": "M2"}
        with tempfile.TemporaryDirectory() as temp:
            state_path = Path(temp) / "state.json"
            store = CognitiveStateStore(state_path)
            store.add_evidence("prior:scope:ev", "pressure drift under load", "sensor-A", "group-A")
            store.add_claim("prior:scope:claim", "pressure drift rises under load",
                            ["prior:scope:ev"], scope={"machine": "M1"})
            store.set_claim_status("prior:scope:claim", "conditional", "only tested on M1")
            report = run_discovery_mission(mission, state_path=state_path)
        self.assertEqual(report["prior_knowledge"]["returned_count"], 0)
        self.assertEqual(report["prior_knowledge"]["excluded_claim_counts"]["scope_mismatch"], 1)
        self.assertEqual(report["knowledge_target_scope"], {"machine": "M2"})

    def test_new_mission_retrieves_prior_knowledge_with_transfer_caveats(self):
        from adgi.cognition import CognitiveStateStore

        mission = sample_mission()
        mission["mission_id"] = "alpha40_transfer_target"
        mission["knowledge_query"] = "pressure drift high load"
        with tempfile.TemporaryDirectory() as temp:
            state_path = Path(temp) / "state.json"
            store = CognitiveStateStore(state_path)
            store.add_evidence("prior:ev1", "sensor reports pressure drift at high load",
                               "sensor-A", "sensor-A")
            store.add_claim("prior:claim1", "pressure drift increases under high load",
                            ["prior:ev1"])
            store.set_claim_status("prior:claim1", "conditional",
                                   "conditional on the original operating range")
            report = run_discovery_mission(mission, state_path=state_path)
        self.assertEqual(report["prior_knowledge"]["returned_count"], 1)
        self.assertEqual(report["prior_knowledge"]["results"][0]["claim_id"], "prior:claim1")
        self.assertFalse(report["prior_knowledge_used_for_candidate_generation"])
        self.assertIn("revalidate", report["prior_knowledge"]["results"][0]["reuse_rule"])

    def test_reusing_mission_id_cannot_silently_keep_stale_evidence(self):
        mission = sample_mission()
        with tempfile.TemporaryDirectory() as temp:
            state_path = Path(temp) / "state.json"
            run_discovery_mission(mission, state_path=state_path)
            before = json.loads(state_path.read_text(encoding="utf-8"))
            changed = sample_mission()
            changed["dataset"]["observations"][0]["value"] = "999999"
            with self.assertRaises(DiscoveryMissionError):
                run_discovery_mission(changed, state_path=state_path)
            after = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(after, before)

    def test_all_feedback_batches_are_validated_before_cognitive_state_writes(self):
        mission = sample_mission()
        mission["feedback_batches"] = [
            [{"id": "valid_external", "state": {"x": 3, "z": 1}, "value": 10,
              "source": "supplied test measurement"}],
            [{"id": "invalid_external", "state": {"x": 4}, "value": 11,
              "source": "malformed test measurement"}],
        ]
        with tempfile.TemporaryDirectory() as temp:
            state_path = Path(temp) / "state.json"
            with self.assertRaises(DiscoveryMissionError):
                run_discovery_mission(mission, state_path=state_path)
            self.assertFalse(state_path.exists())

    def test_too_many_feedback_rounds_rejected(self):
        mission = sample_mission()
        mission['feedback_batches'] = [[] for _ in range(21)]
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(DiscoveryMissionError):
                run_discovery_mission(mission, state_path=Path(temp) / 'state.json')

    def test_ledger_keeps_claims_conditional(self):
        with tempfile.TemporaryDirectory() as temp:
            state = Path(temp) / 'state.json'
            run_discovery_mission(sample_mission(), state_path=state)
            saved = json.loads(state.read_text(encoding='utf-8'))
        self.assertTrue(saved['claims'])
        self.assertTrue(all(c['status'] in {'conditional', 'unknown'} for c in saved['claims'].values()))


if __name__ == '__main__':
    unittest.main()
