import json
import tempfile
import unittest
from pathlib import Path

from adgi.runtime import RuntimeErrorADGI, run_workflow, _HANDLERS

ROOT = Path(__file__).resolve().parents[1]


def load_workflow():
    return json.loads((ROOT / 'examples/workflows/alpha39_integrated_workflow.json').read_text(encoding='utf-8'))


class IntegratedWorkflowContractTests(unittest.TestCase):
    def test_alpha39_and_alpha40_keep_verified_partial_search_opt_in_aligned(self):
        for filename in (
            "alpha39_integrated_workflow.json",
            "alpha40_full_workflow.json",
        ):
            with self.subTest(workflow=filename):
                workflow = json.loads(
                    (ROOT / "examples" / "workflows" / filename).read_text(encoding="utf-8")
                )
                planning_tasks = [
                    task for task in workflow["tasks"]
                    if task.get("type") == "finite_state_planning"
                ]
                self.assertTrue(planning_tasks, f"{filename} has no finite_state_planning task")
                for task in planning_tasks:
                    self.assertIs(task.get("accept_incomplete_search"), True)
                    self.assertEqual(
                        task.get("incomplete_search_acceptance_scope"),
                        "VERIFIED_PLAN_EXISTS",
                    )
                for task in workflow["tasks"]:
                    if task.get("accept_incomplete_search"):
                        self.assertEqual(task.get("type"), "finite_state_planning")
                        self.assertEqual(
                            task.get("incomplete_search_acceptance_scope"),
                            "VERIFIED_PLAN_EXISTS",
                        )


class UnifiedRuntimeTests(unittest.TestCase):
    def _integrated_workflow_report(self):
        with tempfile.TemporaryDirectory() as temp:
            return run_workflow(load_workflow(), state_path=Path(temp) / 'state.json', run_id='test-run')

    def test_integrated_workflow_task_one_status(self):
        self.assertEqual(self._integrated_workflow_report()['tasks'][0]['status'], 'succeeded')

    def test_integrated_workflow_task_one_explicitly_accepts_verified_partial_search(self):
        record = self._integrated_workflow_report()['tasks'][0]
        self.assertTrue(record['accepted_incomplete_search'])
        self.assertFalse(record['output']['search_complete'])
        self.assertEqual(record['output']['verified_count'], 1)

    def test_integrated_workflow_task_two_does_not_need_partial_dependency_override(self):
        record = self._integrated_workflow_report()['tasks'][1]
        self.assertEqual(record['accepted_partial_dependencies'], [])

    def test_integrated_workflow_task_two_status(self):
        self.assertEqual(self._integrated_workflow_report()['tasks'][1]['status'], 'succeeded')

    def test_integrated_workflow_task_three_status(self):
        self.assertEqual(self._integrated_workflow_report()['tasks'][2]['status'], 'succeeded')

    def test_integrated_workflow_task_four_status(self):
        self.assertEqual(self._integrated_workflow_report()['tasks'][3]['status'], 'succeeded')

    def test_integrated_workflow_task_summary(self):
        self.assertEqual(self._integrated_workflow_report()['summary'], {
            'task_count': 4, 'succeeded': 4, 'completed_with_negative_result': 0,
            'failed': 0, 'skipped': 0})

    def test_integrated_workflow_task_order(self):
        report = self._integrated_workflow_report()
        self.assertEqual([x['task_id'] for x in report['tasks']],
                         ['plan_water_jugs', 'discover_representation', 'compare_models', 'assess_transfer'])

    def test_integrated_workflow_cognitive_counts(self):
        self.assertEqual(self._integrated_workflow_report()['cognitive_state']['claim_status_counts']['conditional'], 4)
        self.assertEqual(self._integrated_workflow_report()['cognitive_state']['claim_status_counts']['unknown'], 0)

    def test_integrated_planner_returns_candidates(self):
        output = self._integrated_workflow_report()['tasks'][0]['output']
        self.assertGreater(output['candidate_count'], 0)

    def test_integrated_planner_verifies_all_candidates(self):
        output = self._integrated_workflow_report()['tasks'][0]['output']
        self.assertEqual(output['verified_count'], output['candidate_count'])

    def test_integrated_planner_search_is_explicitly_incomplete(self):
        output = self._integrated_workflow_report()['tasks'][0]['output']
        self.assertFalse(output['search_complete'])
        self.assertEqual(output['search_report']['status'], 'CANDIDATE_LIMIT_REACHED')
        self.assertEqual(output['status'], 'verified_candidates_found_incomplete_search')

    def test_integrated_workflow_planner_is_incomplete_but_verified(self):
        output = self._integrated_workflow_report()['tasks'][0]['output']
        self.assertFalse(output['search_complete'])
        self.assertEqual(output['candidate_validity'], 'INDEPENDENTLY_VERIFIED')

    def test_failed_task_isolated_and_dependents_skipped(self):
        workflow = {'schema_version': 1, 'tasks': [
            {'id': 'bad', 'type': 'adaptive_representation', 'input': {'dataset': {}}},
            {'id': 'blocked', 'type': 'model_competition', 'depends_on': ['bad'],
             'input': {'candidates': [{'id': 'm', 'coefficients': {'x': 1}}], 'probe_states': [{'x': 1}]}},
            {'id': 'independent', 'type': 'model_competition',
             'input': {'candidates': [{'id': 'm', 'coefficients': {'x': 1}}], 'probe_states': [{'x': 1}]}}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / 'state.json', run_id='failure-test')
        self.assertEqual(report['status'], 'partial')
        self.assertEqual([x['status'] for x in report['tasks']], ['failed', 'skipped', 'succeeded'])

    def test_any_top_level_incomplete_search_is_negative_by_default(self):
        from unittest.mock import patch
        workflow = {"schema_version": 1, "tasks": [
            {"id": "discover", "type": "test_search", "input": {}}
        ]}
        with tempfile.TemporaryDirectory() as temp, patch.dict(_HANDLERS, {
            "test_search": lambda _payload: {
                "status": "discovery_found",
                "search_complete": False,
                "candidate_count": 1,
            }
        }):
            report = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="incomplete-discovery")
        self.assertEqual(report["tasks"][0]["status"], "completed_with_negative_result")
        self.assertEqual(report["cognitive_state"]["claim_status_counts"]["unknown"], 1)

    def test_incomplete_search_is_negative_without_explicit_acceptance(self):
        workflow = load_workflow()
        workflow['tasks'][0].pop('accept_incomplete_search', None)
        workflow['tasks'][0].pop('incomplete_search_acceptance_scope', None)
        workflow['tasks'][1].pop('accept_partial_dependencies', None)
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / 'state.json', run_id='no-incomplete-opt-in')
        self.assertEqual(report['tasks'][0]['status'], 'completed_with_negative_result')
        self.assertFalse(report['tasks'][0]['accepted_incomplete_search'])
        self.assertEqual(report['tasks'][1]['status'], 'skipped')

    def test_partial_dependency_opt_in_remains_explicit_and_audited(self):
        workflow = load_workflow()
        workflow['tasks'][0].pop('accept_incomplete_search', None)
        workflow['tasks'][0].pop('incomplete_search_acceptance_scope', None)
        workflow['tasks'][1]['accept_partial_dependencies'] = True
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / 'state.json', run_id='partial-dependency-opt-in')
        self.assertEqual(report['tasks'][0]['status'], 'completed_with_negative_result')
        self.assertEqual(report['tasks'][1]['status'], 'succeeded')
        self.assertEqual(report['tasks'][1]['accepted_partial_dependencies'], ['plan_water_jugs'])

    def test_incomplete_search_acceptance_requires_existential_claim_scope(self):
        missing_scope = {"schema_version": 1, "tasks": [
            {"id": "plan", "type": "finite_state_planning", "accept_incomplete_search": True, "input": {}}
        ]}
        wrong_scope = {"schema_version": 1, "tasks": [
            {"id": "plan", "type": "finite_state_planning", "accept_incomplete_search": True,
             "incomplete_search_acceptance_scope": "OPTIMAL_PLAN", "input": {}}
        ]}
        orphan_scope = {"schema_version": 1, "tasks": [
            {"id": "plan", "type": "finite_state_planning",
             "incomplete_search_acceptance_scope": "VERIFIED_PLAN_EXISTS", "input": {}}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            for index, workflow in enumerate((missing_scope, wrong_scope, orphan_scope)):
                with self.assertRaises(RuntimeErrorADGI):
                    run_workflow(workflow, state_path=Path(temp) / f"scope-{index}.json")

    def test_accept_incomplete_search_requires_boolean_and_planning_task(self):
        bad_type = {'schema_version': 1, 'tasks': [
            {'id': 'plan', 'type': 'finite_state_planning', 'accept_incomplete_search': 'yes', 'input': {}}
        ]}
        wrong_task = {'schema_version': 1, 'tasks': [
            {'id': 'other', 'type': 'model_competition', 'accept_incomplete_search': True, 'input': {}}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(RuntimeErrorADGI):
                run_workflow(bad_type, state_path=Path(temp) / 'bad-type.json')
            with self.assertRaises(RuntimeErrorADGI):
                run_workflow(wrong_task, state_path=Path(temp) / 'wrong-task.json')

    def test_accept_partial_dependencies_requires_boolean(self):
        workflow = {'schema_version': 1, 'tasks': [
            {'id': 'first', 'type': 'model_competition', 'accept_partial_dependencies': 'yes', 'input': {}}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(RuntimeErrorADGI):
                run_workflow(workflow, state_path=Path(temp) / 'state.json')

    def test_successful_dependency_output_is_passed_to_downstream_handler(self):
        from unittest.mock import patch
        seen = {}
        def source(_payload):
            return {"status": "succeeded", "answer": 42}
        def sink(payload):
            seen.update(payload.get("dependency_results", {}))
            return {"status": "succeeded", "received": sorted(seen)}
        workflow = {"schema_version": 1, "tasks": [
            {"id": "source", "type": "test_source", "input": {}},
            {"id": "sink", "type": "test_sink", "depends_on": ["source"], "input": {}},
        ]}
        with tempfile.TemporaryDirectory() as temp, patch.dict(_HANDLERS, {
            "test_source": source, "test_sink": sink
        }):
            report = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="dependency-output")
        self.assertEqual(report["tasks"][1]["status"], "succeeded")
        self.assertEqual(seen["source"]["task_status"], "succeeded")
        self.assertFalse(seen["source"]["accepted_as_partial"])
        self.assertEqual(seen["source"]["output"]["answer"], 42)
        self.assertEqual(report["tasks"][1]["dependency_task_ids"], ["source"])

    def test_verified_partial_dependency_output_is_passed_only_with_opt_in(self):
        from unittest.mock import patch
        seen = {}
        def source(_payload):
            return {
                "status": "verified_candidates_found_incomplete_search",
                "candidate_validity": "INDEPENDENTLY_VERIFIED",
                "verified_count": 1,
                "search_complete": False,
                "candidate": {"operators": ["a", "b"]},
            }
        def sink(payload):
            seen.update(payload.get("dependency_results", {}))
            return {"status": "succeeded", "received": sorted(seen)}
        workflow = {"schema_version": 1, "tasks": [
            {"id": "source", "type": "test_source", "input": {}},
            {"id": "sink", "type": "test_sink", "depends_on": ["source"],
             "accept_partial_dependencies": True, "input": {}},
        ]}
        with tempfile.TemporaryDirectory() as temp, patch.dict(_HANDLERS, {
            "test_source": source, "test_sink": sink
        }):
            report = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="partial-dependency-output")
        self.assertEqual(report["tasks"][0]["status"], "completed_with_negative_result")
        self.assertEqual(report["tasks"][1]["status"], "succeeded")
        self.assertTrue(seen["source"]["accepted_as_partial"])
        self.assertEqual(seen["source"]["output"]["candidate"]["operators"], ["a", "b"])

    def test_accepted_partial_dependency_digest_is_recorded(self):
        from unittest.mock import patch
        def source(_payload):
            return {"status": "verified_candidates_found_incomplete_search",
                    "candidate_validity": "INDEPENDENTLY_VERIFIED", "verified_count": 1,
                    "search_complete": False, "candidate": {"plan": ["a"]}}
        def sink(payload):
            return {"status": "succeeded",
                    "seen": payload["dependency_results"]["source"]["output_sha256"]}
        workflow = {"schema_version": 1, "tasks": [
            {"id": "source", "type": "test_source", "input": {}},
            {"id": "sink", "type": "test_sink", "depends_on": ["source"],
             "accept_partial_dependencies": True, "input": {}}
        ]}
        with tempfile.TemporaryDirectory() as temp, patch.dict(_HANDLERS, {
            "test_source": source, "test_sink": sink
        }):
            report = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="partial-dependency-digest")
        record = report["tasks"][1]
        self.assertEqual(record["status"], "succeeded")
        self.assertEqual(record["dependency_task_ids"], ["source"])
        self.assertEqual(record["dependency_output_sha256"]["source"], record["output"]["seen"])
        self.assertEqual(record["accepted_partial_dependencies"], ["source"])
    def test_dependency_output_digest_is_recorded_and_handler_cannot_mutate_it(self):
        from unittest.mock import patch
        def source(_payload):
            return {"status": "succeeded", "answer": 42}
        def sink(payload):
            payload["dependency_results"]["source"]["output"]["answer"] = 99
            return {"status": "succeeded"}
        workflow = {"schema_version": 1, "tasks": [
            {"id": "source", "type": "test_source", "input": {}},
            {"id": "sink", "type": "test_sink", "depends_on": ["source"], "input": {}},
        ]}
        with tempfile.TemporaryDirectory() as temp, patch.dict(_HANDLERS, {
            "test_source": source, "test_sink": sink
        }):
            report = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="dependency-digest")
        self.assertEqual(report["tasks"][1]["status"], "failed")
        self.assertIn("mutated dependency_results", report["tasks"][1]["error"]["message"])

    def test_dependency_results_cannot_be_forged_in_task_input(self):
        workflow = {"schema_version": 1, "tasks": [
            {"id": "sink", "type": "model_competition",
             "input": {"dependency_results": {"fake": {"task_status": "succeeded"}}}}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(RuntimeErrorADGI):
                run_workflow(workflow, state_path=Path(temp) / "state.json")

    def test_dependency_must_reference_earlier_task(self):
        workflow = {'schema_version': 1, 'tasks': [
            {'id': 'first', 'type': 'model_competition', 'depends_on': ['later'], 'input': {}},
            {'id': 'later', 'type': 'model_competition', 'input': {}}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(RuntimeErrorADGI):
                run_workflow(workflow, state_path=Path(temp) / 'state.json')

    def test_duplicate_task_ids_rejected(self):
        workflow = {'schema_version': 1, 'tasks': [
            {'id': 'same', 'type': 'model_competition', 'input': {}},
            {'id': 'same', 'type': 'model_competition', 'input': {}}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(RuntimeErrorADGI):
                run_workflow(workflow, state_path=Path(temp) / 'state.json')


    def test_autonomous_discovery_mission_runs_inside_unified_runtime(self):
        mission = json.loads((ROOT / 'examples/missions/alpha40_closed_loop_discovery.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as temp:
            workflow = {'schema_version': 1, 'name': 'mission-runtime-integration', 'tasks': [
                {'id': 'discover', 'type': 'autonomous_discovery_mission',
                 'input': {'mission': mission, 'state_path': str(Path(temp) / 'mission_state.json')}}
            ]}
            report = run_workflow(workflow, state_path=Path(temp) / 'runtime_state.json', run_id='mission-runtime-test')
        self.assertEqual(report['status'], 'succeeded',
                         msg=f"mission report: {json.dumps(report, ensure_ascii=False, indent=2)}")
        self.assertEqual(report['summary']['succeeded'], 1)
        output = report['tasks'][0]['output']
        self.assertEqual(output['status'], 'awaiting_external_observation')
        self.assertEqual(output['round_count'], 2)

    def test_outputs_are_not_auto_validated(self):
        with tempfile.TemporaryDirectory() as temp:
            state = Path(temp) / 'state.json'
            run_workflow(load_workflow(), state_path=state, run_id='not-auto-validated')
            saved = json.loads(state.read_text(encoding='utf-8'))
            statuses = [c['status'] for c in saved['claims'].values()]
            self.assertEqual(statuses.count('conditional'), 4)
            self.assertEqual(statuses.count('unknown'), 0)
            self.assertNotIn('validated', statuses)


class FiniteDomainRuntimeIntegrationTests(unittest.TestCase):
    def test_finite_domain_reasoning_is_runtime_task(self):
        import tempfile
        from pathlib import Path
        from adgi.runtime import run_workflow
        workflow = {"schema_version": 1, "tasks": [{"id": "solve", "type": "finite_domain_reasoning", "input": {
            "problem": {"problem_id": "runtime_csp", "variables": {"x": [1,2,3], "y": [1,2,3]},
                        "constraints": [{"eq": [{"add": [{"var":"x"},{"var":"y"}]}, 4]},
                                        {"gt": [{"var":"x"},{"var":"y"}]}]}}}]}
        with tempfile.TemporaryDirectory() as d:
            result = run_workflow(workflow, state_path=Path(d)/"state.json", run_id="csp-test")
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["tasks"][0]["output"]["status"], "unique_solution")


class RuntimeSearchReportTests(unittest.TestCase):


    def test_autonomous_discovery_runtime_uses_three_way_sealed_protocol(self):
        import tempfile
        from pathlib import Path
        from adgi.runtime import _run_discovery_mission
        mission = {
            "schema_version": 1,
            "mission_id": "runtime_three_way_mission",
            "dataset": {
                "variables": ["x", "z"],
                "observations": [
                    {"id": f"o{i}", "state": {"x": x, "z": z}, "value": (x + z) ** 2, "source": "synthetic"}
                    for i, (x, z) in enumerate([(0, 1), (1, 2), (2, 1), (3, 2), (4, 1), (5, 2)])
                ],
                "train_ids": ["o0", "o1", "o2", "o3"],
                "validation_ids": ["o4"],
                "sealed_test_ids": ["o5"],
            },
            "probe_states": [{"x": 7, "z": 2}, {"x": 8, "z": 1}],
            "feedback_batches": [],
            "code_commit": "f" * 40,
        }
        with tempfile.TemporaryDirectory() as temp:
            mission["freeze_path"] = str(Path(temp) / "freeze.json")
            mission["unseal_path"] = str(Path(temp) / "unseal.json")
            result = _run_discovery_mission({"mission": mission, "state_path": str(Path(temp) / "state.json")})
        self.assertEqual(result["sealed_test_evaluation"]["role"], "SEALED_TEST")
        self.assertFalse(result["sealed_test_evaluation"]["used_for_candidate_selection"])

    def test_adaptive_representation_runtime_uses_three_way_sealed_protocol(self):
        import tempfile
        from pathlib import Path
        from adgi.runtime import _run_representation
        data = {
            "variables": ["x", "z"],
            "observations": [
                {"id": f"o{i}", "state": {"x": x, "z": z}, "value": (x + z) ** 2, "source": "synthetic"}
                for i, (x, z) in enumerate([(0, 1), (1, 2), (2, 1), (3, 2), (4, 1), (5, 2)])
            ],
            "train_ids": ["o0", "o1", "o2", "o3"],
            "validation_ids": ["o4"],
            "sealed_test_ids": ["o5"],
        }
        with tempfile.TemporaryDirectory() as temp:
            result = _run_representation({
                "dataset": data, "freeze_path": str(Path(temp) / "freeze.json"),
                "unseal_path": str(Path(temp) / "unseal.json"), "code_commit": "d" * 40,
                "max_features": 1, "max_candidates": 100,
            })
        self.assertEqual(result["sealed_test_evaluation"]["role"], "SEALED_TEST")
        self.assertFalse(result["sealed_test_evaluation"]["used_for_candidate_selection"])

    def test_adaptive_representation_runtime_rejects_partial_three_way_split(self):
        from adgi.runtime import _run_representation
        with self.assertRaises(RuntimeErrorADGI):
            _run_representation({"dataset": {
                "variables": ["x"], "observations": [], "train_ids": ["a"]
            }})

    def test_exact_discovery_runtime_uses_three_way_sealed_protocol(self):
        import tempfile
        from pathlib import Path
        from adgi.runtime import _run_exact_symbolic_discovery
        data = {
            "variables": ["x"],
            "observations": [
                {"id": "tr1", "state": {"x": "0"}, "value": "1", "source": "train"},
                {"id": "tr2", "state": {"x": "1"}, "value": "3", "source": "train"},
                {"id": "tr3", "state": {"x": "2"}, "value": "5", "source": "train"},
                {"id": "va1", "state": {"x": "3"}, "value": "7", "source": "validation"},
                {"id": "se1", "state": {"x": "4"}, "value": "9", "source": "sealed"},
            ],
            "train_ids": ["tr1", "tr2", "tr3"],
            "validation_ids": ["va1"],
            "sealed_test_ids": ["se1"],
        }
        with tempfile.TemporaryDirectory() as temp:
            result = _run_exact_symbolic_discovery({
                "dataset": data, "freeze_path": str(Path(temp) / "freeze.json"),
                "unseal_path": str(Path(temp) / "unseal.json"), "code_commit": "dddddddddddddddddddddddddddddddddddddddd",
                "max_features": 1, "max_candidates": 50, "max_depth": 1,
            })
        self.assertEqual(result["status"], "sealed_test_passed")
        self.assertEqual(result["sealed_test_evaluation"]["role"], "SEALED_TEST")
        self.assertFalse(result["sealed_test_evaluation"]["used_for_candidate_selection"])

    def test_planning_runtime_preserves_incomplete_search_and_verification(self):
        from adgi.runtime import _run_planning
        problem = {
            "problem_id": "runtime-search-report",
            "title": "Two alternative plans",
            "state_schema": {"mode": {"type": "int"}, "goal": {"type": "bool"}},
            "initial_state": {"mode": 0, "goal": False},
            "goal": {"eq": [{"var": "goal"}, True]},
            "search": {"max_depth": 3, "max_nodes": 100, "strategy": "breadth_first"},
            "operators": [
                {"name": "route_a", "precondition": {"eq": [{"var": "mode"}, 0]},
                 "effects": [{"var": "mode", "value": 1}]},
                {"name": "route_b", "precondition": {"eq": [{"var": "mode"}, 0]},
                 "effects": [{"var": "mode", "value": 2}]},
                {"name": "finish_a", "precondition": {"eq": [{"var": "mode"}, 1]},
                 "effects": [{"var": "goal", "value": True}]},
                {"name": "finish_b", "precondition": {"eq": [{"var": "mode"}, 2]},
                 "effects": [{"var": "goal", "value": True}]}
            ]
        }
        result = _run_planning({"problem": problem, "candidate_limit": 1})
        self.assertEqual(result["status"], "verified_candidates_found_incomplete_search")
        self.assertFalse(result["search_complete"])
        self.assertEqual(result["search_report"]["status"], "CANDIDATE_LIMIT_REACHED")
        self.assertEqual(result["candidate_validity"], "INDEPENDENTLY_VERIFIED")
        self.assertEqual(result["verified_count"], 1)

    def test_incomplete_search_is_negative_and_blocks_dependents(self):
        import tempfile
        from pathlib import Path
        from adgi.runtime import run_workflow
        problem = {
            "problem_id": "runtime-search-dependency",
            "title": "Incomplete plan search",
            "state_schema": {"mode": {"type": "int"}, "goal": {"type": "bool"}},
            "initial_state": {"mode": 0, "goal": False},
            "goal": {"eq": [{"var": "goal"}, True]},
            "search": {"max_depth": 3, "max_nodes": 100, "strategy": "breadth_first"},
            "operators": [
                {"name": "route_a", "precondition": {"eq": [{"var": "mode"}, 0]},
                 "effects": [{"var": "mode", "value": 1}]},
                {"name": "route_b", "precondition": {"eq": [{"var": "mode"}, 0]},
                 "effects": [{"var": "mode", "value": 2}]},
                {"name": "finish_a", "precondition": {"eq": [{"var": "mode"}, 1]},
                 "effects": [{"var": "goal", "value": True}]},
                {"name": "finish_b", "precondition": {"eq": [{"var": "mode"}, 2]},
                 "effects": [{"var": "goal", "value": True}]}
            ]
        }
        workflow = {"schema_version": 1, "tasks": [
            {"id": "plan", "type": "finite_state_planning",
             "input": {"problem": problem, "candidate_limit": 1}},
            {"id": "downstream", "type": "model_competition", "depends_on": ["plan"], "input": {}}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="incomplete-search-dependency")
        self.assertEqual(report["tasks"][0]["status"], "completed_with_negative_result")
        self.assertEqual(report["tasks"][0]["output"]["search_report"]["status"], "CANDIDATE_LIMIT_REACHED")
        self.assertEqual(report["tasks"][1]["status"], "skipped")
        self.assertEqual(report["summary"]["completed_with_negative_result"], 1)
        self.assertEqual(report["summary"]["skipped"], 1)

    def test_planning_runtime_preserves_resource_limit_without_candidate(self):
        from adgi.runtime import _run_planning
        problem = {
            "problem_id": "runtime-search-budget",
            "title": "Budget exhausted before a candidate",
            "state_schema": {"x": {"type": "int"}, "goal": {"type": "bool"}},
            "initial_state": {"x": 0, "goal": False},
            "goal": {"eq": [{"var": "goal"}, True]},
            "search": {"max_depth": 5, "max_nodes": 1, "strategy": "breadth_first"},
            "operators": [{"name": "advance", "precondition": {"eq": [{"var": "goal"}, False]},
                           "effects": [{"var": "x", "value": {"add": [{"var": "x"}, 1]}}]}]
        }
        result = _run_planning({"problem": problem, "candidate_limit": 3})
        self.assertEqual(result["status"], "search_incomplete_no_candidate")
        self.assertFalse(result["search_complete"])
        self.assertEqual(result["search_report"]["status"], "RESOURCE_LIMIT")
        self.assertEqual(result["candidate_validity"], "NOT_APPLICABLE")


class IntegratedWorkflowContractTests(unittest.TestCase):
    def test_partial_search_opt_in_is_present_in_all_integrated_examples(self):
        # These demonstrations intentionally accept a verified witness from a
        # bounded, incomplete planning search so their downstream tasks can run.
        # Keep every integrated example aligned when the opt-in contract changes.
        examples = (
            "alpha39_integrated_workflow.json",
            "alpha40_full_workflow.json",
        )
        for filename in examples:
            with self.subTest(workflow=filename):
                workflow = json.loads(
                    (ROOT / "examples" / "workflows" / filename).read_text(encoding="utf-8")
                )
                planning_tasks = [
                    task for task in workflow["tasks"]
                    if task.get("type") == "finite_state_planning"
                ]
                self.assertTrue(planning_tasks, f"{filename} has no finite_state_planning task")
                for task in planning_tasks:
                    self.assertIs(
                        task.get("accept_incomplete_search"), True,
                        f"{filename}:{task.get('id')} must explicitly accept verified partial search",
                    )
                    self.assertEqual(
                        task.get("incomplete_search_acceptance_scope"),
                        "VERIFIED_PLAN_EXISTS",
                        f"{filename}:{task.get('id')} must use the existential claim scope",
                    )
                for task in workflow["tasks"]:
                    if task.get("accept_incomplete_search"):
                        self.assertEqual(task.get("type"), "finite_state_planning")
                        self.assertEqual(task.get("incomplete_search_acceptance_scope"),
                                         "VERIFIED_PLAN_EXISTS")


if __name__ == '__main__':
    unittest.main()


class NaturalLanguageRuntimeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        from adgi.induced_language_grounding import train_induced_language_model
        dataset = json.loads((ROOT / "examples/language_grounding_zh/annotated_seed.json").read_text(encoding="utf-8"))
        cls.model = train_induced_language_model(dataset)

    def test_runtime_accepts_raw_chinese_text_and_records_semantic_graph(self):
        workflow = {"schema_version": 1, "name": "raw-language-ingress", "tasks": [
            {"id": "interpret", "type": "raw_chinese_natural_language_ingress",
             "claim": "raw Chinese input was processed into a bounded semantic hypothesis",
             "input": {"text": "小吴买了报纸。", "language_model": self.model}}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="nl-runtime")
        task = report["tasks"][0]
        self.assertEqual(task["status"], "succeeded")
        self.assertEqual(task["output"]["interpretation_status"], "interpreted")
        self.assertEqual(task["output"]["interpretation"]["semantic_graphs"][0]["kind"], "event_proposition")
        self.assertFalse(task["output"]["state_mutated"])
        self.assertEqual(report["cognitive_state"]["claim_status_counts"]["conditional"], 1)

    def test_runtime_records_unknown_abstention_without_claiming_understanding(self):
        workflow = {"schema_version": 1, "name": "raw-language-abstention", "tasks": [
            {"id": "interpret", "type": "raw_chinese_natural_language_ingress",
             "claim": "raw Chinese input was processed and unsupported input was safely rejected",
             "input": {"text": "完全未训练过的结构表达。", "language_model": self.model}}
        ]}
        with tempfile.TemporaryDirectory() as temp:
            report = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="nl-runtime-unknown")
        task = report["tasks"][0]
        self.assertEqual(task["status"], "succeeded")
        self.assertEqual(task["output"]["interpretation_status"], "unknown")
        self.assertEqual(task["output"]["interpretation"]["semantic_graphs"], [])
        self.assertEqual(task["output"]["epistemic_status"], "semantic_hypothesis_not_fact")
