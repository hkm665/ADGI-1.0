"""Integrated ADGI validation matrix across distinct problem families.

This is a release-level smoke/acceptance suite, not a replacement for the
focused unit tests. Each case exercises a different system capability and
writes one consolidated report instead of creating per-feature test scripts.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import tempfile
from pathlib import Path
from typing import Any, Callable

from .adaptive_representation import discover_adaptive_representation
from .autonomous_discovery import run_discovery_mission
from .cognition import CognitiveStateStore
from .context_transfer import assess_context_transfer
from .dsl import load_problem
from .model_diagnostics import analyze_competitors
from .problem_engine import solve_problem
from .text_formulation import formulate_from_text
from .chinese_nl import formulate_chinese_problem
from .operator_programming import OperatorProgram
from .semantic_formation import evaluate_semantic_formation
from .relational_semantics import evaluate_relational_semantics
from .semantic_operators import evaluate_semantic_operators
from .semantic_composition import evaluate_binary_connective
from .semantic_scope import evaluate_semantic_scope
from .semantic_structure_discovery import discover_unparenthesized_structure
from .grammar_induction import induce_sequence_grammar
from .grounded_learning import learn_grounded_events, propose_discriminating_probe
from .causal_grounding import learn_interventional_grounding
from .nonlinear_expansion import expand_nonlinear
from .runtime import run_workflow
from .synthesis import generate_candidates_report
from .verifier import verify_plan
from .capability_registry import describe_capabilities
from .architecture_audit import audit_architecture
from .cognitive_controller import start_controller, controller_status
from .language_core import evaluate_language_core, interpret_language
from .unsupervised_chinese import train_raw_chinese, segment_raw_chinese
from .induced_language_grounding import train_induced_language_model, interpret_with_induced_model, annotation_learning_curve
from .induced_action_models import train_action_models, predict_action
from .nested_structure import train_nested_structure_model, parse_nested_structure, validate_tree_example
from .annotation_audit import audit_annotation_dataset
from .structural_grammar import induce_repair_grammar, evaluate_structural_generalization, parse_with_induced_grammar
from .abstract_patterns import (induce_abstract_patterns, evaluate_abstract_patterns,
                                parse_with_abstract_patterns, reconstruct_masked,
                                slot_capacity_curve, unify_slots)
from .component_patterns import (induce_component_patterns, evaluate_component_patterns)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _case(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        details = fn()
        return {"case": name, "status": "passed", "details": details}
    except Exception as exc:  # release report must preserve all failures
        return {"case": name, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def run_validation_suite(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    if not (root / "adgi").is_dir() or not (root / "examples").is_dir():
        raise ValueError("project_root must contain adgi/ and examples/")

    def planning(example: str, expected_steps: int | None = None):
        problem = load_problem(str(root / "examples" / example))
        search_report = generate_candidates_report(problem, limit=3)
        plans = list(search_report.candidates)
        verified = [verify_plan(problem, p) for p in plans]
        if not plans or not all(v.valid for v in verified):
            raise AssertionError("candidate plan failed independent replay verification")
        if expected_steps is not None and plans[0].steps != expected_steps:
            raise AssertionError(f"expected {expected_steps} steps, got {plans[0].steps}")
        return {"problem_id": problem.problem_id, "candidate_count": len(plans),
                "verified_count": sum(v.valid for v in verified),
                "best_plan_steps": plans[0].steps,
                "final_state": list(plans[0].states[-1].values),
                "search_report": search_report.to_dict(),
                "search_complete": search_report.search_complete,
                "optimality_proven_for_objective": search_report.optimality_status == "PROVEN_OPTIMAL_FOR_OBJECTIVE"}

    def nonlinear():
        base = root / "examples" / "discovery"
        result = expand_nonlinear(
            _load(base / "alpha35_nonlinear_dataset.json"),
            _load(base / "alpha35_training.json"),
            _load(base / "alpha35_holdout.json"),
            max_joint_edits=2,
            diagnostic_states=[{"x": "-2"}, {"x": "0"}, {"x": "3"}],
        )
        if result.get("status") != "nonlinear_feature_candidate_survives":
            raise AssertionError(f"nonlinear candidate did not survive: {result.get('status')}")
        return {"status": result["status"],
                "generated_feature_count": len(result["feature_generation"]["features"]),
                "survivor_count": len(result["survivors"]),
                "holdout_used_for_generation": result["feature_generation"]["holdout_used_for_feature_generation"]}

    def adaptive():
        data = _load(root / "examples" / "discovery" / "alpha38_composite_representation.json")
        result = discover_adaptive_representation(data, max_features=2, max_candidates=300)
        if result["status"] != "adaptive_representation_survives" or not result.get("search_complete", False):
            raise AssertionError(
                f"adaptive representation failed or search was incomplete: {result['status']}"
            )
        if not any("(x+z)^2" in c["generated_features"] for c in result["survivors"]):
            raise AssertionError("expected composite square representation was not recovered")
        return {"status": result["status"], "evaluated_candidates": result["evaluated_candidate_count"],
                "survivor_count": len(result["survivors"]),
                "holdout_policy": result["holdout_policy"]}

    def transfer():
        result = assess_context_transfer(_load(root / "examples" / "transfer_diagnosis_structure_change.json"))
        if result.get("status") not in {"rejected", "conditional", "structure_change_candidate", "parameter_shift_candidate", "insufficient_evidence", "conditional_structure_may_transfer_parameters_not_portable"}:
            raise AssertionError(f"unexpected transfer status: {result.get('status')}")
        return {"status": result.get("status"), "interpretation": result.get("interpretation", "")}

    def diagnostics():
        candidates = [
            {"id": "m1", "kind": "affine", "coefficients": {"x": "1"}, "constant": "0"},
            {"id": "m2", "kind": "affine", "coefficients": {"x": "2"}, "constant": "0"},
        ]
        result = analyze_competitors(candidates, [{"x": "0"}, {"x": "3"}])
        if result["truth_selection"] != "not_performed" or result["most_distinguishing_probe"] is None:
            raise AssertionError("competitor diagnostic failed to preserve uncertainty or find a discriminator")
        return {"candidate_count": result["candidate_count"],
                "probe_count": result["probe_count"],
                "most_distinguishing_probe": result["most_distinguishing_probe"],
                "truth_selection": result["truth_selection"]}

    def cognition():
        with tempfile.TemporaryDirectory(prefix="adgi_validation_") as temp:
            store = CognitiveStateStore(Path(temp) / "state.json")
            store.add_evidence("e1", "controlled validation evidence", "suite", "source-a")
            store.add_claim("c1", "base claim", ["e1"])
            store.set_claim_status("c1", "validated", "passed evidence gate")
            store.add_claim("c2", "dependent claim", ["e1"], ["c1"])
            store.set_claim_status("c2", "validated", "dependency validated")
            store.set_claim_status("c1", "conditional", "dependency evidence revised")
            status = store.data["claims"]["c2"]["status"]
            if status != "unknown":
                raise AssertionError("dependent claim was not invalidated")
            return {"revision": store.data["revision"], "dependent_claim_after_invalidation": status,
                    "event_count": len(store.data["events"])}

    def autonomous_discovery_mission():
        mission = _load(root / "examples" / "missions" / "alpha40_closed_loop_discovery.json")
        with tempfile.TemporaryDirectory(prefix="adgi_mission_") as temp:
            report = run_discovery_mission(mission, state_path=Path(temp) / "cognitive_state.json")
        if report["round_count"] != 2 or report["feedback_observation_count"] != 1:
            raise AssertionError("closed-loop mission did not complete discovery, feedback and reassessment rounds")
        if report["status"] != "awaiting_external_observation":
            raise AssertionError(f"expected next external observation request, got {report['status']}")
        if report["rounds"][-1]["probe_design"]["status"] != "probe_proposed":
            raise AssertionError("mission did not produce a discriminating next probe")
        if report["holdout_ids_immutable"] != report["rounds"][-1]["holdout_observation_ids"]:
            raise AssertionError("holdout partition changed during feedback assimilation")
        return {"status": report["status"], "round_count": report["round_count"],
                "survivor_count": report["rounds"][-1]["survivor_count"],
                "next_probe": report["rounds"][-1]["probe_design"]["proposal"],
                "probe_is_extrapolation": report["rounds"][-1]["probe_design"]["proposal"]["is_extrapolation"],
                "holdout_integrity": report["holdout_integrity"]}

    def unified_runtime():
        workflow = _load(root / "examples" / "workflows" / "alpha40_full_workflow.json")
        with tempfile.TemporaryDirectory(prefix="adgi_runtime_") as temp:
            for task in workflow["tasks"]:
                if task["type"] == "autonomous_discovery_mission":
                    task["input"]["state_path"] = str(Path(temp) / "mission_cognitive_state.json")
            report = run_workflow(workflow, state_path=Path(temp) / "cognitive_state.json",
                                  run_id="validation-runtime")
        if report["status"] != "succeeded" or report["summary"]["succeeded"] != 5:
            raise AssertionError(f"unified runtime workflow failed: {report['summary']}")
        if report["cognitive_state"]["claim_status_counts"]["conditional"] != 5:
            raise AssertionError("runtime outputs were not recorded as conditional claims")
        mission_output = report["tasks"][-1]["output"]
        return {"workflow_status": report["status"], "task_summary": report["summary"],
                "closed_loop_mission_status": mission_output["status"],
                "closed_loop_rounds": mission_output["round_count"],
                "cognitive_state": report["cognitive_state"],
                "claim_policy": report["assurance"]["claim_status_policy"]}

    def unified_core_discovery_entrypoint():
        workflow = _load(root / "examples" / "workflows" / "adgi_discovery_verify_holdout.json")
        with tempfile.TemporaryDirectory(prefix="adgi_core_discovery_") as temp:
            report = run_workflow(workflow, state_path=Path(temp) / "state.json",
                                  run_id="validation-core-discovery")
        if report["status"] != "succeeded":
            raise AssertionError(f"core discovery workflow failed: {report['status']}")
        output = report["tasks"][0]["output"]
        if output["status"] != "discovery_found":
            raise AssertionError(f"expected exact symbolic discovery, got {output['status']}")
        if output["provenance"]["holdout_ids"] != ["a5", "a6"]:
            raise AssertionError("predeclared holdout partition was not preserved")
        if not output["results"] or not all(item["holdout_pass"] for item in output["results"]):
            raise AssertionError("no discovered model passed the untouched holdout")
        return {"status": output["status"], "candidate_count": output["candidate_count"],
                "survivor_count": len(output["results"]),
                "training_ids": output["provenance"]["training_ids"],
                "holdout_ids": output["provenance"]["holdout_ids"],
                "pipeline_stages": [stage["stage"] for stage in output["pipeline"]]}

    def finite_domain_reasoning():
        spec = _load(root / "examples" / "problems" / "finite_domain_logic.json")
        result = solve_problem(spec)
        if result["status"] != "unique_solution" or not result["verified"]:
            raise AssertionError(f"finite-domain reasoning failed: {result['status']}")
        if result["solution_count"] != 1 or not result["proof_trace"]["search_space_exhausted"]:
            raise AssertionError("solver did not establish a unique result by exhaustive bounded search")
        return {"status": result["status"], "solution": result["solutions"][0],
                "assignments_tested": result["assignments_tested"], "replay_verified": result["verified"]}

    def text_problem_formulation():
        formulated = formulate_from_text({
            "problem_id": "text-two-equations",
            "domains": {"x": [0, 1, 2, 3, 4, 5], "y": [0, 1, 2, 3, 4, 5]},
            "text": "x+y=5；x-y=1",
        })
        result = solve_problem(formulated)
        if result["status"] != "unique_solution" or result["solutions"] != [{"x": 3, "y": 2}]:
            raise AssertionError(f"text formulation did not produce expected unique solution: {result['status']}")
        return {"status": result["status"], "solution": result["solutions"][0],
                "parser": formulated["formulation"]["parser"],
                "constraint_count": formulated["formulation"]["constraint_count"],
                "domain_was_explicit": True}

    def semantic_formation():
        data = _load(root / "examples" / "semantic_formation_seed.json")
        result = evaluate_semantic_formation(data)
        if result["status"] != "passed" or result["composition"]["accuracy"] != 1.0:
            raise AssertionError("opaque-token semantic grounding/compositional holdout failed")
        lexicon = result["learning"]["lexicon"]
        if any(item["status"] != "grounded" for item in lexicon.values()):
            raise AssertionError("seed vocabulary did not reach unambiguous grounded status")
        return {"status": result["status"], "token_count": len(lexicon),
                "compositional_holdout_accuracy": result["composition"]["accuracy"],
                "unknown_token_policy": "unknown_not_guessed",
                "scope": result["assurance"]}

    def relational_semantics():
        data = _load(root / "examples" / "relational_semantics_seed.json")
        result = evaluate_relational_semantics(data)
        if result["status"] != "passed" or result["holdout"]["accuracy"] != 1.0:
            raise AssertionError("relational grammar induction or held-out composition failed")
        if result["model"]["grammar"] != ["agent", "action", "patient"]:
            raise AssertionError(f"unexpected induced role order: {result['model']['grammar']}")
        return {"status": result["status"], "induced_role_order": result["model"]["grammar"],
                "opaque_vocabulary_size": len(result["model"]["lexicon"]),
                "holdout_accuracy": result["holdout"]["accuracy"],
                "role_reversal_checked": True, "scope": result["assurance"]}

    def semantic_operators():
        data = _load(root / "examples" / "semantic_operator_seed.json")
        result = evaluate_semantic_operators(data)
        if result["status"] != "passed" or result["holdout"]["accuracy"] != 1.0:
            raise AssertionError("contrastive semantic-operator induction failed")
        if result["model"]["operator"]["marker"] != "nu":
            raise AssertionError("unexpected induced operator marker")
        return {"status": result["status"], "induced_operator": result["model"]["operator"],
                "holdout_accuracy": result["holdout"]["accuracy"],
                "unknown_policy": "unknown_not_guessed", "scope": result["assurance"]}

    def semantic_composition():
        data = _load(root / "examples" / "semantic_composition_seed.json")
        result = evaluate_binary_connective(data)
        if result["status"] != "passed" or result["holdout"]["accuracy"] != 1.0:
            raise AssertionError("binary connective induction or transfer failed")
        table = {(x["left"], x["right"]): x["result"] for x in result["model"]["connective"]["truth_table"]}
        if table.get((True, False)) is not False or table.get((False, True)) is not True:
            raise AssertionError("connective directionality was not preserved")
        return {"status": result["status"], "induced_connective": result["model"]["connective"]["marker"],
                "truth_table": result["model"]["connective"]["truth_table"],
                "holdout_accuracy": result["holdout"]["accuracy"],
                "directionality_checked": True, "scope": result["assurance"]}

    def semantic_scope():
        data = _load(root / "examples" / "semantic_scope_seed.json")
        result = evaluate_semantic_scope(data)
        if result["status"] != "passed" or result["holdout"]["accuracy"] != 1.0:
            raise AssertionError("recursive semantic scope or nested holdout failed")
        if result["induced_markers"] != {"negation": "nu", "binary": "za"}:
            raise AssertionError("semantic operators were not reused from prior induction")
        return {"status": result["status"], "induced_markers": result["induced_markers"],
                "training_passed": result["training"]["passed"],
                "holdout_accuracy": result["holdout"]["accuracy"],
                "scope_distinction_checked": True, "assurance": result["assurance"]}

    def semantic_structure_discovery():
        data = _load(root / "examples" / "semantic_structure_discovery_seed.json")
        result = discover_unparenthesized_structure(data)
        if result["status"] != "passed" or result["holdout"]["accuracy"] != 1.0:
            raise AssertionError("unparenthesized structure discovery or holdout failed")
        ambiguous = result["holdout"]["cases"][1]["actual"]
        if ambiguous["status"] != "ambiguous_structure" or ambiguous["candidate_count"] < 2:
            raise AssertionError("insufficient evidence was not preserved as structural ambiguity")
        return {"status": result["status"], "training_uniquely_resolved": result["training"]["uniquely_resolved"],
                "holdout_accuracy": result["holdout"]["accuracy"], "ambiguity_preserved": True,
                "search_grammar": result["search"]["grammar"], "assurance": result["assurance"]}

    def grammar_induction():
        data = _load(root / "examples" / "grammar_induction_seed.json")
        result = induce_sequence_grammar(data)
        if result["status"] != "passed" or result["training"]["mdl_cost_after"] >= result["training"]["mdl_cost_before"]:
            raise AssertionError("MDL grammar induction did not reduce description cost")
        if result["holdout"]["covered_sequence_count"] < 1:
            raise AssertionError("learned chunks did not transfer to held-out sequences")
        return {"status": result["status"], "rules_learned": len(result["grammar"]["rules"]),
                "mdl_cost_before": result["training"]["mdl_cost_before"],
                "mdl_cost_after": result["training"]["mdl_cost_after"],
                "holdout_coverage": result["holdout"]["covered_sequence_count"],
                "assurance": result["assurance"]}

    def grounded_event_learning():
        data = _load(root / "examples" / "grounded_event_learning_seed.json")
        result = learn_grounded_events(data)
        if result["holdout"]["accuracy"] != 1.0:
            raise AssertionError("language-to-state effect prediction failed held-out combinations")
        if result["training"]["holdout_used_for_learning"]:
            raise AssertionError("holdout leaked into grounding model")
        models = [
            {"token_effects": {"luma": ["lamp:off->on"]}},
            {"token_effects": {"luma": ["lamp:off->off"]}},
        ]
        probe = propose_discriminating_probe(models, ["luma", "nori"])
        if probe["status"] != "probe_proposed" or probe["selected"]["utterance"] != "luma":
            raise AssertionError("active discriminating probe selection failed")
        return {"status": result["status"], "learned_token_count": result["training"]["model"]["token_count"],
                "holdout_accuracy": result["holdout"]["accuracy"], "holdout_isolation": True,
                "active_probe": probe["selected"], "assurance": result["limitations"]}

    def interventional_grounding():
        data = _load(root / "examples" / "causal" / "factorial_grounding_seed.json")
        result = learn_interventional_grounding(data)
        effects = {x["term"]: x["coefficient"]
                   for x in result["training"]["models"]["signal"]["effects"]}
        if abs(effects.get("luma", 0) - 2.0) > 1e-8 or abs(effects.get("nori", 0) - 3.0) > 1e-8:
            raise AssertionError("factorial main effects were not recovered")
        if abs(effects.get("luma × nori", 0) - 4.0) > 1e-8:
            raise AssertionError("pairwise interaction was not recovered")
        if result["holdout"]["outcomes"]["signal"]["rmse"] > 1e-8:
            raise AssertionError("interventional model did not generalize to held-out block")
        return {"status": result["status"], "tokens": result["tokens_as_factors"],
                "estimated_effects": result["training"]["models"]["signal"]["effects"],
                "holdout_rmse": result["holdout"]["outcomes"]["signal"]["rmse"],
                "causal_assumptions": result["causal_assumptions"]}

    def architecture_and_capability_integration():
        audit = audit_architecture(root)
        catalog = describe_capabilities()
        workflow = _load(root / "examples" / "workflows" / "alpha53_semantic_grounding_suite.json")
        with tempfile.TemporaryDirectory(prefix="adgi_alpha53_suite_") as temp:
            report = run_workflow(workflow, state_path=Path(temp) / "state.json",
                                  run_id="validation-alpha53-semantic-suite")
        if report["status"] != "succeeded" or report["summary"]["succeeded"] != 9:
            raise AssertionError(f"semantic grounding suite failed: {report['summary']}")
        if len(catalog) < 30:
            raise AssertionError(f"expected at least 30 registered task capabilities, got {len(catalog)}")
        if audit["unreachable_non_entrypoint_count"] != 0:
            raise AssertionError(f"unclassified module islands remain: {audit['unreachable_and_not_test_referenced']}")
        return {"module_count": audit["module_count"],
                "runtime_reachable_count": audit["runtime_reachable_count"],
                "unreachable_non_entrypoint_count": audit["unreachable_non_entrypoint_count"],
                "legacy_entrypoints": audit["legacy_entrypoint_modules"],
                "low_level_library_modules": audit["low_level_library_modules"],
                "registered_capability_count": len(catalog),
                "integrated_semantic_suite": report["summary"]}

    def resumable_evidence_gated_controller():
        mission = _load(root / "examples" / "missions" / "alpha40_closed_loop_discovery.json")
        mission.pop("feedback_batches", None)
        with tempfile.TemporaryDirectory(prefix="adgi_alpha54_controller_") as temp:
            state_path = Path(temp) / "controller.json"
            started = start_controller(mission, controller_path=state_path)
            status = controller_status(controller_path=state_path)
            saved = _load(state_path)
        if started["status"] != "no_discriminating_experiment":
            raise AssertionError("controller should stop rather than invent a probe when only one hypothesis survives")
        if status["status"] != started["status"]:
            raise AssertionError("persisted controller status differs from returned status")
        if saved["mission"].get("feedback_batches") != []:
            raise AssertionError("controller did not remove scripted feedback batches")
        if not saved["assurance"]["controller_never_generates_measurements"]:
            raise AssertionError("controller autonomy boundary missing")
        return {"status": started["status"], "round": started["round"],
                "hypothesis_count": started["hypothesis_count"],
                "external_observation_required": saved["assurance"]["external_observation_required"],
                "scripted_feedback_disabled": True}

    def chinese_natural_language_understanding():
        formulated = formulate_chinese_problem({
            "problem_id": "zh-two-equations", "domains": {"x": list(range(7)), "y": list(range(7))},
            "text": "求两个整数x和y，使得x加y等于五，并且x减y等于一"
        })
        result = solve_problem(formulated)
        if result["status"] != "unique_solution" or result["solutions"] != [{"x": 3, "y": 2}]:
            raise AssertionError("Chinese natural-language formulation failed")
        if formulated["understanding"]["status"] != "parsed_within_bounded_grammar":
            raise AssertionError("Chinese understanding scope marker missing")
        return {"status": result["status"], "solution": result["solutions"][0],
                "constraint_count": formulated["understanding"]["constraint_count"],
                "explicit_domains": True, "scope": "bounded Chinese mathematical/constraint grammar"}

    def programmable_composable_operators():
        program = OperatorProgram([
            {"name": "平方", "parameters": ["数值"], "expression": "数值 * 数值"},
            {"name": "平方和", "parameters": ["甲", "乙"], "expression": "平方(甲) + 平方(乙)"},
            {"name": "是否达标", "parameters": ["得分", "门槛"], "expression": "得分 >= 门槛"}
        ])
        value = program.execute("平方和", 3, 4)
        passed = program.execute("是否达标", value, 25)
        if value != 25 or not passed:
            raise AssertionError("user-defined operator composition failed")
        return {"operator_count": len(program.describe()), "composed_result": value,
                "boolean_operator_result": passed, "static_validation": True,
                "user_python_execution": False}

    def chinese_tax_business_vertical():
        from .personal_income_tax import run_chinese_tax_case
        suite = _load(root / "examples" / "personal_income_tax" / "annual_comprehensive_income_22_cases.json")
        checked = 0
        for case in suite["cases"]:
            report = run_chinese_tax_case(case["text"], tax_year=case["tax_year"], bonus_mode=case["bonus_mode"])
            result = report["calculation"]
            for key, expected in case["expected"].items():
                if result[key] != expected:
                    raise AssertionError(f"{case['id']} {key}: expected {expected}, got {result[key]}")
            checked += 1
        # Domain-specific fail-closed checks: ambiguous duplicate fields and unconfigured future bonus policy.
        from .personal_income_tax import compile_tax_chinese
        rejected = 0
        for statement, kwargs in [
            ("工资收入100000元，工资收入120000元", {}),
            ("年终奖30000元", {"tax_year": 2028, "bonus_mode": "separate"}),
        ]:
            try:
                compile_tax_chinese(statement, **kwargs)
            except ValueError:
                rejected += 1
        if rejected != 2:
            raise AssertionError("tax compiler did not fail closed on ambiguous or unconfigured policy inputs")
        workflow = {"schema_version": 1, "name": "alpha56-chinese-tax-runtime", "tasks": [
            {"id": "annual-tax", "type": "chinese_personal_income_tax_annual_settlement",
             "input": {"text": "居民个人，本年度累计金额：工资收入120000元，年终奖30000元。", "tax_year": 2026, "bonus_mode": "compare"}}
        ]}
        with tempfile.TemporaryDirectory(prefix="adgi_alpha56_tax_runtime_") as temp:
            runtime_report = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="alpha56-tax-runtime")
        if runtime_report["status"] != "succeeded" or runtime_report["summary"]["succeeded"] != 1:
            raise AssertionError("Chinese tax domain capability failed through unified runtime")
        runtime_output = runtime_report["tasks"][0]["output"]["calculation"]
        if runtime_output["status"] != "calculated_conditionally":
            raise AssertionError("runtime tax output status mismatch")
        return {"business_case_count": checked, "all_golden_cases_passed": True,
                "rejected_boundary_cases": rejected,
                "input_language": "Chinese domain-specific business statements",
                "output": "tax base, progressive tax, bonus-mode comparison, reduction, prepaid settlement and explanation",
                "policy_scope": "versioned PRC resident comprehensive-income annual calculation; not filing-ready",
                "unified_runtime_task": "chinese_personal_income_tax_annual_settlement",
                "unified_runtime_status": runtime_report["status"]}


    def compositional_language_core():
        corpus = _load(root / "examples" / "language_core_seed.json")
        report = evaluate_language_core(corpus)
        if report["status"] != "passed" or report["holdout"]["case_count"] != 20 or report["holdout"]["passed_count"] != 20:
            raise AssertionError(f"compositional language core holdout failed: {report.get('holdout')}")
        model = report["model"]
        proposition = interpret_language(model, "nu ka lom mi", mode="proposition")
        if proposition["status"] != "interpreted":
            raise AssertionError("integrated proposition interpretation failed")
        graph = proposition["semantic_graph"]
        polarity = next(n["polarity"] for n in graph["nodes"] if n["type"] == "proposition")
        if polarity is not False:
            raise AssertionError("negation was not represented in the unified semantic graph")
        if not model["provenance"].get("corpus_sha256"):
            raise AssertionError("model provenance fingerprint missing")
        workflow = {"schema_version": 1, "name": "alpha57-language-core", "tasks": [
            {"id": "language", "type": "compositional_language_core_training",
             "claim": "Train a bounded compositional language cognition model", "input": {"corpus": corpus}}
        ]}
        with tempfile.TemporaryDirectory(prefix="adgi_alpha57_language_core_") as temp:
            runtime = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="alpha57-language-core")
        if runtime["status"] != "succeeded":
            raise AssertionError("language core was not reachable through unified runtime")
        return {"model_id": model["model_id"], "components": model["components"],
                "holdout_cases": report["holdout"]["case_count"], "holdout_passed": report["holdout"]["passed_count"],
                "semantic_graph": "entity/predicate/proposition with role edges and polarity",
                "runtime_status": runtime["status"],
                "scope": "controlled tokenized corpus; not open-domain Chinese comprehension"}

    def unsupervised_chinese_lexical_learning():
        corpus = _load(root / "examples" / "chinese_raw" / "seed.json")
        model = train_raw_chinese(corpus)
        if model["status"] != "learned" or model["provenance"]["segmentation_supervision"]:
            raise AssertionError("raw Chinese learner did not train without segmentation labels")
        result = segment_raw_chinese("机器学习能够处理自然语言", model)
        if result["status"] != "segmented" or "".join(result["tokens"]) != "机器学习能够处理自然语言":
            raise AssertionError("raw Chinese segmentation failed to preserve input")
        workflow = {"schema_version": 1, "name": "alpha59-raw-chinese", "tasks": [
            {"id": "learn-and-segment", "type": "unsupervised_chinese_learning_and_segmentation",
             "input": {"corpus": corpus, "text": "机器学习能够处理自然语言"}}
        ]}
        with tempfile.TemporaryDirectory(prefix="adgi_alpha59_raw_zh_") as temp:
            runtime = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="alpha59-raw-zh")
        if runtime["status"] != "succeeded":
            raise AssertionError("raw Chinese learning was not callable through runtime")
        return {"candidate_vocabulary_size": len(model["vocabulary"]), "tokens": result["tokens"],
                "runtime_status": runtime["status"], "scope": "unsupervised lexical candidate discovery; not semantic comprehension"}

    def chinese_world_state_bridge():
        # The default runtime path now requires induced models; it never falls back to legacy regex frames.
        workflow = {"schema_version": 1, "name": "induced-world-state", "tasks": [
            {"id": "sentence-to-state", "type": "chinese_sentence_to_world_state",
             "input": {"text": "小红把书送给了小明", "state": {"facts": []},
                       "language_model": {"schema_version": 1, "weights": {}, "fingerprint": "validation-empty"},
                       "action_model": {"schema_version": 1, "schemas": {}, "action_clusters": []}}}
        ]}
        with tempfile.TemporaryDirectory(prefix="adgi_induced_world_state_") as temp:
            runtime = run_workflow(workflow, state_path=Path(temp) / "state.json", run_id="induced-world-state")
        output = runtime["tasks"][0]["output"]
        if runtime["status"] != "succeeded" or output["status"] != "unknown" or output["state_mutated"]:
            raise AssertionError("induced world-state path must abstain without learned support")
        return {"status": output["status"], "runtime_status": runtime["status"],
                "scope": "learned language/action models required; legacy regex bridge is not the default"}

    def induced_language_grounding():
        dataset = _load(root / "examples" / "language_grounding_zh" / "annotated_seed.json")
        model = train_induced_language_model(dataset)
        adv = interpret_with_induced_model("小林昨天在药店买了药品", model)
        neg = interpret_with_induced_model("小吴买了报纸，而且没有买杂志", model)
        unknown = interpret_with_induced_model("小红把书送给了小明", model)
        if not any(x["label"] == "ADJUNCT" and x["text"] == "昨天在药店" for x in adv["spans"]):
            raise AssertionError("learned span model failed heldout adjunct separation")
        if len(neg["clauses"]) != 2 or neg["clauses"][0]["negated"] or not neg["clauses"][1]["negated"]:
            raise AssertionError("negation scope was not clause-local")
        if unknown["status"] != "unknown" or unknown["state_delta"]:
            raise AssertionError("unsupported 把字句 must abstain without state mutation")
        return {"training_examples": model["training_count"], "holdout": model["evaluation"],
                "unknown_ba_sentence_abstained": True,
                "scope": "character-level supervised span induction; no pretrained parser; no state mutation"}

    def six_construction_syntax_transfer():
        dataset = _load(root / "examples" / "language_grounding_zh" / "syntax_transfer_benchmark.json")
        model = train_induced_language_model(dataset, epochs=30)
        families = model["evaluation"]["by_construction"]
        expected = {"adjunct", "ba", "bei", "result_complement", "double_object", "serial"}
        if set(families) != expected or any(v["examples"] != 2 for v in families.values()):
            raise AssertionError("six construction families were not independently evaluated")
        return {"training_examples": model["training_count"], "holdout_examples": model["evaluation"]["holdout_examples"],
                "by_construction": families, "holdout_used_for_learning": model["evaluation"]["holdout_used_for_learning"]}

    def repeated_stratified_annotation_learning_curve():
        dataset = _load(root / "examples" / "language_grounding_zh" / "syntax_transfer_benchmark.json")
        report = annotation_learning_curve(dataset, sizes=[6, 12, 18], repeats=2, seed=6301, epochs=2)
        if report["fixed_holdout_ids"] != [x["id"] for x in dataset["holdout"]]:
            raise AssertionError("learning curve did not preserve the fixed holdout")
        if len(report["curve"]) != 3 or any(x["repeats"] != 2 for x in report["curve"]):
            raise AssertionError("repeated sample-size curve is incomplete")
        for run in report["runs"]:
            if set(run["holdout_ids"]) & set(run["training_ids"]):
                raise AssertionError("training/holdout leakage in learning-curve run")
        return {"training_count_available": report["training_count_available"],
                "sample_sizes": [x["annotation_count"] for x in report["curve"]],
                "repeats_per_size": report["repeats_per_size"],
                "fixed_holdout_count": len(report["fixed_holdout_ids"]),
                "f1_gain_per_1000_annotations": report["f1_gain_per_1000_annotations"],
                "synthetic_labels_used": False}

    def induced_action_schema_learning():
        language_data = _load(root / "examples" / "language_grounding_zh" / "annotated_seed.json")
        action_data = _load(root / "examples" / "action_induction_zh" / "buy_action_observations.json")
        language_model = train_induced_language_model(language_data)
        model = train_action_models(action_data, language_model)
        state = {"facts": [{"predicate": "has_funds", "subject": "小吴"}, {"predicate": "available", "subject": "报纸"}]}
        prediction = predict_action("小吴买了报纸", state, language_model, model)
        blocked = predict_action("小吴买了报纸", {"facts": [{"predicate": "available", "subject": "报纸"}]}, language_model, model)
        if prediction["status"] != "unknown" or blocked["status"] != "unknown":
            raise AssertionError("insufficient blocked contrasts must prevent applicability claims")
        if model["schemas"]["买了"]["precondition_status"] != "insufficient_contrast":
            raise AssertionError("precondition contrast minimum was not enforced")
        return {"schema_count": len(model["schemas"]), "holdout_exact_rate": model["evaluation"]["exact_rate"],
                "precondition_status": model["schemas"]["买了"]["precondition_status"],
                "preconditions_are_causal_proofs": model["schemas"]["买了"]["evidence"]["causal_identification"],
                "oov_parameter_character_rate": model["evaluation"]["oov_parameter_character_rate"],
                "state_mutated": prediction["state_mutated"]}

    def nested_language_structure():
        data = _load(root / "examples" / "language_grounding_zh" / "nested_structure_toy.json")
        for row in data["training"] + data["holdout"]:
            validate_tree_example(row)
        model = train_nested_structure_model(data, epochs=4, max_span_length=6)
        parsed = parse_nested_structure("小赵早晨吃饭", model)
        ids = {node["id"] for node in parsed["nodes"]}
        for node in parsed["nodes"]:
            if node["parent_id"] is not None:
                if node["parent_id"] not in ids:
                    raise AssertionError("predicted nested node references a missing parent")
                parent = next(item for item in parsed["nodes"] if item["id"] == node["parent_id"])
                if not (parent["start"] <= node["start"] < node["end"] <= parent["end"]):
                    raise AssertionError("predicted parent-child span relation is invalid")
        if not any(node["parent_id"] is not None for node in parsed["nodes"]):
            raise AssertionError("nested parser emitted no parent-child edges")
        if model["evaluation"]["tree_exact_match"] != 1.0 or model["evaluation"]["node_f1"] != 1.0:
            raise AssertionError("controlled toy treebank regression changed; inspect nested decoder")
        return {"training_examples": model["training_examples"],
                "training_tree_nodes": model["training_tree_nodes"],
                "holdout_examples": model["evaluation"]["holdout_examples"],
                "holdout_tree_exact_match": model["evaluation"]["tree_exact_match"],
                "predicted_nodes": len(parsed["nodes"]),
                "supervision": model["supervision"],
                "claim_scope": model["claim_scope"]}

    def unsupervised_variable_slot_abstraction():
        data = _load(root / "examples" / "structural_discovery" / "alpha68_variable_slots.json")
        model = induce_abstract_patterns(data, min_support=3, max_window=8, max_slots=2, min_fixed=3)
        report = evaluate_abstract_patterns(data, model)
        target = [p for p in model["patterns"] if p["width"] == 5 and p["slot_positions"] == [1, 3]
                  and [x.get("value") if x["kind"] == "literal" else None for x in p["pattern"]]
                  == ["the", None, "greets", None, "today"]]
        if not target:
            raise AssertionError("did not induce the expected two-slot abstraction from raw sequences")
        if report["examples"] != 4 or report["span_f1"] != 1.0 or report["exact_match"] != 1.0:
            raise AssertionError("unseen slot-combination transfer benchmark failed")
        training_pairs = {(r["tokens"][1], r["tokens"][3]) for r in data["training"]}
        holdout_pairs = {(r["tokens"][1], r["tokens"][3]) for r in data["holdout"]}
        if training_pairs & holdout_pairs:
            raise AssertionError("holdout contains a seen slot pairing")
        permutation_scores = []
        for seed in range(20):
            permuted = json.loads(json.dumps(data))
            random.Random(seed).shuffle(permuted["training"])
            pm = induce_abstract_patterns(permuted, min_support=3, max_window=8, max_slots=2, min_fixed=3)
            pr = evaluate_abstract_patterns(permuted, pm)
            permutation_scores.append((pr["span_f1"], pr["exact_match"]))
        if len(set(permutation_scores)) != 1 or permutation_scores[0] != (1.0, 1.0):
            raise AssertionError("abstract pattern training-order stability failed")
        baseline = induce_abstract_patterns(data, min_support=99, max_window=8, max_slots=2, min_fixed=3)
        baseline_report = evaluate_abstract_patterns(data, baseline)
        return {"training_examples": len(data["training"]), "induced_patterns": len(model["patterns"]),
                "target_abstraction_support": target[0]["support"], "variable_slots": target[0]["slot_positions"],
                "holdout_examples": report["examples"], "span_f1": report["span_f1"],
                "exact_match": report["exact_match"], "no_pattern_baseline_f1": baseline_report["span_f1"],
                "unseen_slot_pairings": len(holdout_pairs), "training_order_permutations": 20,
                "permutation_scores_stable": True, "holdout_used_for_learning": model["holdout_used_for_learning"],
                "claim_scope": model["claim_scope"]}

    def deterministic_slot_span_and_unseen_pair_benchmark():
        data = _load(root / "examples" / "structural_discovery" / "alpha69_composed_slots.json")
        model = induce_abstract_patterns(data, min_support=3, max_window=8, max_slots=2, min_fixed=3)
        report = evaluate_abstract_patterns(data, model)
        if len(model["patterns"]) != 1:
            raise AssertionError("redundant/specific abstractions were not pruned to the dominant pattern")
        if report["span_f1"] != 1.0 or report["exact_match"] != 1.0:
            raise AssertionError("independent sentence+slot span gold did not match")
        fingerprints = set()
        for seed in range(20):
            permuted = json.loads(json.dumps(data))
            random.Random(seed).shuffle(permuted["training"])
            fingerprints.add(induce_abstract_patterns(permuted, min_support=3, max_window=8,
                max_slots=2, min_fixed=3)["fingerprint"])
        if len(fingerprints) != 1:
            raise AssertionError("canonical model fingerprint changes under row permutation")
        parsed = parse_with_abstract_patterns(["ka", "beko", "mi", "JOIN", "zu", "pema", "lo"], model)
        if parsed["decision_status"] != "accepted" or len(parsed["predicted_spans"]) != 3:
            raise AssertionError("unseen pair did not produce explicit sentence and slot spans")
        return {"training_examples": len(data["training"]), "patterns_after_pruning": len(model["patterns"]),
                "holdout_examples": report["examples"], "span_f1": report["span_f1"],
                "exact_match": report["exact_match"], "unseen_pair_class": "beko+pema",
                "permutation_fingerprints": len(fingerprints), "decision_status": parsed["decision_status"],
                "claim_scope": "synthetic composed two-slot pattern; not recursive grammar induction"}

    def unsupervised_structural_compositional_generalization():
        data = _load(root / "examples" / "structural_discovery" / "alpha67_compositional_benchmark.json")
        model = induce_repair_grammar(data)
        report = evaluate_structural_generalization(data, model)
        if report["examples"] != 26 or report["span_f1"] != 1.0 or report["exact_structure"] != 1.0:
            raise AssertionError("controlled recombination benchmark changed; inspect grammar induction and split integrity")
        parsed = parse_with_induced_grammar(data["holdout"][0]["tokens"], model)
        ids = {node["id"] for node in parsed["nodes"]}
        if not any(node["parent_id"] in ids for node in parsed["nodes"] if node["parent_id"]):
            raise AssertionError("induced grammar did not emit hierarchical parent-child structure")
        if model["holdout_used_for_learning"] or report["gold_used_for_learning"]:
            raise AssertionError("holdout gold leaked into grammar induction")
        permutation_scores = []
        for seed in range(20):
            permuted = json.loads(json.dumps(data))
            random.Random(seed).shuffle(permuted["training"])
            permuted_model = induce_repair_grammar(permuted)
            permuted_report = evaluate_structural_generalization(permuted, permuted_model)
            permutation_scores.append((permuted_report["span_f1"], permuted_report["exact_structure"]))
        if len(set(permutation_scores)) != 1 or permutation_scores[0] != (1.0, 1.0):
            raise AssertionError("training-order permutation stability failed")
        baseline = induce_repair_grammar(data, max_rules=0)
        baseline_report = evaluate_structural_generalization(data, baseline)
        return {"training_examples": model["training_examples"], "induced_rules": len(model["rules"]),
                "holdout_examples": report["examples"], "span_f1": report["span_f1"],
                "exact_structure": report["exact_structure"], "tree_edges_included": report["tree_edges_included"],
                "no_rule_baseline_f1": baseline_report["span_f1"],
                "training_order_permutations": 20, "permutation_scores_stable": True,
                "holdout_used_for_learning": model["holdout_used_for_learning"],
                "claim_scope": report["interpretation"]}

    def annotation_dataset_integrity_audit():
        data = _load(root / "examples" / "language_grounding_zh" / "alpha66_5000_leakfree_dataset.json")
        report = audit_annotation_dataset(data)
        integrity = report["integrity"]
        if integrity["invalid_annotation_count"] or integrity["duplicate_ids"]:
            raise AssertionError("derived annotation data contains invalid rows or duplicate IDs")
        if integrity["duplicate_texts_within_split_count"] or integrity["cross_split_exact_text_leakage"]:
            raise AssertionError("derived annotation data still contains duplicate or cross-split exact text")
        if integrity["fixed_oov_example_count"] != 70 or integrity["fixed_oov_unique_skeletons"] != 26:
            raise AssertionError("fixed structural OOV probe changed during deduplication")
        if report["release_readiness"] != "blocked" or report["human_annotation_status"] != "explicitly_not_human_annotated":
            raise AssertionError("synthetic provenance must remain a hard data-readiness gate")
        return {"training_examples": report["split_summary"]["training"]["examples"],
                "holdout_examples": report["split_summary"]["holdout"]["examples"],
                "cross_split_exact_text_leakage": len(integrity["cross_split_exact_text_leakage"]),
                "within_split_duplicate_texts": integrity["duplicate_texts_within_split_count"],
                "fixed_oov_examples": integrity["fixed_oov_example_count"],
                "fixed_oov_unique_skeletons": integrity["fixed_oov_unique_skeletons"],
                "human_annotation_status": report["human_annotation_status"],
                "release_readiness": report["release_readiness"]}

    def component_slot_capacity_curve():
        data = _load(root / "examples" / "structural_discovery" / "alpha70_three_variable.json")
        curve = slot_capacity_curve(data, max_slots_values=(1, 2, 3, 4),
                                    min_support=2, min_fixed=2, max_window=10)
        if curve["first_exact_max_slots"] != 3:
            raise AssertionError("three varying positions should first be reproduced exactly at 3 slots")
        by_ceiling = {p["max_slots"]: p for p in curve["points"]}
        if by_ceiling[2]["mean_holdout_coverage"] != 1.0 or by_ceiling[2]["holdout_exact"] != 0.0:
            raise AssertionError("coverage must saturate before structure is correct (the defect under test)")
        if by_ceiling[1]["holdout_span_f1"] != 0.0:
            raise AssertionError("one slot cannot cover a three-position corpus")
        return {"benchmark": "alpha70_three_variable", "first_exact_max_slots": curve["first_exact_max_slots"],
                "coverage_at_two_slots": by_ceiling[2]["mean_holdout_coverage"],
                "exact_at_two_slots": by_ceiling[2]["holdout_exact"],
                "span_f1_at_one_slot": by_ceiling[1]["holdout_span_f1"],
                "claim_scope": "synthetic fixed-width corpus; slices below the ceiling are truncated, not refuted"}

    def component_slots_variable_length_fillers():
        data = _load(root / "examples" / "structural_discovery" / "alpha70_component_slots.json")
        model = induce_component_patterns(data, min_support=2, max_slot_width=3,
                                          max_slots=4, min_fixed=2, max_window=10)
        report = evaluate_component_patterns(data, model)
        if report["exact_match"] != 1.0 or report["span_f1"] != 1.0:
            raise AssertionError("component slots did not reproduce the variable-length filler corpus")
        flat = slot_capacity_curve(data, max_slots_values=(2, 3, 4), min_support=2,
                                   min_fixed=2, max_window=10)
        if flat["first_exact_max_slots"] is not None:
            raise AssertionError("a one-token-slot model must not reach exact on variable-length fillers")
        prints = set()
        for seed in range(10):
            shuffled = json.loads(json.dumps(data))
            random.Random(seed).shuffle(shuffled["training"])
            prints.add(induce_component_patterns(shuffled, min_support=2, max_slot_width=3,
                                                 max_slots=4, min_fixed=2, max_window=10)["fingerprint"])
        if len(prints) != 1:
            raise AssertionError("component model fingerprint changes under row permutation")
        return {"benchmark": "alpha70_component_slots", "patterns": len(model["patterns"]),
                "decompositions": [p["decomposition"] for p in model["patterns"]],
                "span_f1": report["span_f1"], "exact_match": report["exact_match"],
                "flat_model_first_exact": flat["first_exact_max_slots"],
                "permutation_fingerprints": len(prints),
                "claim_scope": "fixed-width windows with bounded component slots; no recursion"}

    def masked_reconstruction_and_conditional_slot_statistics():
        data = _load(root / "examples" / "structural_discovery" / "alpha70_correlation.json")
        model = induce_abstract_patterns(data, min_support=2, max_slots=4, min_fixed=2, max_window=10)
        marginal = reconstruct_masked(data, model, training_rows=False, only_positions={2},
                                      use_context=False)
        conditional = reconstruct_masked(data, model, training_rows=False, only_positions={2},
                                        use_context=True)
        if not marginal["predictable_positions"]:
            raise AssertionError("the agreement marker position was not covered by any slot")
        if marginal["top1_accuracy"] >= 1.0:
            raise AssertionError("marginal statistics must not reach the conditional ceiling")
        if conditional["top1_accuracy"] <= marginal["top1_accuracy"]:
            raise AssertionError("conditional statistics did not improve on the marginal baseline")
        return {"benchmark": "alpha70_correlation", "probe_position": 2,
                "marginal_top1": round(marginal["top1_accuracy"], 4),
                "conditional_top1": round(conditional["top1_accuracy"], 4),
                "conditional_top3": round(conditional["top3_accuracy"], 4),
                "conditional_ceiling": 1.0,
                "claim_scope": ("conditional statistics are estimated from the same aligned windows and "
                                "back off to the marginal when evidence is thin")}

    def conditional_statistics_at_scale_and_cross_template_pruning():
        data = _load(root / "examples" / "structural_discovery" / "alpha71_agreement_scale.json")
        model = induce_abstract_patterns(data, min_support=5, max_slots=4, min_fixed=2, max_window=9)
        patterns = model["patterns"]
        # Two templates, so a clean model is exactly two patterns. Anything more is a
        # window that straddles both templates by treating the agreement markers and
        # the subject words as variables -- a spurious rule, not a structure.
        if len(patterns) != 2:
            raise AssertionError("cross-template fragments survived pruning: %d patterns" % len(patterns))
        marginal = reconstruct_masked(data, model, training_rows=False, only_positions={2}, use_context=False)
        conditional = reconstruct_masked(data, model, training_rows=False, only_positions={2}, use_context=True)
        if marginal["predictable_positions"] < 50:
            raise AssertionError("the marker position is not covered at scale")
        if marginal["top1_accuracy"] > 0.6:
            raise AssertionError("the marginal baseline should be near chance on this benchmark")
        if conditional["top1_accuracy"] < 0.99:
            raise AssertionError("conditional statistics should resolve the determined marker position")
        return {"benchmark": "alpha71_agreement_scale", "train_rows": len(data["training"]),
                "holdout_rows": len(data["holdout"]), "pattern_count": len(patterns),
                "marker_marginal_top1": round(marginal["top1_accuracy"], 4),
                "marker_conditional_top1": round(conditional["top1_accuracy"], 4),
                "independent_position_top1": round(
                    reconstruct_masked(data, model, training_rows=False, only_positions={1},
                                       use_context=True)["top1_accuracy"], 4),
                "claim_scope": ("the gain is a conditional fill table over already-induced slots; it is "
                                "not attention, and it does not transfer across generators")}

    def cross_generator_layout_transfers_vocabulary_does_not():
        from .transfer import transfer_ledger
        ex = root / "examples" / "structural_discovery"
        def load(name):
            return json.loads((ex / name).read_text())
        src = load("alpha72_gen_a.json")
        model = induce_abstract_patterns(src, min_support=5, max_slots=4, min_fixed=2, max_window=9)
        ledger = transfer_ledger(model, {
            "reordered": load("alpha72_gen_b1_reordered.json"),
            "disjoint": load("alpha72_gen_b2_disjoint.json"),
            "newcontent": load("alpha72_gen_b3_newcontent.json")})["rows"]
        by = {r["dataset"]: r for r in ledger}
        if by["reordered"]["span_f1"] != 0.0 or by["disjoint"]["span_f1"] != 0.0:
            raise AssertionError("a rearranged frame must not transfer")
        if by["newcontent"]["span_f1"] != 1.0:
            raise AssertionError("the shared frame should still place the slots correctly")
        if abs(by["newcontent"]["conditional_top1"] - by["newcontent"]["unigram_top1"]) > 1e-6:
            raise AssertionError("unseen content must not yield a lexical gain over unigram")
        return {"source_patterns": len(model["patterns"]),
                "reordered_span_f1": by["reordered"]["span_f1"],
                "disjoint_span_f1": by["disjoint"]["span_f1"],
                "newcontent_span_f1": by["newcontent"]["span_f1"],
                "newcontent_top1": by["newcontent"]["conditional_top1"],
                "newcontent_unigram": by["newcontent"]["unigram_top1"],
                "claim_scope": ("span agreement is positional; the ledger reports reconstruction "
                                "next to it so a layout match cannot pass as generalisation")}

    def bounded_recursion_covers_unseen_depth_up_to_its_limit():
        from .recursive_patterns import evaluate_recursive, induce_recursive_grammar
        path = root / "examples" / "structural_discovery" / "alpha72_nested_right.json"
        data = json.loads(path.read_text())
        grammar = induce_recursive_grammar(data)
        shallow = evaluate_recursive(data, grammar, max_depth=3, strategy="right")
        deep = evaluate_recursive(data, grammar, max_depth=4, strategy="right")
        if shallow["gold_in_parse_set"] >= 1.0:
            raise AssertionError("a depth ceiling of 3 must truncate the depth-4 sentences")
        if deep["gold_in_parse_set"] != 1.0:
            raise AssertionError("raising the ceiling should recover every gold bracketing")
        return {"operator": grammar["operator"], "holdout": shallow["examples"],
                "max_depth_3_gold_in_set": shallow["gold_in_parse_set"],
                "max_depth_4_gold_in_set": deep["gold_in_parse_set"],
                "depth_4_parse_count": deep["by_depth"]["4"]["mean_parse_count"],
                "claim_scope": ("depth is an explicit parameter; ambiguity inside the depth budget "
                                "is unresolved and the tie-break convention is reported")}

    def learned_filler_classes_transfer_to_unseen_words():
        from .lexical_classes import evaluate_novel_word_transfer, induce_fill_classes
        path = root / "examples" / "structural_discovery" / "alpha73_novel_subjects.json"
        data = json.loads(path.read_text())
        model = induce_abstract_patterns(data, min_support=5, max_slots=4, min_fixed=2,
                                         max_window=9)
        report = induce_fill_classes(model)
        if not report["slots"]["1"]["classifiable"]:
            raise AssertionError("the subject slot should admit classes")
        if report["slots"]["5"]["classifiable"]:
            raise AssertionError("the object slot has no distributional basis for classes")
        result = evaluate_novel_word_transfer(data["holdout"], model, slot=1, anchor=2)
        if result["budgets"]["3"]["accuracy"] <= 0.85:
            raise AssertionError("a class key should beat chance on never-seen subject words")
        if result["budgets"]["1"]["accuracy"] >= 0.6:
            raise AssertionError("one occurrence must not be enough to fix a class")
        if result["budgets"]["all"]["accuracy"] > 0.95:
            raise AssertionError("accuracy above the marker's own consistency is not credible")
        return {"corpus": "alpha73_novel_subjects",
                "class_sizes": {k: len(v) for k, v in report["slots"]["1"]["classes"].items()},
                "literal_keyed_top1": result["unigram_accuracy"],
                "accuracy_at_evidence_1": result["budgets"]["1"]["accuracy"],
                "accuracy_at_evidence_3": result["budgets"]["3"]["accuracy"],
                "ceiling": 0.9,
                "claim_scope": ("classes are induced from how fillers distribute over an anchor "
                                "slot; assigning a class to a new word is transductive and needs "
                                "evidence inside the evaluation set")}

    def ambiguity_is_absent_from_the_surface():
        from .recursive_patterns import _normalise, induce_recursive_grammar, parse_recursive
        path = root / "examples" / "structural_discovery" / "alpha73_ambiguous_pair.json"
        data = json.loads(path.read_text())
        grammar = induce_recursive_grammar(data)
        both = 0
        for row in data["holdout"]:
            parsed = parse_recursive(row["tokens"], grammar, max_depth=4)
            candidates = {_normalise(x) for x in parsed["parses"]}
            if _normalise(row["gold_brackets"]) in candidates and _normalise(row["alt_brackets"]) in candidates:
                both += 1
        if both != len(data["holdout"]):
            raise AssertionError("the pair should be ambiguous in every row")
        return {"holdout_rows": len(data["holdout"]), "both_gold_in_parse_set": both,
                "claim_scope": ("identical token strings with two gold trees; the parse set holds "
                                "both, so the surface carries no evidence to choose, and a depth "
                                "cap can only remove candidates")}

    def classes_from_an_interaction_between_two_anchors():
        from .lexical_classes import evaluate_joint_transfer, induce_joint_fill_classes
        path = root / "examples" / "structural_discovery" / "alpha74_joint_anchors.json"
        data = json.loads(path.read_text())
        model = induce_abstract_patterns(data, min_support=5, max_slots=4, min_fixed=2,
                                         max_window=10)
        single = {}
        for dims in (("frame",), ("anchor",)):
            single["+".join(dims)] = induce_joint_fill_classes(model, word_ordinal=2, dims=dims)
        joint = induce_joint_fill_classes(model, word_ordinal=2, dims=("frame", "anchor"))
        for name, report in single.items():
            if report["classifiable"]:
                raise AssertionError("a single dimension must not separate the object classes (%s)" % name)
        if not joint["classifiable"] or joint["class_count"] != 2:
            raise AssertionError("the pair of anchors should separate two classes")
        if sorted(len(v) for v in joint["classes"].values()) != [10, 10]:
            raise AssertionError("the recovered classes should be balanced")
        transfer = evaluate_joint_transfer(data["holdout"], model, word_ordinal=2,
                                           target_ordinal=3)
        if transfer["budgets"]["all"]["accuracy"] < 0.85:
            raise AssertionError("the joint class should predict the marker of unseen objects")
        if transfer["unigram_accuracy"] > 0.6:
            raise AssertionError("the unigram control should stay near chance")
        return {"corpus": "alpha74_joint_anchors",
                "single_dimension_classifiable": {k: v["classifiable"] for k, v in single.items()},
                "joint_class_sizes": sorted(len(v) for v in joint["classes"].values()),
                "joint_accuracy": transfer["budgets"]["all"]["accuracy"],
                "unigram": transfer["unigram_accuracy"],
                "ceiling": 1.0 - data["design"]["marker_noise_percent"] / 100.0,
                "claim_scope": ("the classes exist only as an interaction; the gain is in how the "
                                "table is keyed, not in a learned representation")}

    def frame_identity_decides_whether_a_class_survives():
        from .lexical_classes import evaluate_joint_transfer, induce_joint_fill_classes
        path = root / "examples" / "structural_discovery" / "alpha75_frame_shift.json"
        data = json.loads(path.read_text())
        model = induce_abstract_patterns(data, min_support=5, max_slots=4, min_fixed=2,
                                         max_window=10)
        seen = set()
        for row in data["training"]:
            seen.update(row["tokens"])
        for frame in ("f3", "f4"):
            literals = {t for t in data["design"]["frames"][frame] if t not in ("S", "M", "O", "N")}
            if literals & seen:
                raise AssertionError("the new frames must not reuse training vocabulary")
        ladder = {}
        for frame_key in ("literal", "layout", "shape"):
            classes = induce_joint_fill_classes(model, word_ordinal=2, dims=("frame", "anchor"),
                                               frame_key=frame_key)
            halves = {}
            for half in ("holdout_seen_frame", "holdout_unseen_frame", "holdout_unseen_shape"):
                result = evaluate_joint_transfer(data[half], model, word_ordinal=2,
                                                 target_ordinal=3, frame_key=frame_key)
                best = result.get("budgets", {}).get("all", {})
                halves[half] = {"scored": result["examples"],
                                "dropped": result["unscored_examples"],
                                "accuracy": best.get("accuracy")}
            ladder[frame_key] = {"classifiable": classes["classifiable"],
                                 "class_sizes": sorted(len(v) for v in classes["classes"].values()),
                                 "halves": halves}
        if ladder["literal"]["halves"]["holdout_unseen_frame"]["scored"] != 0:
            raise AssertionError("a literal frame key must not score an unseen frame")
        if ladder["literal"]["halves"]["holdout_unseen_frame"]["dropped"] != 100:
            raise AssertionError("an unscored frame must be reported, not silently skipped")
        if ladder["layout"]["halves"]["holdout_unseen_frame"]["scored"] != 100:
            raise AssertionError("a layout frame key should score the unseen frame")
        if ladder["layout"]["halves"]["holdout_unseen_frame"]["accuracy"] < 0.85:
            raise AssertionError("the layout key should reach the noise ceiling on unseen frames")
        if ladder["layout"]["halves"]["holdout_seen_frame"]["accuracy"] != ladder["literal"]["halves"]["holdout_seen_frame"]["accuracy"]:
            raise AssertionError("the layout key must not regress on seen frames")
        if ladder["layout"]["halves"]["holdout_unseen_shape"]["scored"] != 0:
            raise AssertionError("the layout key must not survive a new skeleton")
        if ladder["shape"]["classifiable"]:
            raise AssertionError("a key that ignores slot positions must merge the classes")
        return {"corpus": "alpha75_frame_shift", "ladder": ladder,
                "claim_scope": ("the granularity of the frame key is a modelling decision, not a "
                                "discovered property; layout survives a vocabulary change and "
                                "nothing more")}

    def frame_key_is_chosen_without_the_test_set():
        from .frame_selection import key_invariance, select_frame_key
        from .lexical_classes import evaluate_joint_transfer
        a = json.loads((root / "examples" / "structural_discovery" / "alpha75_frame_shift.json").read_text())
        b = json.loads((root / "examples" / "structural_discovery" / "alpha76_layout_vs_width.json").read_text())
        # the renaming probe must reject the literal key on evidence
        if key_invariance(a, a["holdout_seen_frame"], "literal")["invariance"] != 0.0:
            raise AssertionError("a literal frame key must not survive renaming")
        for frame_key in ("layout", "width", "gaps", "shape"):
            if key_invariance(a, a["holdout_seen_frame"], frame_key)["invariance"] != 1.0:
                raise AssertionError("%s should survive renaming" % frame_key)
        first = select_frame_key(a, a["holdout_seen_frame"])
        if first["chosen"] == "literal":
            raise AssertionError("the literal key must never be chosen")
        if not first["indistinguishable_on_dev"]:
            raise AssertionError("keys that tie on every measurement must be reported, not hidden")
        second = select_frame_key(b, b["holdout_seen_frame"])
        reasons = {r["frame_key"]: r["reason"] for r in second["rejected"]}
        if reasons.get("width") != "not classifiable":
            raise AssertionError("a key that merges two same-width frames must be rejected")
        if second["chosen"] == "width":
            raise AssertionError("the width key cannot be chosen when it destroys the classes")
        model = induce_abstract_patterns(b, min_support=5, max_slots=4, min_fixed=2, max_window=10)
        probe = evaluate_joint_transfer(b["holdout_new_vocabulary_other_layout"], model,
                                        word_ordinal=2, target_ordinal=3, frame_key="layout")
        if probe["examples"] != 0 or probe["alignment_ambiguous_examples"] != len(b["holdout_new_vocabulary_other_layout"]):
            raise AssertionError("ambiguous alignment must be refused, not guessed")
        return {"corpora": ["alpha75_frame_shift", "alpha76_layout_vs_width"],
                "chosen_on_alpha75": first["chosen"],
                "chosen_on_alpha76": second["chosen"],
                "rejected": {"alpha75": first["rejected"], "alpha76": second["rejected"]},
                "tied_on_dev_alpha75": first["indistinguishable_on_dev"],
                "ambiguous_rows_refused": probe["alignment_ambiguous_examples"],
                "claim_scope": ("the protocol selects among supplied candidates and can reject a "
                                "wrong level; it cannot certify the right one, and it cannot "
                                "supply alignment evidence a row does not contain")}

    def alignment_is_earned_from_fillers_and_refused_when_smeared():
        from .lexical_classes import _match_pattern
        def outcomes(name):
            data = json.loads((root / "examples" / "structural_discovery" / name).read_text())
            model = induce_abstract_patterns(data, min_support=5, max_slots=4, min_fixed=2,
                                             max_window=10)
            decided = correct = refused = 0
            for row in data["holdout"]:
                pattern, _ = _match_pattern(row["tokens"], model)
                if pattern is None:
                    refused += 1
                    continue
                decided += 1
                template = data["design"]["frames"][row["meta"]["frame"]]
                gold = tuple(i for i, t in enumerate(template) if t in ("S", "M", "O", "N"))
                if tuple(pattern["slot_positions"]) == gold:
                    correct += 1
            return {"rows": len(data["holdout"]), "decided": decided, "correct": correct,
                    "refused": refused}
        evidence = outcomes("alpha77_alignment_evidence.json")
        smeared = outcomes("alpha77_smeared_slots.json")
        if evidence["correct"] != evidence["rows"]:
            raise AssertionError("role-specific fillers should align every row")
        if smeared["refused"] / smeared["rows"] < 0.75:
            raise AssertionError("a corpus without alignment evidence should mostly be refused")
        if smeared["correct"] != 0:
            raise AssertionError("no decision on the smeared corpus can be correct")
        return {"evidence": evidence, "smeared": smeared,
                "claim_scope": ("alignment can be earned from filler placement across a change "
                                "of frame vocabulary, and the residual false decisions on the "
                                "smeared corpus are reported rather than removed")}


    def acs02_gate_blocks_a_selection_pass():
        """The gate must be able to stop the experiment, and the runner must say so."""
        from .acs import runner as acs_runner
        from .acs.protocol import ProtocolError, Preregistration
        registration = Preregistration(experiment="acs02_acceptance", delta=0.02,
                                       delta_rationale="fixed for the acceptance case",
                                       seeds=(11, 23, 37), budget=4)
        report = acs_runner.run(registration)
        if report["L0_h_gate"]["literal"]["status"] != "failed":
            raise AssertionError("literal frame keys must not survive a generator change")
        if report["L0_h_gate"]["layout"]["status"] != "passed":
            raise AssertionError("ordinal frame keys must survive the same change")
        if report["overall"] not in ("failed", "failed_router", "inconclusive_specificity",
                                     "passed_limited_scope"):
            raise AssertionError(f"unexpected overall label {report['overall']}")
        if report["overall"] != "passed_limited_scope":
            weakened = [key for key, value in report["overall_requirements"].items()
                        if value is False]
            if not weakened:
                raise AssertionError("a non-passing report must name what failed")
        blocked = acs_runner.run(Preregistration(experiment="acs02_blocked", delta=0.02,
                                                 delta_rationale="fixed",
                                                 seeds=(11, 23, 37), budget=2,
                                                 correction="bonferroni"))
        if blocked["overall"] == "blocked" and blocked["L2_signals"] is not None:
            raise AssertionError("a blocked report must not carry selection numbers")
        try:
            Preregistration(experiment="bad", delta=0.0, delta_rationale="")
        except ProtocolError:
            pass
        else:
            raise AssertionError("a zero effect size must be refused")
        return {"h_gate_literal": report["L0_h_gate"]["literal"]["metrics"],
                "h_gate_layout": report["L0_h_gate"]["layout"]["metrics"],
                "overall": report["overall"],
                "router_exact_match": report["L1_router"]["exact_match_rate"],
                "power": report["L3_effect"]["power"]["verdict"],
                "claim_scope": ("the gate, the router and the dual budget are enforced in "
                                "code; the selection verdict is whatever the numbers support "
                                "and is not asserted to be a pass")}


    def alpha83_discovery_survives_a_mechanism_change():
        """0.83: structure is produced without an answer, survives L4 mechanisms, and is refuted by
        the twin that only looks the same. Payoff is not claimed."""
        from .acs import gates83, intervention83, machine
        gates = {g["name"]: g for g in gates83.run_gates()}
        order = ["G1_identity_constraint", "G2_autonomous_generation", "G3_heldout_prediction",
                 "G4_cross_generator_invariance", "G5_counterexample_revision",
                 "G6_selection_payoff"]
        if [k for k in gates] != order:
            raise AssertionError("alpha.83 gates must run in the registered order")
        for name in order[:5]:
            if not gates[name]["passed"]:
                raise AssertionError(f"{name} failed")
        if gates["G6_selection_payoff"]["passed"]:
            raise AssertionError("a payoff that has not cleared the bound must not be reported")
        transfer = gates["G4_cross_generator_invariance"]["per_seed"][0]
        if transfer["twin"]["false_invariance"]:
            raise AssertionError("a changed relation was reported as invariant")
        if transfer["status_by_mechanism"].get("surface_twin") != "failed":
            raise AssertionError("the relation-changed mechanism was not detected")
        if not gates["G2_autonomous_generation"]["prior_audit"]["passed"]:
            raise AssertionError("the discoverer can reach the generators")
        if gates["G2_autonomous_generation"]["prior_audit"]["author_independence"]:
            raise AssertionError("author independence must not be claimed")
        suite = intervention83.run_suite(101)
        if suite["contrast"]["decoy"]["observational"] - suite["contrast"]["decoy"]["do_z"] < 0.2:
            raise AssertionError("the intervention did not separate the decoy from the relation")
        verdict = machine.decide_alpha83(gates=list(gates.values()))
        if verdict["state"] != "AUTONOMOUS_DISCOVERY_ESTABLISHED_PAYOFF_UNCONFIRMED":
            raise AssertionError(f"unexpected state {verdict['state']}")
        return {"state": verdict["state"],
                "heldout_gain": gates["G3_heldout_prediction"]["mean_difference"],
                "transfer": transfer["status_by_mechanism"],
                "intervention": suite["contrast"]["verdict"],
                "author_independence": gates["G2_autonomous_generation"]["prior_audit"][
                    "author_independence"],
                "claim_scope": ("structure discovery, transfer and revision are established; the "
                                "autonomous selection rule's payoff is not")}

    def alpha84_the_system_knows_when_it_must_run_an_experiment():
        """0.84: rivals are kept rather than ranked away, the discriminating experiment is chosen,
        an impossible design produces abstention, and the efficiency claim is refused."""
        from .acs import design84, gates84, machine
        gates = {g["gate"]: g for g in gates84.run_gates()["gates"]}
        order = ["G1 polarity coding", "G2 observational equivalence",
                 "G3 identification under ambiguity", "G4 execution and unidentifiability",
                 "G5 counterexample revision", "G6 intervention efficiency"]
        if list(gates) != order:
            raise AssertionError("alpha.84 gates must run in the registered order")
        for name in order[:5]:
            if not gates[name]["pass"]:
                raise AssertionError(f"{name} failed")
        if gates["G6 intervention efficiency"]["pass"]:
            raise AssertionError("an efficiency gain that has not cleared the bound must not be "
                                 "reported")
        g3 = gates["G3 identification under ambiguity"]["detail"]
        if g3["F_minus_E"] < 0.10 or g3["ci95"][0] <= 0:
            raise AssertionError("the identification contrast must clear the registered effect")
        decoy = {arm: design84.run_episode("decoy", arm, 101) for arm in "AF"}
        if not (decoy["F"].challenged and decoy["F"].identified):
            raise AssertionError("the autonomous arm did not challenge the decoy")
        if decoy["A"].challenged:
            raise AssertionError("a control arm challenged the decoy it should have accepted")
        impossible = design84.run_episode("unidentifiable", "F", 101)
        if not impossible.declared_undecidable or impossible.identified:
            raise AssertionError("an unidentifiable design must not yield a conclusion")
        verdict = machine.decide_alpha84(gates=list(gates.values()))
        if verdict["state"] != "CAUSAL_DISCRIMINATION_ESTABLISHED_PAYOFF_UNCONFIRMED":
            raise AssertionError(f"unexpected state {verdict['state']}")
        return {"state": verdict["state"],
                "identification_F_minus_E": g3["F_minus_E"],
                "cost_to_identify": gates["G6 intervention efficiency"]["detail"][
                    "cost_to_identify"],
                "claim_scope": ("rival discrimination, intervention choice, abstention and "
                                "auditable revision are established; the efficiency claim is not")}

    def alpha85_control_is_budgeted_and_the_space_can_be_wrong():
        """0.85: execution status comes from a record and not from shrinkage, an empty survivor set
        is reported as an incomplete space instead of a best guess, and the money is counted over
        every task."""
        from .acs import audit85, budget85, engine85, gates85, machine, openworld85
        gates = {g["gate"]: g for g in gates85.run_gates()["gates"]}
        order = ["G1 execution identifiability", "G2 open hypothesis space",
                 "G3 autonomous experiment selection", "G4 cost accounting and stopping",
                 "G5 counterexample-driven revision", "G6 overall decision utility"]
        if list(gates) != order:
            raise AssertionError("alpha.85 gates must run in the registered order")
        for name in order:
            if not gates[name]["pass"]:
                raise AssertionError(f"{name} failed")

        if audit85.classify(None, shrank=True) != audit85.EXECUTION_UNKNOWN:
            raise AssertionError("an unwitnessed execution must not license an interventional claim")
        if audit85.may_update(audit85.EXECUTION_UNKNOWN):
            raise AssertionError("unknown execution provenance updated the hypothesis set")

        task = engine85.TASKS["confounded"]
        rows = engine85.observe(task, 101)
        batch = engine85.run_do(task, "x1", 1, 101)["rows"]
        verdict = openworld85.assess(list(openworld85.DETERMINISTIC), rows, batch)
        if verdict["state"] != openworld85.MODEL_INCOMPLETE:
            raise AssertionError("a space that cannot express the mechanism was not flagged")

        closed = engine85.run_task("confounded", "E", 101)
        if closed["outcome"] != "wrong":
            raise AssertionError("a closed search must not be credited for the confounded task")
        opened = engine85.run_task("confounded", "F", 101)
        if opened["outcome"] != "correct" or not opened["expansion"]["verification"]["accepted"]:
            raise AssertionError("the expansion was not earned on unseen data")

        waste = engine85.run_task("expensive", "F", 101)
        if waste["cost"]["experiment"] != 0.0:
            raise AssertionError("an experiment worth less than its price was still bought")

        summary = budget85.summarise([{"outcome": "correct", "cost": {"total": 1.0},
                                       "budget_exhausted": False},
                                      {"outcome": "wrong", "cost": {"total": 9.0},
                                       "budget_exhausted": True}])
        if summary["cost_per_correct"] != 10.0:
            raise AssertionError("cost per correct must be charged against every task")

        verdict85 = machine.decide_alpha85(gates=list(gates.values()),
                                           robustness=gates85.run_gates()["robustness"])
        if verdict85["state"] != "EPISTEMIC_CONTROL_SUPPORTED":
            raise AssertionError(f"unexpected state {verdict85['state']}")
        return {"state": verdict85["state"],
                "utility_gap": gates["G6 overall decision utility"]["detail"]["F_minus_E"],
                "heuristic_error_rate": gates["G1 execution identifiability"]["detail"][
                    "heuristic_error_rate"],
                "claim_scope": ("execution provenance, space incompleteness, budget accounting and "
                                "stopping are established inside eight simulated tasks")}

    def alpha86_a_variable_nobody_named_can_be_found_or_refused():
        """0.86: the coupling set is discovered rather than assumed, an acknowledgement alone never
        becomes evidence, and a structure is admitted only on unseen batches."""
        from .acs import discover86, engine86, evidence86, gates86, machine
        gates = {g["gate"]: g for g in gates86.run_gates()["gates"]}
        order = ["G1 four-stage evidence", "G2 variable-gap detection",
                 "G3 construction without a template", "G4 fresh-batch verification and refusal",
                 "G5 cognitive revision", "G6 overall decision utility"]
        if list(gates) != order:
            raise AssertionError("alpha.86 gates must run in the registered order")
        for name in ("G1 four-stage evidence", "G4 fresh-batch verification and refusal",
                     "G5 cognitive revision", "G6 overall decision utility"):
            if not gates[name]["pass"]:
                raise AssertionError(f"{name} failed")

        ack = evidence86.Acknowledgement("a1", True, "ack")
        if evidence86.stage(True, ack, None)["usable_as_intervention"]:
            raise AssertionError("an acknowledgement was treated as an application")
        if not evidence86.naive_stage(ack)["usable_as_intervention"]:
            raise AssertionError("the naive chain must be shown to accept the same receipt")

        forged = engine86.run_task("forged_ack", "F86", 101)
        if forged["outcome"] != "abstain" or forged["status"] != "abstain":
            raise AssertionError("a lying executor must leave only refusal")
        if any(x["usable"] for x in forged["detail"]["execution"]):
            raise AssertionError("a forged receipt produced a usable batch")

        template = engine86.run_task("hidden_via_mediator", "T", 101)
        discovered = engine86.run_task("hidden_via_mediator", "F86", 101)
        if template["outcome"] != "wrong":
            raise AssertionError("a hard-coded coupling set must fail the second shape")
        if discovered["outcome"] != "correct":
            raise AssertionError("the coupling set was not discovered")
        if sorted(discovered["claim"]["parents"]) != ["x1", "x2"]:
            raise AssertionError("the discovered parents are wrong")
        if not discovered["detail"]["verification"]["accepted"]:
            raise AssertionError("the structure was admitted without unseen evidence")

        weak = engine86.run_task("underpowered", "F86", 101)
        if weak["outcome"] != "abstain":
            raise AssertionError("an underpowered design must be refused, not answered")
        clean = engine86.run_task("no_hidden", "F86", 101)
        if (clean["detail"]["discovery"] or {}).get("status") == "proposed":
            raise AssertionError("a variable was invented where none exists")

        truth = discover86.discover(engine86.observe(engine86.TASKS["hidden_direct"], 101), {},
                                    ("x1", "x2"))
        if truth["status"] != "no_evidence":
            raise AssertionError("a gap was tested with no executed batch")

        verdict86 = machine.decide_alpha86(gates=list(gates.values()),
                                          robustness=gates86.run_gates()["robustness"])
        if verdict86["state"] != "VARIABLE_DISCOVERY_PARTIAL":
            raise AssertionError(f"unexpected state {verdict86['state']}")
        return {"state": verdict86["state"],
                "utility_gap": gates["G6 overall decision utility"]["detail"]["F86_minus_A85"],
                "discovered_parents": discovered["claim"]["parents"],
                "claim_scope": ("the coupling set and class count are discovered, the evidence "
                                "chain is four-stage, and refusal is reachable; two gates miss the "
                                "all-episodes bar on one borderline sample")}

    def alpha87_a_structure_is_only_claimed_when_it_is_the_only_one_alive():
        """0.87: the system may say UNDERDETERMINED, and execution is never promoted to attribution."""
        from .acs import attrib87, engine87, gates87, infer87, machine, verify87
        gates_list = gates87.evaluate(engine87.run())
        gates = {g["gate"]: g for g in gates_list}
        order = ["G1 surviving set and five-state machine",
                 "G2 execution / assignment / attribution are separate",
                 "G3 verifier power beyond the first moment",
                 "G4 form boundary is declared, not claimed",
                 "G5 task-level robustness",
                 "G6 cross-process reproducibility"]
        if list(gates) != order:
            raise AssertionError("alpha.87 gates must run in the registered order")
        for name in order:
            if not gates[name]["pass"]:
                raise AssertionError(f"{name} failed")

        obs_only = engine87.run_task("B_obs_only", 101)
        if obs_only["state"] != infer87.UNDERDETERMINED:
            raise AssertionError("an observation-only design must leave several structures alive")
        if len(obs_only["survivors"]) < 2:
            raise AssertionError("the surviving set collapsed to one structure")

        equivalent = engine87.run_task("C_equivalence", 101)
        if equivalent["state"] != infer87.UNDERDETERMINED:
            raise AssertionError("behavioural equivalence was reported as identification")

        separated = engine87.run_task("A_separable", 101)
        if separated["state"] != infer87.IDENTIFIED:
            raise AssertionError("an authorised intervention failed to separate the structures")

        inconsistent = engine87.run_task("D_inconsistent", 101)
        if inconsistent["state"] != infer87.CONTRADICTED:
            raise AssertionError("inconsistent evidence must be called contradictory")

        weak = engine87.run_task("E_underpowered", 101)
        if weak["state"] != infer87.INSUFFICIENT_EVIDENCE:
            raise AssertionError("forty rows must not support a structure claim")

        alloc, rows = engine87.trial(101, with_assignment=False)
        record = attrib87.attribute(attrib87.Execution("x1", 1, True, 0.95), rows,
                                    allocations=None, declared_prob=None, batch_agreement=True)
        if record.stage == attrib87.CAUSALLY_ATTRIBUTED:
            raise AssertionError("two agreeing batches were accepted as an attribution")

        verdict87 = machine.decide_alpha87(gates=gates_list)
        if verdict87["state"] != "IDENTIFIABILITY_SUPPORTED_FORM_GENERATION_NOT_ESTABLISHED":
            raise AssertionError(f"unexpected state {verdict87['state']}")
        if verdict87["capability"]["autonomous_form_generation"] != "NOT_ESTABLISHED":
            raise AssertionError("form generation was reported as established")
        return {"state": verdict87["state"],
                "states_exercised": [infer87.IDENTIFIED, infer87.UNDERDETERMINED,
                                     infer87.CONTRADICTED, infer87.INSUFFICIENT_EVIDENCE],
                "claim_scope": ("five-state machine, three-way separation of execution, assignment "
                                "and attribution, and verifier power above the mean; the structure "
                                "grammar is supplied by the designer")}

    def alpha88_the_dead_state_is_reached_and_a_thin_reference_refuses():
        """0.88: MODEL_INCOMPLETE is produced by a task, and a coarse reference cannot accuse."""
        from .acs import engine88, gates88, infer87, machine, prereg88, space87 as sp, verify87, verify88
        report = engine88.run(seeds=(101,))
        gates_list = gates88.evaluate(report, reported_digest=prereg88.digest())
        gates = {g["gate"]: g for g in gates_list}
        failed = [g for g, v in gates.items() if not v["pass"]]
        # G13 is allowed to fail: it is the gate that says the parameter correction cost the
        # headline. What may not happen is a silent pass.
        if [g for g in failed if not g.startswith("G13")]:
            raise AssertionError(f"alpha.88 gates failed: {failed}")
        if failed and "G13" not in " ".join(failed):
            raise AssertionError(f"alpha.88 failed for the wrong reason: {failed}")

        incomplete = engine88.run_misspecified("G_parity_margins", 101)
        if incomplete["state"] != infer87.MODEL_INCOMPLETE:
            raise AssertionError("an out-of-grammar truth was not reported as an incomplete model")

        cells = {c: engine88.engine87._lc_mediator_cells()[i] for i, c in enumerate(sp.CELLS)}
        ref, ref_rows = verify88.refit_reference(cells, 200)
        sd = verify88.reference_uncertainty(ref_rows, cells, rounds=8)
        rows = verify87.sample_cells(cells, 600, "truth", 101)
        verdict = verify88.verdict_with_reference(rows, ref, sd)
        if verdict["verdict"] != verify88.REFERENCE_UNDERDETERMINED:
            raise AssertionError("a coarse reference was allowed to issue a verdict")
        if not prereg88.tamper_probe()["detected"]:
            raise AssertionError("the pre-registration digest did not notice an edit")

        decided = machine.decide_alpha88(gates=gates_list, report=report)
        if decided.get("capability", {}).get("autonomous_form_generation") not in (None, "NOT_ESTABLISHED"):
            raise AssertionError("form generation was reported as established")
        if failed and decided["state"] != "IDENTIFICATION_NOT_ROBUST_AFTER_PARAMETER_CORRECTION":
            raise AssertionError(f"G13 failed but the verdict did not name it: {decided['state']}")
        return {"state": decided["state"],
                "states_exercised": list(infer87.STATES),
                "reference_dependence": {"naive": verdict["naive_verdict"],
                                         "aware": verdict["verdict"]},
                "claim_scope": ("the five states are all reachable from tasks, a thin reference "
                                "yields no verdict, and the pre-registration digest is checkable; "
                                "the grammar and every task still share one author")}

    def acs06_identity_is_attributable_not_assumed_true():
        """0.6: a signed claim is not a true claim, an unknown identity stays unknown, and a wrong
        merge buys zero bits. Identity failures must block downstream structure claims."""
        from .acs import adversarial, coding_audit, identity_gates, machine
        gates = {g["name"]: g for g in identity_gates.run_gates()}
        order = ["G1_source_authenticity", "G2_identity_integrity", "G3_identity_uncertainty",
                 "G4_structure_resistance", "G5_revision"]
        if [k for k in gates] != order:
            raise AssertionError("identity gates must run in the documented order")
        failed = [k for k in order if not gates[k]["passed"]]
        if failed:
            raise AssertionError(f"identity gates failed: {failed}")
        if gates["G4_structure_resistance"]["contamination_gain_bits"] > 1e-9:
            raise AssertionError("a wrong identity shortened the code")
        if gates["G3_identity_uncertainty"]["unsupported_claim_withheld"] is not True:
            raise AssertionError("a signed but unsupported merge was applied")
        missed = [s["id"] for s in adversarial.run_all() if not s["detected"]]
        if missed:
            raise AssertionError(f"adversarial scenarios not caught: {missed}")
        audit = coding_audit.sweep()
        if audit["reference"]["max_abs_difference_bits"] > 1e-9:
            raise AssertionError("the audit mirror does not reproduce the shipped encoder")
        verdict = machine.decide_acs06(gates=list(gates.values()), alpha81_state="GAIN_NOT_CONFIRMED")
        if verdict["state"] != "IDENTITY_PROVENANCE_ESTABLISHED":
            raise AssertionError(f"unexpected state {verdict['state']}")
        if not verdict["alpha81_state_carried"] == "GAIN_NOT_CONFIRMED":
            raise AssertionError("identity success must not overwrite the payoff state")
        return {"state": verdict["state"],
                "adversarial": f"{8 - len(missed)}/8",
                "contamination_gain_bits":
                    gates["G4_structure_resistance"]["contamination_gain_bits"],
                "critical_reuse_flag_bits": audit["critical_reuse_flag_bits"],
                "critical_label_price_bits": audit["critical_label_price_bits"],
                "g2_encoding_sensitive": not audit["g2_holds_under_all_param_schemes"],
                "alpha81_carried": verdict["alpha81_state_carried"],
                "claim_scope": ("identity is attributable and errors are detectable; action payoff "
                                "remains unconfirmed and is not part of this result")}

    def acs05_raw_entry_comes_before_any_gain():
        """0.5: the input must be faithful before the payoff is looked at, and the four gates run
        in order with their own failure states."""
        from .acs import gates, machine
        from .acs.runner import run_acs05
        report = run_acs05()
        order = [g["name"].split("_")[0] for g in report["gates"]]
        if order != ["G1", "G2", "G3", "G4"]:
            raise AssertionError(f"gates must run in order, got {order}")
        g1 = report["gates"][0]
        if not (g1["counts_identical"] and g1["separation_bits"] > 0.5):
            raise AssertionError("identical counts must not give identical code lengths")
        g2 = report["gates"][1]
        if not g2["holdout_gain_bits"] > 0:
            raise AssertionError("the chosen structure must shorten held-out data")
        if report["overall"] not in machine.STATES:
            raise AssertionError("state outside the registered vocabulary")
        if report["overall"] == "GAIN_NOT_CONFIRMED":
            g4 = report["gates"][-1]
            if g4["lcb_exceeds_delta"]:
                raise AssertionError("a state of unconfirmed gain must not clear the bound")
            if not report["machine"]["later_stages_may_not_be_cited"]:
                raise AssertionError("an unconfirmed gain may not be cited as architecture")
        if report["calibration"]["passed"] and not report["calibration"]["beats_constant_auc"]:
            raise AssertionError("a constant predictor cannot count as a consequence model")
        return {"state": report["overall"],
                "separation_bits": g1["separation_bits"],
                "holdout_gain_bits": g2["holdout_gain_bits"],
                "gamma": report["comparison"]["interaction_gamma"],
                "lcb": report["gates"][-1].get("gamma", {}).get("lcb"),
                "calibration_passed": report["calibration"]["passed"],
                "claim_scope": ("the input is faithful and the pair interacts, but the bound does "
                                "not clear delta and the controller has no consequence model")}

    def acs04_two_processes_are_not_two_scorers():
        """0.4: the audit must show *why* the pair collapsed, and separation must be an
        interaction between action sets, not a correlation between scores."""
        from .acs import machine, trace, twoprocess
        from .acs.runner import run_acs04
        report = run_acs04(seeds=(11, 23, 37))
        traced = report["runtime_trace"]
        if "observed" in traced["fields_read"]["M_compression"]:
            raise AssertionError("compression is expected to read the posterior, not the rows")
        if not traced["confluence"]["4_both_are_functions_of_one_statistic"]:
            raise AssertionError("identical statistics must give identical scores")
        if traced["projection_of_M_on_I"]["max"] - traced["projection_of_M_on_I"]["min"] < 0.01:
            raise AssertionError("the fixed ratio is path-specific and should vary off the path")
        payoff = report["split_payoff"]
        if payoff["0"]["gain"] != 0:
            raise AssertionError("splitting an unobserved cell must buy nothing")
        if not payoff["2"]["gain"] > 0:
            raise AssertionError("splitting a cell with counterexamples must buy something")
        cross = report["cross"]
        if not cross["delta_I"] == 0:
            raise AssertionError("evidence alone must not pass the structural ceiling")
        if not cross["interaction_gamma"] > 0:
            raise AssertionError("the pair must be worth more than either half")
        if report["overall"] not in machine.STATES:
            raise AssertionError("state outside the registered vocabulary")
        if report["overall"] == "MECHANISM_UNRESOLVED" and \
                not report["machine"]["later_stages_may_not_be_cited"]:
            raise AssertionError("an unresolved mechanism must forbid citing later stages")
        return {"state": report["overall"],
                "gamma": cross["interaction_gamma"],
                "architecture": report["architecture"]["verdict"],
                "projection_range": [traced["projection_of_M_on_I"]["min"],
                                     traced["projection_of_M_on_I"]["max"]],
                "claim_scope": ("the deployed scorers are still one function; what separates "
                                "is the action set, and the interaction is the evidence")}

    def acs03_mechanism_gap_is_not_a_gain():
        """The 0.3 order: identify the mechanism before claiming an effect, and say which failed."""
        from .acs import machine, orthogonal
        from .acs.runner import run_acs03
        from .acs.protocol import Preregistration
        registration = Preregistration(experiment="acs03_acceptance", delta=0.02,
                                       delta_rationale="fixed for the acceptance case",
                                       seeds=(11, 23, 37), budget=4)
        report = run_acs03(registration, feasible_n=20)
        if report["overall"] not in machine.STATES:
            raise AssertionError(f"state outside the registered vocabulary: {report['overall']}")
        if report["overall"] != report["machine"]["state"]:
            raise AssertionError("the run and the machine disagree on the state")
        verdict = report["mechanism_verdict"]
        if verdict["passed"] != (verdict["orthogonality_under_freeze"]
                                and not verdict["deployed_scorers_affine"]):
            raise AssertionError("the mechanism verdict must require both halves")
        if report["overall"] == "MECHANISM_UNRESOLVED" and                 not report["machine"]["later_stages_may_not_be_cited"]:
            raise AssertionError("an unresolved mechanism must forbid citing later stages")
        orth = report["orth"]
        if not orth["orthogonality_established"]:
            raise AssertionError("one manipulation per component should separate the scorers")
        effects = report["factorial"]["main_effects"]
        if not effects["M_compression"]["of_compressibility"] > 0:
            raise AssertionError("compression must respond to data structure")
        if abs(effects["M_compression"]["of_disagreement"]) > 1e-6:
            raise AssertionError("compression must not respond to prediction spread")
        if not effects["I_information"]["of_disagreement"] > 0:
            raise AssertionError("information gain must respond to prediction spread")
        if report["design"] and report["design"]["delta_reachable_at_feasible_n"]:
            raise AssertionError("a feasible sample size should not reach delta with this variance")
        return {"state": report["overall"],
                "mechanism": verdict,
                "orthogonality": orth["orthogonality_established"],
                "main_effects": effects,
                "design_verdict": (report["design"] or {}).get("verdict"),
                "claim_scope": ("the frozen design separates the three scorers; the deployed "
                                "M and I remain one function up to scale, so the mechanism is "
                                "reported as unresolved rather than as a small effect")}

    cases = [
        _case("finite_state_planning_numeric", lambda: planning("jug_3l5l.json", 6)),
        _case("finite_state_planning_boolean", lambda: planning("two_switches.json")),
        _case("nonlinear_feature_discovery", nonlinear),
        _case("composite_representation_discovery", adaptive),
        _case("cross_context_transfer_diagnosis", transfer),
        _case("competing_model_discrimination", diagnostics),
        _case("cognitive_state_dependency_invalidation", cognition),
        _case("unified_runtime_cross_domain_workflow", unified_runtime),
        _case("core_discovery_verify_holdout_entrypoint", unified_core_discovery_entrypoint),
        _case("closed_loop_autonomous_discovery_mission", autonomous_discovery_mission),
        _case("finite_domain_problem_formulation_and_reasoning", finite_domain_reasoning),
        _case("safe_text_to_problem_formulation", text_problem_formulation),
        _case("opaque_token_semantic_formation_and_composition", semantic_formation),
        _case("relational_role_induction_and_role_reversal", relational_semantics),
        _case("contrastive_negation_operator_induction", semantic_operators),
        _case("binary_connective_truth_table_induction", semantic_composition),
        _case("recursive_semantic_scope_and_nested_composition", semantic_scope),
    _case("unparenthesized_semantic_structure_discovery", semantic_structure_discovery),
        _case("unsupervised_mdl_sequence_grammar_induction", grammar_induction),
        _case("language_world_weak_grounding_and_active_probe", grounded_event_learning),
        _case("factorial_interventional_grounding_and_interactions", interventional_grounding),
        _case("unified_capability_registry_and_architecture_audit", architecture_and_capability_integration),
        _case("resumable_evidence_gated_cognitive_controller", resumable_evidence_gated_controller),
        _case("bounded_chinese_natural_language_problem_understanding", chinese_natural_language_understanding),
        _case("safe_user_defined_composable_operator_programming", programmable_composable_operators),
        _case("chinese_personal_income_tax_business_vertical_22_cases", chinese_tax_business_vertical),
        _case("unified_compositional_language_cognition_core", compositional_language_core),
        _case("unsupervised_raw_chinese_lexical_learning", unsupervised_chinese_lexical_learning),
        _case("chinese_event_to_world_state_bridge", chinese_world_state_bridge),
        _case("induced_chinese_constituent_grounding", induced_language_grounding),
        _case("six_construction_syntax_transfer", six_construction_syntax_transfer),
        _case("repeated_stratified_annotation_learning_curve", repeated_stratified_annotation_learning_curve),
        _case("induced_parameterized_action_schema_learning", induced_action_schema_learning),
        _case("explicit_nested_language_structure_induction", nested_language_structure),
        _case("annotation_dataset_integrity_and_leakage_audit", annotation_dataset_integrity_audit),
        _case("unsupervised_repeated_chunk_induction_and_compositional_generalization", unsupervised_structural_compositional_generalization),
        _case("unsupervised_variable_slot_abstraction_and_unseen_pair_transfer", unsupervised_variable_slot_abstraction),
        _case("deterministic_slot_spans_and_unseen_composed_pair", deterministic_slot_span_and_unseen_pair_benchmark),
        _case("component_slot_capacity_curve_reveals_the_ceiling", component_slot_capacity_curve),
        _case("component_slots_for_variable_length_fillers", component_slots_variable_length_fillers),
        _case("masked_reconstruction_and_conditional_slot_statistics", masked_reconstruction_and_conditional_slot_statistics),
        _case("conditional_statistics_at_scale_and_cross_template_pruning", conditional_statistics_at_scale_and_cross_template_pruning),
        _case("cross_generator_layout_transfers_vocabulary_does_not", cross_generator_layout_transfers_vocabulary_does_not),
        _case("bounded_recursion_covers_unseen_depth_up_to_its_limit", bounded_recursion_covers_unseen_depth_up_to_its_limit),
        _case("learned_filler_classes_transfer_to_unseen_words", learned_filler_classes_transfer_to_unseen_words),
        _case("ambiguity_is_absent_from_the_surface", ambiguity_is_absent_from_the_surface),
        _case("classes_from_an_interaction_between_two_anchors", classes_from_an_interaction_between_two_anchors),
        _case("frame_identity_decides_whether_a_class_survives", frame_identity_decides_whether_a_class_survives),
        _case("frame_key_is_chosen_without_the_test_set", frame_key_is_chosen_without_the_test_set),
        _case("alignment_is_earned_from_fillers_and_refused_when_smeared", alignment_is_earned_from_fillers_and_refused_when_smeared),
        _case("acs02_gate_blocks_a_selection_pass", acs02_gate_blocks_a_selection_pass),
        _case("alpha83_discovery_survives_a_mechanism_change",
              alpha83_discovery_survives_a_mechanism_change),
        _case("alpha84_the_system_knows_when_it_must_run_an_experiment",
              alpha84_the_system_knows_when_it_must_run_an_experiment),
        _case("alpha85_control_is_budgeted_and_the_space_can_be_wrong",
              alpha85_control_is_budgeted_and_the_space_can_be_wrong),
        _case("alpha86_a_variable_nobody_named_can_be_found_or_refused",
              alpha86_a_variable_nobody_named_can_be_found_or_refused),
        _case("alpha87_a_structure_is_only_claimed_when_it_is_the_only_one_alive",
              alpha87_a_structure_is_only_claimed_when_it_is_the_only_one_alive),
        _case("alpha88_the_dead_state_is_reached_and_a_thin_reference_refuses",
              alpha88_the_dead_state_is_reached_and_a_thin_reference_refuses),
        _case("acs06_identity_is_attributable_not_assumed_true",
              acs06_identity_is_attributable_not_assumed_true),
        _case("acs05_raw_entry_comes_before_any_gain", acs05_raw_entry_comes_before_any_gain),
        _case("acs04_two_processes_are_not_two_scorers", acs04_two_processes_are_not_two_scorers),
        _case("acs03_mechanism_gap_is_not_a_gain", acs03_mechanism_gap_is_not_a_gain),
    ]
    passed = sum(c["status"] == "passed" for c in cases)
    return {
        "suite": "ADGI 1.0-alpha.88 integrated validation matrix",
        "status": "passed" if passed == len(cases) else "failed",
        "case_count": len(cases), "passed_count": passed, "failed_count": len(cases) - passed,
        "cases": cases,
        "interpretation": "Each case exercises a distinct problem family or system responsibility. Passing establishes only these bounded acceptance cases, not general intelligence or real-world correctness.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ADGI integrated validation matrix")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output", default="artifacts/alpha88_validation_matrix.json")
    args = parser.parse_args()
    result = run_validation_suite(args.project_root)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "passed": result["passed_count"],
                      "failed": result["failed_count"], "output": str(output)}, ensure_ascii=False, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
