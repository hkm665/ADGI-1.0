"""Unified command-line interface for ADGI.

`python -m adgi` runs the integrated discovery workflow by default.
The legacy problem runner remains available as `python -m adgi solve ...`
and through the historical `python -m adgi.cli <problem.json>` form.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .dsl import load_problem
from .executor import execute_plan
from .memory import JsonlMemory
from .experience import ExperienceMemory, reconstruct_candidate
from .models import RunRecord
from .planner import NoPlanError
from .verifier import verify_plan
from .registry import OperatorRegistry
from .synthesis import generate_candidates_report
from .runtime import _HANDLERS, run_workflow
from .capability_registry import describe_capabilities
from .architecture_audit import audit_architecture
from .cognitive_controller import start_controller, resume_controller, controller_status
from .chinese_nl import formulate_chinese_problem
from .problem_engine import solve_problem
from .operator_programming import OperatorProgram
from .personal_income_tax import run_chinese_tax_case


def run_spec(spec_path: str, history_path: str = "artifacts/runs.jsonl", operator_library: str | None = None, candidate_limit: int = 1) -> int:
    problem = load_problem(spec_path)
    if operator_library:
        with open(operator_library, "r", encoding="utf-8") as handle:
            additions = json.load(handle)
        if not isinstance(additions, list):
            raise ValueError("operator library must be a JSON array")
        registry = OperatorRegistry(problem.metadata["dsl"])
        for item in additions:
            registry.register(item)
        problem = registry.compile_problem()

    recalled = []
    for sequence in ExperienceMemory(history_path).sequences(problem):
        candidate = reconstruct_candidate(problem, sequence)
        if candidate is not None:
            result = verify_plan(problem, candidate)
            if result.valid:
                recalled.append((candidate, result))

    generated = []
    synthesis_error = None
    search_report = None
    try:
        search_report = generate_candidates_report(problem, limit=candidate_limit)
        generated = list(search_report.candidates)
        if not generated and search_report.status == "RESOURCE_LIMIT":
            synthesis_error = (
                f"Candidate synthesis node limit {search_report.max_nodes} reached; "
                "result is unknown."
            )
        elif not generated and search_report.status == "NO_SOLUTION_WITHIN_BOUNDS":
            synthesis_error = (
                f"No candidate found within depth {search_report.max_depth}; "
                "this does not prove global impossibility."
            )
    except NoPlanError as exc:
        synthesis_error = str(exc)

    generated_verifications = [(candidate, verify_plan(problem, candidate)) for candidate in generated]
    verified = recalled + generated_verifications
    valid_candidates = [(candidate, result) for candidate, result in verified if result.valid]
    if not valid_candidates:
        if synthesis_error:
            raise NoPlanError(synthesis_error)
        raise ValueError("all recalled and synthesized candidates were rejected by independent verification")
    objective = problem.metadata.get("search_strategy", "breadth_first")
    plan, verification = min(valid_candidates, key=lambda pair: ((pair[0].total_cost, pair[0].steps, pair[0].operator_names) if objective == "uniform_cost" else (pair[0].steps, pair[0].total_cost, pair[0].operator_names)))
    used_memory = any(candidate.operator_names == plan.operator_names for candidate, _ in recalled)
    final_state = execute_plan(problem, plan)
    names = problem.metadata["state_variables"]
    final_named = dict(zip(names, final_state.values))
    record = RunRecord(
        problem.problem_id, problem.title, problem.metadata["dsl"]["initial_state"], list(plan.operator_names), final_named,
        {"status": verification.status, "valid": verification.valid, "reason": verification.reason, "checks": verification.checks},
        {"steps": plan.steps, "total_cost": plan.total_cost, "objective": objective, "expanded_nodes": plan.expanded_nodes, "candidates_generated": len(generated),
         "recalled_candidates": len(recalled), "experience_reused": used_memory,
         "search_report": search_report.to_dict() if search_report is not None else None,
         "generated_candidates_verified": sum(1 for _, result in generated_verifications if result.valid),
         "generated_candidates_rejected": sum(1 for _, result in generated_verifications if not result.valid)},
        "validated", problem.metadata["dsl"])
    JsonlMemory(history_path).append(record)
    source = "经验迁移并通过验证" if used_memory else "当前问题搜索生成"
    search_state = search_report.status if search_report is not None else "NOT_RUN"
    search_complete = search_report.search_complete if search_report is not None else False
    print(f"问题：{problem.title}\n方案来源：{source}\n召回并验证的历史方案：{len(recalled)}\n新生成候选：{len(generated)}\n搜索状态：{search_state}（完整：{search_complete}）\n步骤数：{plan.steps}\n总成本：{plan.total_cost:g}\n优化策略：{objective}\n计划：{' -> '.join(plan.operator_names)}\n最终状态：{final_named}\n验证：{verification.status} — {verification.reason}\n历史：{history_path}")
    return 0 if verification.valid else 2


def _default_workflow() -> Path:
    return Path(__file__).resolve().parent / "data" / "workflows" / "adgi_discovery_verify_holdout.json"


def run_workflow_file(workflow_path: str | Path, state_path: str, output_path: str) -> int:
    source = Path(workflow_path)
    workflow = json.loads(source.read_text(encoding="utf-8"))
    report = run_workflow(workflow, state_path=state_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"workflow": workflow.get("name"), "run_id": report["run_id"],
                      "status": report["status"], "summary": report["summary"],
                      "output": str(output)}, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "succeeded" else 1


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        argv = ["workflow"]
    # Preserve the old module invocation for callers that pass a problem file
    # directly, while making the package entry point explicitly subcommand-led.
    if argv and argv[0].endswith(".json") and argv[0] not in {"workflow", "solve"}:
        parser = argparse.ArgumentParser(description="Legacy ADGI finite-state problem runner")
        parser.add_argument("spec")
        parser.add_argument("--history", default="artifacts/runs.jsonl")
        parser.add_argument("--operator-library")
        parser.add_argument("--candidates", type=int, default=1)
        args = parser.parse_args(argv)
        try:
            return run_spec(args.spec, args.history, args.operator_library, args.candidates)
        except (ValueError, NoPlanError) as exc:
            print(f"运行未完成：{exc}")
            return 1

    parser = argparse.ArgumentParser(prog="python -m adgi", description="ADGI unified entry point")
    sub = parser.add_subparsers(dest="command")

    workflow_parser = sub.add_parser("workflow", help="run a declarative multi-capability workflow")
    workflow_parser.add_argument("workflow", nargs="?", default=str(_default_workflow()), help="workflow JSON; defaults to discovery→verification→holdout demo")
    workflow_parser.add_argument("--state", default="artifacts/cognitive_state.json")
    workflow_parser.add_argument("--output", default="artifacts/runtime_report.json")

    solve_parser = sub.add_parser("solve", help="run the legacy finite-state problem solver")
    solve_parser.add_argument("spec", nargs="?", default=str(Path(__file__).resolve().parent / "data" / "jug_3l5l.json"))
    solve_parser.add_argument("--history", default="artifacts/runs.jsonl")
    solve_parser.add_argument("--operator-library")
    solve_parser.add_argument("--candidates", type=int, default=1)

    validate_parser = sub.add_parser("validate", help="run the complete integration acceptance matrix")
    validate_parser.add_argument("--project-root", default=".")
    validate_parser.add_argument("--output", default="artifacts/validation_report.json")

    sub.add_parser("capabilities", help="list task types supported by the unified runtime")
    research_parser = sub.add_parser("research", help="start/resume/status a resumable evidence-gated discovery mission")
    research_sub = research_parser.add_subparsers(dest="research_command", required=True)
    research_start = research_sub.add_parser("start", help="analyze a mission and propose one experiment")
    research_start.add_argument("mission", help="mission JSON without scripted feedback_batches")
    research_start.add_argument("--state", required=True, help="persistent controller state JSON")
    research_resume = research_sub.add_parser("resume", help="submit the external observation for the current proposal")
    research_resume.add_argument("--state", required=True, help="persistent controller state JSON")
    research_resume.add_argument("--observation", required=True, help="observation JSON: id,state,value,source")
    research_status = research_sub.add_parser("status", help="inspect a persisted research controller")
    research_status.add_argument("--state", required=True, help="persistent controller state JSON")

    zh_parser = sub.add_parser("understand-zh", help="compile bounded Chinese math/constraint language and solve it")
    zh_parser.add_argument("spec", help="JSON with explicit domains and Chinese text")
    zh_parser.add_argument("--output", default="artifacts/chinese_understanding_report.json")

    tax_parser = sub.add_parser("tax-zh", help="compile Chinese PRC resident comprehensive-income tax statements and calculate")
    tax_parser.add_argument("text", help="Chinese tax fact statement")
    tax_parser.add_argument("--year", type=int, default=2026)
    tax_parser.add_argument("--bonus-mode", choices=["separate", "combined", "compare"], default="compare")
    tax_parser.add_argument("--output", default="artifacts/personal_income_tax_report.json")

    raw_nl_parser = sub.add_parser("nl-zh", help="interpret raw Chinese text through the learned natural-language ingress")
    raw_nl_parser.add_argument("model", help="trained induced Chinese language model JSON")
    raw_nl_parser.add_argument("text", help="raw, unsegmented Chinese text; multiple sentences supported")
    raw_nl_parser.add_argument("--lexicon-model", help="optional unsupervised lexical segmentation model JSON")
    raw_nl_parser.add_argument("--output", default="artifacts/natural_language_report.json")

    lang_parser = sub.add_parser("language-core", help="train or query the compositional language cognition core")
    lang_sub = lang_parser.add_subparsers(dest="language_command", required=True)
    lang_train = lang_sub.add_parser("train", help="induce a versioned language model from aligned corpus sections")
    lang_train.add_argument("corpus")
    lang_train.add_argument("--output", default="artifacts/language_core_model.json")
    lang_interpret = lang_sub.add_parser("interpret", help="interpret a tokenized utterance with a saved language model")
    lang_interpret.add_argument("model")
    lang_interpret.add_argument("utterance")
    lang_interpret.add_argument("--mode", choices=["lexical", "event", "proposition", "binary"], default="event")
    lang_interpret.add_argument("--left-truth", choices=["true", "false"])
    lang_interpret.add_argument("--right-truth", choices=["true", "false"])

    zhlearn_parser = sub.add_parser("learn-zh", help="learn candidate lexical units from raw, unsegmented Chinese text")
    zhlearn_sub = zhlearn_parser.add_subparsers(dest="zhlearn_command", required=True)
    zhlearn_train = zhlearn_sub.add_parser("train", help="induce a distributional lexicon from raw sentence corpus")
    zhlearn_train.add_argument("corpus")
    zhlearn_train.add_argument("--output", default="artifacts/chinese_lexicon_model.json")
    zhlearn_train.add_argument("--min-frequency", type=int, default=2)
    zhlearn_train.add_argument("--max-word-length", type=int, default=5)
    zhlearn_segment = zhlearn_sub.add_parser("segment", help="segment raw Chinese text with a learned lexicon")
    zhlearn_segment.add_argument("model")
    zhlearn_segment.add_argument("text")
    zhlearn_neighbors = zhlearn_sub.add_parser("neighbors", help="inspect feature-space neighbors, not semantic synonyms")
    zhlearn_neighbors.add_argument("model")
    zhlearn_neighbors.add_argument("word")
    zhlearn_neighbors.add_argument("--top-k", type=int, default=10)
    zhlearn_evaluate = zhlearn_sub.add_parser("evaluate", help="evaluate a learned model against a separate gold-token benchmark")
    zhlearn_evaluate.add_argument("model")
    zhlearn_evaluate.add_argument("benchmark")

    revise_parser = sub.add_parser("revise-zh", help="train a non-promoted language-model candidate from explicit human span corrections")
    revise_parser.add_argument("dataset", help="versioned dataset with immutable holdout split")
    revise_parser.add_argument("feedback", help="JSON file containing an examples list of {id,text,spans}")
    revise_parser.add_argument("--output", default="artifacts/induced_language_zh_candidate.json")
    revise_parser.add_argument("--report", default="artifacts/language_revision_report.json")
    revise_parser.add_argument("--epochs", type=int, default=18)
    revise_parser.add_argument("--feature-profile", choices=["base", "extended"], default="base")

    induce_parser = sub.add_parser("induce-zh", help="learn Chinese constituent/role spans from annotated examples; no pretrained parser")
    induce_sub = induce_parser.add_subparsers(dest="induce_command", required=True)
    induce_train = induce_sub.add_parser("train", help="train and evaluate an induced span model")
    induce_train.add_argument("dataset")
    induce_train.add_argument("--output", default="artifacts/induced_language_zh_model.json")
    induce_train.add_argument("--epochs", type=int, default=18)
    induce_predict = induce_sub.add_parser("predict", help="predict learned spans and clause-local negation")
    induce_predict.add_argument("model")
    induce_predict.add_argument("text")
    induce_curve = induce_sub.add_parser("curve", help="measure performance against fixed holdout at increasing annotation counts")
    induce_curve.add_argument("dataset")
    induce_curve.add_argument("--epochs", type=int, default=18)
    induce_curve.add_argument("--sizes", help="comma-separated annotation counts; defaults to 25/50/75/100 percent")
    induce_curve.add_argument("--repeats", type=int, default=5)
    induce_curve.add_argument("--seed", type=int, default=1729)

    actions_parser = sub.add_parser("induce-actions-zh", help="induce parameterized action schemas from learned language spans and observed state pairs")
    actions_sub = actions_parser.add_subparsers(dest="actions_command", required=True)
    actions_train = actions_sub.add_parser("train", help="induce precondition/effect candidates from aligned successful and blocked trials")
    actions_train.add_argument("dataset")
    actions_train.add_argument("--language-model", default="artifacts/induced_language_zh_model.json")
    actions_train.add_argument("--output", default="artifacts/induced_action_zh_model.json")
    actions_predict = actions_sub.add_parser("predict", help="predict a conditional state delta without mutating state")
    actions_predict.add_argument("model")
    actions_predict.add_argument("--language-model", default="artifacts/induced_language_zh_model.json")
    actions_predict.add_argument("--state", required=True, help="JSON state containing facts")
    actions_predict.add_argument("utterance")

    world_parser = sub.add_parser("world-zh", help="understand raw Chinese and propose grounded world-model effects")
    world_parser.add_argument("text", help="Chinese event sentence")
    world_parser.add_argument("--state", help="optional JSON state file with facts")
    world_parser.add_argument("--language-model", default="artifacts/induced_language_zh_model.json")
    world_parser.add_argument("--action-model", default="artifacts/induced_action_zh_model.json")
    world_parser.add_argument("--output", default="artifacts/chinese_world_state.json")

    op_parser = sub.add_parser("operator", help="validate, list, and execute safe user-defined operators")
    op_sub = op_parser.add_subparsers(dest="operator_command", required=True)
    op_validate = op_sub.add_parser("validate", help="statically validate operator definitions")
    op_validate.add_argument("library")
    op_run = op_sub.add_parser("run", help="execute one registered operator")
    op_run.add_argument("library")
    op_run.add_argument("name")
    op_run.add_argument("args", nargs="+", help="numeric arguments as JSON literals")

    structure_parser = sub.add_parser("structure-discover", help="induce reusable hierarchical chunks from raw token sequences")
    structure_sub = structure_parser.add_subparsers(dest="structure_command", required=True)
    structure_train = structure_sub.add_parser("train", help="induce grammar from raw training tokens and evaluate heldout gold")
    structure_train.add_argument("dataset")
    structure_train.add_argument("--output", default="artifacts/structural_grammar_model.json")
    structure_train.add_argument("--max-rules", type=int, default=256)
    structure_train.add_argument("--min-frequency", type=int, default=2)
    structure_parse = structure_sub.add_parser("parse", help="parse a JSON token array with an induced grammar")
    structure_parse.add_argument("model")
    structure_parse.add_argument("tokens", help="JSON array of tokens")
    abstract_parser = structure_sub.add_parser("abstract", help="induce positional variable-slot abstractions from raw sequences")
    abstract_parser.add_argument("dataset")
    abstract_parser.add_argument("--output", default="artifacts/abstract_patterns_model.json")
    abstract_parser.add_argument("--min-support", type=int, default=3)
    abstract_parser.add_argument("--max-slots", type=int, default=2)
    abstract_parser.add_argument("--masked", action="store_true",
                                 help="also score masked-token reconstruction against a unigram control")
    abstract_parser.add_argument("--capacity", action="store_true",
                                 help="sweep the slot ceiling and report the coverage/span-F1 cliff")
    abstract_parser.add_argument("--unify-threshold", type=float, default=None,
                                 help="merge slot identities across patterns by fill-set Jaccard overlap")
    component_parser = structure_sub.add_parser("components", help="induce component slots that may span several tokens")
    component_parser.add_argument("dataset")
    component_parser.add_argument("--output", default="artifacts/component_patterns_model.json")
    component_parser.add_argument("--min-support", type=int, default=2)
    component_parser.add_argument("--max-slot-width", type=int, default=3)
    component_parser.add_argument("--max-slots", type=int, default=3)
    component_parser.add_argument("--masked", action="store_true",
                                  help="also score masked-span reconstruction against a unigram control")

    audit_parser = sub.add_parser("audit", help="audit package import reachability and module islands")
    audit_parser.add_argument("--project-root", default=".")
    audit_parser.add_argument("--output", default="artifacts/architecture_audit.json")

    args = parser.parse_args(argv)
    command = args.command or "workflow"
    if command == "workflow":
        return run_workflow_file(args.workflow, args.state, args.output)
    if command == "solve":
        try:
            return run_spec(args.spec, args.history, args.operator_library, args.candidates)
        except (ValueError, NoPlanError) as exc:
            print(f"运行未完成：{exc}")
            return 1
    if command == "validate":
        from .system_validation import run_validation_suite
        report = run_validation_suite(args.project_root)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        passed = sum(case["status"] == "passed" for case in report["cases"])
        failed = len(report["cases"]) - passed
        print(json.dumps({"status": "passed" if failed == 0 else "failed", "passed": passed,
                          "failed": failed, "output": str(output)}, ensure_ascii=False, indent=2))
        return 0 if failed == 0 else 1
    if command == "capabilities":
        print(json.dumps({"runtime_task_types": describe_capabilities(),
                          "core_runtime_task_types": sorted(set(_HANDLERS) - {x["task_type"] for x in describe_capabilities()}),
                          "default_workflow": str(_default_workflow())}, ensure_ascii=False, indent=2))
        return 0
    if command == "research":
        try:
            if args.research_command == "start":
                mission = json.loads(Path(args.mission).read_text(encoding="utf-8"))
                result = start_controller(mission, controller_path=args.state)
            elif args.research_command == "resume":
                observation = json.loads(Path(args.observation).read_text(encoding="utf-8"))
                result = resume_controller(observation, controller_path=args.state)
            else:
                result = controller_status(controller_path=args.state)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        except (ValueError, OSError) as exc:
            print(json.dumps({"status": "rejected", "error": str(exc)}, ensure_ascii=False))
            return 2
    if command == "understand-zh":
        try:
            source = json.loads(Path(args.spec).read_text(encoding="utf-8"))
            formulated = formulate_chinese_problem(source)
            result = solve_problem(formulated)
            report = {"formulation": formulated, "solution": result}
            output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"status": result["status"], "solutions": result["solutions"], "understanding": formulated["understanding"], "output": str(output)}, ensure_ascii=False, indent=2))
            return 0 if result.get("verified") else 1
        except (ValueError, OSError) as exc:
            print(json.dumps({"status":"rejected", "error":str(exc)}, ensure_ascii=False)); return 2
    if command == "tax-zh":
        try:
            report = run_chinese_tax_case(args.text, tax_year=args.year, bonus_mode=args.bonus_mode)
            output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"status": report["calculation"]["status"], "tax_year": args.year, "selected_bonus_mode": report["calculation"]["selected_bonus_mode"], "tax_before_prepaid": report["calculation"]["tax_before_prepaid"], "settlement_amount": report["calculation"]["settlement_amount"], "settlement_interpretation": report["calculation"]["settlement_interpretation"], "output": str(output)}, ensure_ascii=False, indent=2))
            return 0
        except (ValueError, OSError) as exc:
            print(json.dumps({"status": "rejected", "error": str(exc)}, ensure_ascii=False)); return 2
    if command == "nl-zh":
        try:
            from .natural_language import interpret_raw_chinese
            model = json.loads(Path(args.model).read_text(encoding="utf-8"))
            lexicon = json.loads(Path(args.lexicon_model).read_text(encoding="utf-8")) if args.lexicon_model else None
            report = interpret_raw_chinese(args.text, model, lexicon_model=lexicon)
            output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"status": report["status"], "sentence_count": len(report["sentences"]),
                              "interpreted_count": report["interpreted_sentence_count"],
                              "speech_acts": report["speech_acts"], "state_mutated": False,
                              "output": str(output)}, ensure_ascii=False, indent=2))
            return 0 if report["status"] in {"interpreted", "partially_interpreted", "unknown"} else 1
        except (ValueError, OSError) as exc:
            print(json.dumps({"status": "rejected", "error": str(exc)}, ensure_ascii=False)); return 2
    if command == "language-core":
        try:
            from .language_core import evaluate_language_core, interpret_language
            if args.language_command == "train":
                corpus = json.loads(Path(args.corpus).read_text(encoding="utf-8"))
                report = evaluate_language_core(corpus)
                output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
                if report.get("model"):
                    output.write_text(json.dumps(report["model"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(json.dumps({"status": report["status"], "holdout": report.get("holdout"),
                                  "model_id": (report.get("model") or {}).get("model_id"), "output": str(output)},
                                 ensure_ascii=False, indent=2))
                return 0 if report["status"] == "passed" else 1
            model = json.loads(Path(args.model).read_text(encoding="utf-8"))
            left = None if args.left_truth is None else args.left_truth == "true"
            right = None if args.right_truth is None else args.right_truth == "true"
            result = interpret_language(model, args.utterance, mode=args.mode, left_truth=left, right_truth=right)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("status") == "interpreted" else 1
        except (ValueError, OSError) as exc:
            print(json.dumps({"status": "rejected", "error": str(exc)}, ensure_ascii=False)); return 2
    if command == "learn-zh":
        try:
            from .unsupervised_chinese import train_raw_chinese, segment_raw_chinese, distributional_neighbors, evaluate_segmentation
            if args.zhlearn_command == "train":
                corpus = json.loads(Path(args.corpus).read_text(encoding="utf-8"))
                model = train_raw_chinese(corpus, min_frequency=args.min_frequency, max_word_length=args.max_word_length)
                output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(json.dumps({"status": model["status"], "model_id": model["model_id"],
                                  "candidate_count": len(model["vocabulary"]), "output": str(output)}, ensure_ascii=False, indent=2))
                return 0 if model["status"] == "learned" else 1
            model = json.loads(Path(args.model).read_text(encoding="utf-8"))
            if args.zhlearn_command == "segment": result = segment_raw_chinese(args.text, model)
            elif args.zhlearn_command == "neighbors": result = distributional_neighbors(args.word, model, top_k=args.top_k)
            else:
                benchmark = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
                result = evaluate_segmentation(model, benchmark)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("status") in {"segmented", "feature_neighbors", "insufficient_context_model", "evaluated"} else 1
        except (ValueError, OSError) as exc:
            print(json.dumps({"status": "rejected", "error": str(exc)}, ensure_ascii=False)); return 2
    if command == "revise-zh":
        try:
            from .induced_language_grounding import revise_induced_language_model
            dataset=json.loads(Path(args.dataset).read_text(encoding="utf-8"))
            feedback=json.loads(Path(args.feedback).read_text(encoding="utf-8"))
            result=revise_induced_language_model(dataset,feedback,epochs=args.epochs,feature_profile=args.feature_profile)
            report_path=Path(args.report); report_path.parent.mkdir(parents=True,exist_ok=True)
            report={k:v for k,v in result.items() if k != "candidate_model"}
            report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
            candidate_path=None
            if result["promotion_eligible"]:
                candidate_path=Path(args.output); candidate_path.parent.mkdir(parents=True,exist_ok=True)
                candidate_path.write_text(json.dumps(result["candidate_model"],ensure_ascii=False,indent=2)+"\\n",encoding="utf-8")
            print(json.dumps({"status":result["status"],"promotion_eligible":result["promotion_eligible"],
                              "training_count_after":result["training_count_after"],"holdout_unchanged":result["holdout_unchanged"],
                              "candidate_output":str(candidate_path) if candidate_path else None,"report":str(report_path)},
                             ensure_ascii=False,indent=2))
            return 0
        except (ValueError,OSError) as exc:
            print(json.dumps({"status":"rejected","error":str(exc)},ensure_ascii=False)); return 2
    if command == "induce-zh":
        try:
            from .induced_language_grounding import train_induced_language_model, interpret_with_induced_model, annotation_learning_curve
            if args.induce_command == "train":
                dataset=json.loads(Path(args.dataset).read_text(encoding="utf-8"))
                result=train_induced_language_model(dataset,epochs=args.epochs)
                output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
                output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
                e=result["evaluation"]
                print(json.dumps({"status":"trained","training_count":result["training_count"],"holdout_f1":e["span_f1"],"holdout_exact":e["exact_match"],"output":str(output)},ensure_ascii=False,indent=2))
                return 0
            if args.induce_command == "curve":
                dataset=json.loads(Path(args.dataset).read_text(encoding="utf-8"))
                sizes=[int(x) for x in args.sizes.split(',')] if args.sizes else None
                result=annotation_learning_curve(dataset,epochs=args.epochs,sizes=sizes,repeats=args.repeats,seed=args.seed)
            else:
                model=json.loads(Path(args.model).read_text(encoding="utf-8"))
                result=interpret_with_induced_model(args.text,model)
            print(json.dumps(result,ensure_ascii=False,indent=2))
            return 0 if result.get("status") in {"conditional","unknown","diagnostic"} else 1
        except (ValueError,OSError) as exc:
            print(json.dumps({"status":"rejected","error":str(exc)},ensure_ascii=False)); return 2
    if command == "induce-actions-zh":
        try:
            from .induced_action_models import train_action_models, predict_action
            language_model=json.loads(Path(args.language_model).read_text(encoding="utf-8"))
            if args.actions_command == "train":
                dataset=json.loads(Path(args.dataset).read_text(encoding="utf-8"))
                result=train_action_models(dataset,language_model)
                output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
                output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
                print(json.dumps({"status":"trained","schema_count":len(result["schemas"]),"holdout_exact_rate":result["evaluation"]["exact_rate"],"output":str(output)},ensure_ascii=False,indent=2))
                return 0
            action_model=json.loads(Path(args.model).read_text(encoding="utf-8"))
            state=json.loads(Path(args.state).read_text(encoding="utf-8"))
            result=predict_action(args.utterance,state,language_model,action_model)
            print(json.dumps(result,ensure_ascii=False,indent=2))
            return 0 if result.get("status") in {"conditional_prediction","not_applicable","unknown"} else 1
        except (ValueError,OSError) as exc:
            print(json.dumps({"status":"rejected","error":str(exc)},ensure_ascii=False)); return 2
    if command == "world-zh":
        try:
            from .natural_language import interpret_and_predict_raw_chinese
            state = json.loads(Path(args.state).read_text(encoding="utf-8")) if args.state else {"facts": []}
            if not Path(args.language_model).exists() or not Path(args.action_model).exists():
                result={"status":"unknown","reason":"trained language and action models are required",
                        "event_predictions":[],"proposed_deltas":[],"state_mutated":False}
            else:
                language_model=json.loads(Path(args.language_model).read_text(encoding="utf-8"))
                action_model=json.loads(Path(args.action_model).read_text(encoding="utf-8"))
                result=interpret_and_predict_raw_chinese(args.text,language_model,action_model,state=state)
            output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"status": result["status"], "event_count": len(result.get("event_predictions", [])),
                              "proposed_deltas": result.get("proposed_deltas", []),
                              "state_mutated":False, "output": str(output)}, ensure_ascii=False, indent=2))
            return 0 if result["status"] in {"conditional_predictions","partially_grounded","unknown"} else 1
        except (ValueError, OSError) as exc:
            print(json.dumps({"status":"rejected","error":str(exc)}, ensure_ascii=False)); return 2
    if command == "operator":
        try:
            definitions = json.loads(Path(args.library).read_text(encoding="utf-8"))
            program = OperatorProgram(definitions)
            if args.operator_command == "validate":
                print(json.dumps({"status":"valid", "operators":program.describe()}, ensure_ascii=False, indent=2)); return 0
            values = [json.loads(x) for x in args.args]
            result = program.execute(args.name, *values)
            print(json.dumps({"status":"executed", "operator":args.name, "arguments":values, "result":result}, ensure_ascii=False, indent=2)); return 0
        except (ValueError, OSError) as exc:
            print(json.dumps({"status":"rejected", "error":str(exc)}, ensure_ascii=False)); return 2
    if command == "structure-discover":
        try:
            from .structural_grammar import induce_repair_grammar, parse_with_induced_grammar, evaluate_structural_generalization
            if args.structure_command == "abstract":
                from .abstract_patterns import (induce_abstract_patterns, evaluate_abstract_patterns,
                                                reconstruct_masked, slot_capacity_curve, unify_slots)
                dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
                model = induce_abstract_patterns(dataset, min_support=args.min_support, max_slots=args.max_slots)
                report = evaluate_abstract_patterns(dataset, model) if dataset.get("holdout") else None
                output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                extra = {}
                if args.masked:
                    extra["masked_reconstruction"] = reconstruct_masked(dataset, model)
                if args.capacity:
                    extra["capacity_curve"] = slot_capacity_curve(dataset)
                if args.unify_threshold is not None:
                    extra["slot_unification"] = unify_slots(model, threshold=args.unify_threshold)
                print(json.dumps({"status":"induced", "patterns":len(model["patterns"]), "evaluation":report,
                                  **extra, "output":str(output), "claim_scope":model["claim_scope"]},
                                 ensure_ascii=False, indent=2))
                return 0
            if args.structure_command == "components":
                from .component_patterns import (induce_component_patterns, evaluate_component_patterns,
                                                 reconstruct_masked_component)
                dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
                model = induce_component_patterns(dataset, min_support=args.min_support,
                                                  max_slot_width=args.max_slot_width,
                                                  max_slots=args.max_slots)
                report = evaluate_component_patterns(dataset, model) if dataset.get("holdout") else None
                output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                extra = {}
                if args.masked:
                    extra["masked_reconstruction"] = reconstruct_masked_component(dataset, model)
                print(json.dumps({"status":"induced", "patterns":len(model["patterns"]), "evaluation":report,
                                  **extra, "output":str(output), "claim_scope":model["claim_scope"]},
                                 ensure_ascii=False, indent=2))
                return 0
            if args.structure_command == "train":
                dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
                model = induce_repair_grammar(dataset, max_rules=args.max_rules, min_frequency=args.min_frequency)
                report = evaluate_structural_generalization(dataset, model) if dataset.get("holdout") else None
                output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(json.dumps({"status": "induced", "rules": len(model["rules"]),
                                  "evaluation": {k: report[k] for k in ("examples", "span_f1", "exact_structure")} if report else None,
                                  "output": str(output), "claim_scope": model["claim_scope"]}, ensure_ascii=False, indent=2))
                return 0
            model = json.loads(Path(args.model).read_text(encoding="utf-8"))
            tokens = json.loads(args.tokens)
            result = parse_with_induced_grammar(tokens, model)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["status"] == "conditional" else 1
        except (ValueError, OSError) as exc:
            print(json.dumps({"status": "rejected", "error": str(exc)}, ensure_ascii=False)); return 2
    if command == "audit":
        report = audit_architecture(args.project_root)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"module_count": report["module_count"],
                          "runtime_reachable_count": report["runtime_reachable_count"],
                          "unreachable_count": report["unreachable_count"],
                          "main_count": report["main_count"], "output": str(output)},
                         ensure_ascii=False, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
