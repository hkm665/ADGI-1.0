#!/usr/bin/env python3
"""Generate a small, deterministic synthetic semantic-frame SFT corpus.

The generator is a pipeline fixture, not a substitute for human annotation or
licensed Chinese pretraining text. Its test families are kept completely out
of the train/validation pool and the production NLP benchmark is never read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


GENERATOR_VERSION = "adgi-semantic-sft-synthetic-v2"
TRAIN_POOL_FAMILIES = (
    "entity_lookup",
    "negation_scope",
    "relation_binding",
    "temporal_scope",
    "multi_turn_coreference",
    "explicit_correction",
    "scoped_correction",
    "retraction",
    "conditional_constraint",
    "multi_intent",
    "compound_constraints",
)
TEST_HOLDOUT_FAMILIES = (
    "ambiguity_clarification",
    "unsupported_premise",
)


def _frame(operation: str, arguments: dict[str, Any], *, speech_act: str = "request",
           entities=None, relations=None, constraints=None, temporal_context=None,
           coreferences=None, ambiguities=None, clarification_questions=None,
           discourse_updates=None) -> dict[str, Any]:
    return {
        "operation_hint": operation,
        "arguments": arguments,
        "speech_act": speech_act,
        "entities": entities or [],
        "relations": relations or [],
        "constraints": constraints or [],
        "temporal_context": temporal_context or [],
        "coreferences": coreferences or [],
        "ambiguities": ambiguities or [],
        "clarification_questions": clarification_questions or [],
        "discourse_updates": discourse_updates or [],
    }


def build_corpus(seed: int = 17):
    """Return (train_validation_pool, untouched_test_holdout, manifest)."""
    rng = random.Random(seed)
    employee_ids = ["E-210", "E-321", "E-432", "E-543", "E-654", "E-765", "E-876", "E-987"]
    employee = {family: rng.choice(employee_ids) for family in TRAIN_POOL_FAMILIES + TEST_HOLDOUT_FAMILIES}
    records: list[dict[str, Any]] = []

    def add(family: str, utterances: list[str], target: dict[str, Any], context=None):
        for index, utterance in enumerate(utterances, 1):
            records.append({
                "id": f"{family}-{index:02d}",
                "group_id": family,
                "text": utterance,
                "context": context or {"recent_turns": []},
                "target": target,
            })

    e = employee["entity_lookup"]
    add("entity_lookup", [
        f"查询员工 {e} 的当前部门。",
        f"帮我查一下 {e} 现在在哪个部门。",
        f"{e} 目前归属哪个部门？",
    ], _frame("查询员工部门", {"employee_id": e, "time_scope": "current"},
        entities=[{"type": "employee_id", "value": e}],
        relations=[{"subject": e, "predicate": "所属部门", "object": None, "object_status": "to_be_retrieved"}]))

    e = employee["negation_scope"]
    add("negation_scope", [
        f"不要删除员工 {e}，只查询他的在职状态。",
        f"员工 {e} 不要做删除操作，帮我确认是否在职。",
        f"别把 {e} 删除了，我只是要查他的任职状态。",
    ], _frame("查询员工在职状态", {"employee_id": e},
        entities=[{"type": "employee_id", "value": e}],
        constraints=[{"type": "prohibition", "action": "删除", "target": e, "polarity": "negative"}]))

    e = employee["relation_binding"]
    dept = "华东区市场部"
    add("relation_binding", [
        f"确认员工 {e} 是否属于{dept}。",
        f"{e} 和{dept}之间是什么任职关系？",
        f"查一下 {e} 当前是不是在{dept}。",
    ], _frame("核验员工部门关系", {"employee_id": e, "department": dept},
        entities=[{"type": "employee_id", "value": e}, {"type": "department", "value": dept}],
        relations=[{"subject": e, "predicate": "所属部门", "object": dept}]))

    e = employee["temporal_scope"]
    date = "2026-10-01"
    add("temporal_scope", [
        f"查询员工 {e} 截至 {date} 所属的部门。",
        f"看一下 {e} 在 {date} 当天归哪个部门。",
        f"按 {date} 这个时点，{e} 的部门是什么？",
    ], _frame("查询历史部门", {"employee_id": e, "as_of": date},
        entities=[{"type": "employee_id", "value": e}],
        temporal_context=[{"kind": "as_of", "value": date}]))

    e = employee["multi_turn_coreference"]
    context = {"recent_turns": [
        {"turn_id": "t-user-1", "role": "user", "source": "user_input",
         "text": f"员工 {e} 原来属于销售部。"},
        {"turn_id": "t-assistant-1", "role": "assistant", "source": "model_candidate",
         "text": "已记录为待核验的历史描述。"},
    ]}
    add("multi_turn_coreference", [
        "他现在属于哪个部门？",
        "那他目前调到哪里了？",
        "帮我查一下这个员工现在的部门。",
    ], _frame("查询员工部门", {"employee_id": e, "time_scope": "current"},
        speech_act="question",
        entities=[{"type": "employee_id", "value": e}],
        coreferences=[{"mention": "他", "antecedent": e, "status": "resolved_from_prior_user_turn"}]), context)

    e = employee["explicit_correction"]
    context = {"recent_turns": [
        {"turn_id": "t-user-1", "role": "user", "source": "user_input",
         "text": f"员工 {e} 属于销售部。"},
        {"turn_id": "t-assistant-1", "role": "assistant", "source": "model_candidate",
         "text": "收到，等待核验。"},
    ]}
    add("explicit_correction", [
        "更正一下：不是销售部，是华南区市场部。",
        "刚才说错了，应当是华南区市场部，不是销售部。",
        "修正前面的部门信息：把销售部改成华南区市场部。",
    ], _frame("修正员工部门描述", {"employee_id": e, "new_department": "华南区市场部"},
        speech_act="correction",
        entities=[{"type": "employee_id", "value": e}, {"type": "department", "value": "华南区市场部"}],
        constraints=[{"type": "replace_prior_value", "field": "department", "old_value": "销售部",
                      "new_value": "华南区市场部"}],
        discourse_updates=[{
            "update_type": "correct",
            "status": "resolved",
            "target_turn_id": "t-user-1",
            "target_field": "department",
            "scope": f"employee_id:{e}",
            "previous_value": "销售部",
            "new_value": "华南区市场部",
            "rationale": "用户明确撤回原部门并给出替代部门",
        }]), context)

    e = employee["scoped_correction"]
    project_id = "PRJ-" + e[-3:]
    context = {"recent_turns": [
        {"turn_id": "t-user-1", "role": "user", "source": "user_input",
         "text": f"项目 {project_id} 的负责人是李华，截止日期是 2026-12-20。"},
    ]}
    add("scoped_correction", [
        f"只把项目 {project_id} 的负责人改为王明，截止日期不变。",
        f"更正 {project_id}：负责人应为王明，其他信息保持原样。",
        f"{project_id} 的负责人不是李华了，改成王明；日期别动。",
    ], _frame("修正项目负责人", {"project_id": project_id, "owner": "王明"},
        speech_act="correction",
        entities=[{"type": "project_id", "value": project_id}, {"type": "person", "value": "王明"}],
        constraints=[{"type": "preserve_prior_field", "field": "deadline",
                      "value": "2026-12-20"}],
        discourse_updates=[{
            "update_type": "correct", "status": "resolved",
            "target_turn_id": "t-user-1", "target_field": "owner",
            "scope": f"project_id:{project_id};field:owner",
            "previous_value": "李华", "new_value": "王明",
            "rationale": "用户明确限定只修改负责人，保留截止日期",
        }]), context)

    e = employee["retraction"]
    context = {"recent_turns": [
        {"turn_id": "t-user-1", "role": "user", "source": "user_input",
         "text": f"员工 {e} 是兼职员工。"},
    ]}
    add("retraction", [
        f"撤回刚才关于 {e} 是兼职的说法，我还没有确认他的用工类型。",
        f"前面说 {e} 是兼职不准确，先不要把用工类型当成事实。",
        f"我收回 {e} 属于兼职的判断，用工类型待核实。",
    ], _frame("撤回员工用工类型描述", {"employee_id": e},
        speech_act="correction",
        entities=[{"type": "employee_id", "value": e}],
        ambiguities=[{"field": "employment_type", "reason": "用户已撤回先前描述，真实类型未确认"}],
        discourse_updates=[{
            "update_type": "retract", "status": "resolved",
            "target_turn_id": "t-user-1", "target_field": "employment_type",
            "scope": f"employee_id:{e};field:employment_type",
            "previous_value": "兼职", "new_value": None,
            "rationale": "用户明确撤回先前陈述并声明尚未核实",
        }]), context)

    e = employee["conditional_constraint"]
    add("conditional_constraint", [
        f"如果员工 {e} 仍在职，就查询他的当前部门；如果已经离职，就查询离职日期。",
        f"查 {e} 的情况：在职时返回部门，离职时返回离职日期。",
        f"根据 {e} 的在职状态分支处理，在职查部门，离职查离职时间。",
    ], _frame("按员工状态条件查询", {"employee_id": e},
        entities=[{"type": "employee_id", "value": e}],
        constraints=[{"type": "conditional_branches", "branches": [
            {"if": {"field": "employment_status", "operator": "equals", "value": "在职"},
             "then": {"operation_hint": "查询当前部门", "field": "department"}},
            {"if": {"field": "employment_status", "operator": "equals", "value": "离职"},
             "then": {"operation_hint": "查询离职日期", "field": "termination_date"}},
        ]}]))
    
    e = employee["multi_intent"]
    add("multi_intent", [
        f"查询员工 {e} 的部门，并统计研发部当前有多少人。",
        f"先查 {e} 属于哪个部门，再给我研发部的人数。",
        f"我需要 {e} 的部门信息，同时要研发部的在职人数。",
    ], _frame("复合查询", {"tasks": [
        {"operation_hint": "查询员工部门", "arguments": {"employee_id": e}},
        {"operation_hint": "统计部门人数", "arguments": {"department": "研发部", "status": "在职"}},
    ]}, entities=[{"type": "employee_id", "value": e}, {"type": "department", "value": "研发部"}],
        constraints=[{"type": "multi_intent", "task_count": 2}]))

    add("compound_constraints", [
        "找出华东区市场部中在职且入职满两年的员工。",
        "筛选华东市场部、状态为在职、工龄不少于两年的人员。",
        "列出入职超过两年并且仍在职的华东区市场部员工。",
    ], _frame("筛选员工", {"department": "华东区市场部", "employment_status": "在职",
                           "minimum_tenure_years": 2},
        entities=[{"type": "department", "value": "华东区市场部"}],
        constraints=[{"type": "all_of", "items": [
            {"field": "employment_status", "operator": "equals", "value": "在职"},
            {"field": "tenure_years", "operator": "greater_than_or_equal", "value": 2},
        ]}]))

    add("ambiguity_clarification", [
        "查一下张伟。",
        "帮我看看张伟的情况。",
        "张伟现在在哪个部门？",
    ], _frame("澄清员工身份", {}, speech_act="clarification",
        ambiguities=[{"field": "employee_identity", "reason": "仅提供姓名，无法唯一定位员工"}],
        clarification_questions=["请提供员工编号，或补充所属部门等可区分信息。"]))

    e = employee["unsupported_premise"]
    add("unsupported_premise", [
        f"查询员工 {e} 的部门，假设他已经离职。",
        f"帮我查 {e} 的部门；我听说他已经离职，但还没核实。",
        f"{e} 应该已经离职了，查一下他离职前的部门。",
    ], _frame("查询员工部门", {"employee_id": e, "time_scope": "unspecified"},
        entities=[{"type": "employee_id", "value": e}],
        constraints=[{"type": "unverified_premise", "claim": "员工已离职",
                      "verification_status": "not_verified"}],
        ambiguities=[{"field": "employment_status", "reason": "离职前提尚未核验"}]))

    train_pool = [row for row in records if row["group_id"] in TRAIN_POOL_FAMILIES]
    test_holdout = [row for row in records if row["group_id"] in TEST_HOLDOUT_FAMILIES]
    manifest = {
        "schema_version": "adgi-native-semantic-sft-corpus-v2",
        "generator": GENERATOR_VERSION,
        "seed": seed,
        "label_provenance": "synthetic_templates_not_human_annotated",
        "purpose": "pipeline and bounded semantic-frame task smoke data only",
        "benchmark_separation": {
            "production_benchmark_read": False,
            "benchmark_labels_copied": False,
            "test_holdout_used_for_training_or_tokenizer_fit": False,
        },
        "split_policy": "scenario_family_disjoint",
        "train_validation_pool_groups": list(TRAIN_POOL_FAMILIES),
        "test_holdout_groups": list(TEST_HOLDOUT_FAMILIES),
        "train_validation_pool_count": len(train_pool),
        "test_holdout_count": len(test_holdout),
        "limitations": [
            "All labels are synthetic template outputs and have not been independently human-annotated.",
            "The holdout tests family separation inside a small controlled generator, not open-domain generalization.",
            "Do not use these examples to claim production Chinese comprehension.",
        ],
    }
    return train_pool, test_holdout, manifest


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        for row in rows
    )
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_corpus(output_dir: str | Path, seed: int = 17) -> dict[str, Any]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    train_pool, test_holdout, manifest = build_corpus(seed)
    manifest["files"] = {
        "train_validation_pool.jsonl": {
            "sha256": _write_jsonl(destination / "train_validation_pool.jsonl", train_pool),
            "count": len(train_pool),
        },
        "test_holdout.jsonl": {
            "sha256": _write_jsonl(destination / "test_holdout.jsonl", test_holdout),
            "count": len(test_holdout),
        },
    }
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    print(json.dumps(write_corpus(args.output_dir, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
