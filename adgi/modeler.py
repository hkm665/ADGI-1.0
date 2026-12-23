"""Conservative natural-language-to-Problem-DSL modeler.

This is a deterministic, rule-based parser for one explicitly documented
counter-problem family. It refuses ambiguous or unsupported text rather than
inventing missing facts.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from typing import Any


class ModelingError(ValueError):
    pass

_NUM = r"(-?\d+)"
_PATTERNS = [
    re.compile(rf"(?:从|由)\s*{_NUM}\s*(?:开始|起步|出发)[，,。\s]*(?:每次|每一步)\s*(增加|加上|加)\s*(\d+)\s*(?:，|,|并)?\s*(?:(?:直到|直至)(?:达到)?|达到|目标(?:是|为)?)\s*{_NUM}"),
    re.compile(rf"(?:初始值|起始值)\s*(?:是|为|=)\s*{_NUM}[，,。\s]*(?:每次|每一步)\s*(增加|加上|加|减少|减去|减)\s*(\d+)\s*(?:，|,|并)?\s*(?:(?:直到|直至)(?:达到)?|达到|目标(?:是|为)?)\s*{_NUM}"),
]



_PAIR_RE = re.compile(
    r"初始(?:值)?\s*[：:]?\s*x\s*=\s*(-?\d+)\s*[，,、]\s*y\s*=\s*(-?\d+)"
    r".{0,30}?(?:每步|每次)\s*x\s*(增加|加|减少|减)\s*(\d+)\s*[，,、和及]+\s*y\s*(增加|加|减少|减)\s*(\d+)"
    r".{0,30}?(?:目标|直到)(?:值)?\s*[：:]?\s*x\s*=\s*(-?\d+)\s*[，,、和及]+\s*y\s*=\s*(-?\d+)"
)

def _model_two_variables(text: str) -> dict[str, Any] | None:
    match = _PAIR_RE.search(text)
    if not match:
        return None
    x0, y0, xv, xd, yv, yd, xt, yt = match.groups()
    x0, y0, xd, yd, xt, yt = map(int, (x0, y0, xd, yd, xt, yt))
    if xd <= 0 or yd <= 0:
        raise ModelingError("两个变量的每步变化量必须为正整数。")
    xs = xd if xv in {"增加", "加"} else -xd
    ys = yd if yv in {"增加", "加"} else -yd
    def steps_for(start: int, step: int, target: int, name: str) -> int:
        distance = target - start
        if distance == 0: return 0
        if distance * step < 0:
            raise ModelingError(f"变量 {name} 的变化方向与目标方向矛盾。")
        if distance % step:
            raise ModelingError(f"变量 {name} 的目标不能由固定步长精确到达。")
        return distance // step
    nx, ny = steps_for(x0, xs, xt, "x"), steps_for(y0, ys, yt, "y")
    if nx != ny:
        raise ModelingError(f"x 需要 {nx} 步、y 需要 {ny} 步；当前模型要求两个变量同步更新，无法同时到达目标。")
    def effect(var: str, step: int):
        op = "add" if step > 0 else "sub"
        return {"var": var, "value": {op: [{"var": var}, abs(step)]}}
    def pre(var: str, target: int, step: int):
        return {"lt" if step > 0 else "gt": [{"var": var}, target]}
    return {
        "problem_id": f"nl.pair.{x0}.{y0}.{xs}.{ys}.{xt}.{yt}",
        "title": f"双变量同步变化：x从{x0}到{xt}，y从{y0}到{yt}",
        "state_schema": {"x": {"type": "int", "min": min(x0, xt), "max": max(x0, xt)}, "y": {"type": "int", "min": min(y0, yt), "max": max(y0, yt)}},
        "initial_state": {"x": x0, "y": y0},
        "goal": {"and": [{"eq": [{"var": "x"}, xt]}, {"eq": [{"var": "y"}, yt]}]},
        "operators": [{"name": "synchronous_update", "description": f"同步更新 x {xs:+d}、y {ys:+d}", "precondition": {"and": [pre("x", xt, xs), pre("y", yt, ys)]}, "effects": [effect("x", xs), effect("y", ys)]}],
        "search": {"max_depth": max(1, nx), "max_nodes": max(100, nx * 10 + 10), "strategy": "breadth_first"},
        "model_provenance": {"method": "deterministic_pattern_rule", "recognized_family": "synchronous_two_integer_variables", "source_text": text, "assumptions": ["x/y为整数", "每一步同时更新两个变量", "变化量固定", "两个目标必须在同一步到达"], "unparsed_context": "其他上下文未参与建模", "confidence": "high_within_recognized_template", "requires_user_confirmation": True}
    }



_CHOICE_RE = re.compile(
    r"初始(?:值)?\s*[：:]?\s*x\s*=\s*(-?\d+)\s*[，,、]\s*y\s*=\s*(-?\d+)"
    r".{0,30}?(?:每步|每次)\s*(?:可选择|可以选择|任选|选择)\s*x\s*(增加|加)\s*(\d+)\s*(?:或|或者)\s*y\s*(增加|加)\s*(\d+)"
    r".{0,40}?(?:目标|直到)(?:值)?\s*[：:]?\s*x\s*=\s*(-?\d+)\s*[，,、和及]+\s*y\s*=\s*(-?\d+)"
    r"(?:.{0,30}?(?:约束|始终满足)\s*[：:]?\s*x\s*\+\s*y\s*(<=|≤|小于等于)\s*(-?\d+))?"
)

def _model_selectable_actions(text: str) -> dict[str, Any] | None:
    match = _CHOICE_RE.search(text)
    if not match: return None
    x0, y0, xv, xd, yv, yd, xt, yt, relation, limit = match.groups()
    x0, y0, xd, yd, xt, yt = map(int, (x0, y0, xd, yd, xt, yt))
    if xd <= 0 or yd <= 0: raise ModelingError("动作变化量必须为正整数。")
    if xv not in {"增加", "加"} or yv not in {"增加", "加"}:
        raise ModelingError("当前可选择动作模板仅支持明确的正向增加动作。")
    if xt < x0 or yt < y0 or (xt-x0) % xd or (yt-y0) % yd:
        raise ModelingError("目标值与动作步长不兼容，无法形成精确整数步问题。")
    cap = int(limit) if limit is not None else None
    if cap is not None and x0 + y0 > cap: raise ModelingError("初始状态已违反给定约束。")
    invariants = []
    if cap is not None: invariants.append({"le": [{"add": [{"var":"x"},{"var":"y"}]}, cap]})
    ops = [
        {"name":"increase_x", "description":f"x增加{xd}", "precondition":{"lt":[{"var":"x"},xt]}, "effects":[{"var":"x","value":{"add":[{"var":"x"},xd]}}]},
        {"name":"increase_y", "description":f"y增加{yd}", "precondition":{"lt":[{"var":"y"},yt]}, "effects":[{"var":"y","value":{"add":[{"var":"y"},yd]}}]},
    ]
    if cap is not None:
        # Invariant filtering occurs after each candidate transition in the DSL kernel.
        pass
    return {
        "problem_id":f"nl.choice.{x0}.{y0}.{xd}.{yd}.{xt}.{yt}.{cap}",
        "title":f"多变量可选择动作：x到{xt}，y到{yt}",
        "state_schema":{"x":{"type":"int","min":x0,"max":xt},"y":{"type":"int","min":y0,"max":yt}},
        "initial_state":{"x":x0,"y":y0},
        "goal":{"and":[{"eq":[{"var":"x"},xt]},{"eq":[{"var":"y"},yt]}]},
        "invariants":invariants,
        "operators":ops,
        "search":{"max_depth":(xt-x0)//xd+(yt-y0)//yd,"max_nodes":10000,"strategy":"breadth_first"},
        "model_provenance":{"method":"deterministic_pattern_rule","recognized_family":"selectable_multi_variable_integer_actions","source_text":text,"assumptions":["每一步从明确列出的动作中选择一个","动作变化量固定","变量为整数","目标必须精确到达"] + ([f"每一步均满足 x+y<={cap}"] if cap is not None else []),"confidence":"high_within_recognized_template","requires_user_confirmation":True}
    }

def model_text(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ModelingError("输入为空；请提供明确的初始值、每步变化量和目标值。")
    normalized = re.sub(r"\s+", " ", text.strip())
    selectable = _model_selectable_actions(normalized)
    if selectable is not None:
        return selectable
    # Wording that merely lists two changes does not establish whether they
    # happen simultaneously or are alternatives; never choose silently.
    if re.search(r"(?:每步|每次).{0,20}x.{0,12}(?:增加|加).{0,20}(?:和|以及|并且).{0,12}y.{0,12}(?:增加|加)", normalized):
        raise ModelingError("动作语义有歧义：无法判断 x/y 是同步变化还是二选一。请明确写‘同时增加’或‘可选择 x 增加……或 y 增加……’。")
    paired = _model_two_variables(normalized)
    if paired is not None:
        return paired
    match = None
    pattern_index = None
    for i, pattern in enumerate(_PATTERNS):
        match = pattern.search(normalized)
        if match:
            pattern_index = i
            break
    if not match:
        raise ModelingError(
            "当前建模器无法可靠识别该问题。当前仅支持明确描述的整数计数问题："
            "初始值、每次固定增加/减少量、目标值。不会猜测缺失条件。"
        )
    if pattern_index == 0:
        start_s, verb, delta_s, target_s = match.groups()
    else:
        start_s, verb, delta_s, target_s = match.groups()
    start, delta, target = int(start_s), int(delta_s), int(target_s)
    if delta <= 0:
        raise ModelingError("每步变化量必须是正整数；方向由‘增加/减少’决定。")
    increasing = verb in {"增加", "加上", "加"}
    signed = delta if increasing else -delta
    distance = target - start
    if distance == 0:
        steps = 0
    elif distance * signed < 0:
        raise ModelingError("变化方向与目标方向矛盾，无法形成单调计数问题模型。")
    elif distance % signed != 0:
        raise ModelingError("目标值不能由给定的固定步长精确到达；需要补充允许的停止/越界规则。")
    else:
        steps = distance // signed
    low, high = min(start, target), max(start, target)
    name = "increase_by_delta" if increasing else "decrease_by_delta"
    expr = {"add": [{"var": "x"}, delta]} if increasing else {"sub": [{"var": "x"}, delta]}
    pre = {"lt": [{"var": "x"}, target]} if increasing else {"gt": [{"var": "x"}, target]}
    spec = {
        "problem_id": f"nl.counter.{start}.{signed}.{target}",
        "title": f"整数计数问题：从{start}到{target}，每步{'增加' if increasing else '减少'}{delta}",
        "state_schema": {"x": {"type": "int", "min": low, "max": high}},
        "initial_state": {"x": start},
        "goal": {"eq": [{"var": "x"}, target]},
        "operators": [{"name": name, "description": f"将 x {'增加' if increasing else '减少'} {delta}", "precondition": pre, "effects": [{"var": "x", "value": expr}]}],
        "search": {"max_depth": max(1, steps), "max_nodes": max(100, steps * 10 + 10), "strategy": "breadth_first"},
        "model_provenance": {
            "method": "deterministic_pattern_rule",
            "recognized_family": "bounded_integer_counter",
            "source_text": text,
            "assumptions": ["整数状态", "每步固定变化量", "单调变化", "必须精确到达目标"],
            "unparsed_context": "其余自然语言上下文未参与建模",
            "confidence": "high_within_recognized_template",
            "requires_user_confirmation": True,
        },
    }
    return spec



_AMBIGUOUS_PAIR_RE = re.compile(
    r"初始(?:值)?\s*[：:]?\s*x\s*=\s*(-?\d+)\s*[，,、]\s*y\s*=\s*(-?\d+)"
    r".{0,30}?(?:每步|每次)\s*x\s*(增加|加)\s*(\d+)\s*(?:和|以及|并且)\s*y\s*(增加|加)\s*(\d+)"
    r".{0,30}?(?:目标|直到)(?:值)?\s*[：:]?\s*x\s*=\s*(-?\d+)\s*[，,、和及]+\s*y\s*=\s*(-?\d+)"
)

def model_candidates(text: str) -> dict[str, Any]:
    """Return validated competing DSL candidates where wording permits alternatives.

    This is not probabilistic language understanding: candidates are generated
    only for one explicit, recognized two-variable ambiguity pattern.
    """
    normalized = re.sub(r"\s+", " ", text.strip()) if isinstance(text, str) else ""
    match = _AMBIGUOUS_PAIR_RE.search(normalized)
    if not match:
        spec = model_text(text)
        from .dsl import compile_spec
        compile_spec(spec)
        return {"status": "single_interpretation", "source_text": text,
                "candidates": [{"candidate_id": "candidate_1", "interpretation": "recognized_explicit_model",
                                "assumptions": spec.get("model_provenance", {}).get("assumptions", []),
                                "requires_user_confirmation": True, "spec": spec}],
                "rejected_candidates": []}

    x0, y0, xv, xd, yv, yd, xt, yt = match.groups()
    prefix = normalized[:match.start()]
    suffix = normalized[match.end():]
    common = f"初始 x={x0}，y={y0}；"
    target = f"；目标 x={xt}，y={yt}"
    variants = [
        ("synchronous", common + f"每步 x {xv}{xd}，y {yv}{yd}" + target + suffix,
         "每一步同时更新 x 和 y"),
        ("selectable", common + f"每步可选择 x {xv}{xd} 或 y {yv}{yd}" + target + suffix,
         "每一步只选择 x 或 y 中的一个动作"),
    ]
    candidates, rejected = [], []
    from .dsl import compile_spec
    for interpretation, candidate_text, explanation in variants:
        try:
            spec = model_text(candidate_text)
            compile_spec(spec)
            provenance = spec.setdefault("model_provenance", {})
            provenance["source_text"] = text
            provenance["candidate_interpretation"] = interpretation
            provenance["assumptions"] = list(provenance.get("assumptions", [])) + [explanation]
            provenance["requires_user_confirmation"] = True
            candidates.append({"candidate_id": f"candidate_{len(candidates)+1}",
                               "interpretation": interpretation, "difference": explanation,
                               "assumptions": provenance["assumptions"],
                               "requires_user_confirmation": True, "spec": spec})
        except (ModelingError, ValueError) as exc:
            rejected.append({"interpretation": interpretation, "reason": str(exc)})
    if not candidates:
        raise ModelingError("所有候选解释均未通过 DSL 校验：" + "; ".join(x["reason"] for x in rejected))
    return {"status": "ambiguous_multiple_candidates" if len(candidates) > 1 else "only_one_candidate_survived",
            "source_text": text, "candidates": candidates, "rejected_candidates": rejected,
            "selection_policy": "不得自动选择；必须由用户确认语义，内部可执行性不代表原文语义真实。"}

def main() -> None:
    parser = argparse.ArgumentParser(description="Conservative ADGI natural-language problem modeler")
    parser.add_argument("text", help="Problem text in a supported counter template")
    parser.add_argument("--output", default="artifacts/modeled_problem.json")
    parser.add_argument("--candidates", action="store_true", help="emit validated competing interpretations for supported ambiguous wording")
    args = parser.parse_args()
    try:
        if args.candidates:
            spec = model_candidates(args.text)
        else:
            spec = model_text(args.text)
            # Compile before writing: malformed generated DSL must never be emitted.
            from .dsl import compile_spec
            compile_spec(spec)
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary = spec.get("status", spec.get("title", "candidate")) if isinstance(spec, dict) else "candidate"
        print(f"已生成候选问题模型：{path}\n状态：{summary}\n注意：这是模板识别结果，使用前需确认假设与模型。")
    except (ModelingError, ValueError) as exc:
        parser.exit(2, f"建模未完成：{exc}\n")


if __name__ == "__main__":
    main()
