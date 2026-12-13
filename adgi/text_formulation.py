"""Safe, bounded text-to-problem formulation.

Parses a deliberately small mathematical constraint language into ADGI's
finite-domain problem IR. It is not unrestricted natural-language understanding.
"""
from __future__ import annotations
import ast
import re
from typing import Any

class TextFormulationError(ValueError):
    pass

_ALLOWED_BIN = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.Mod: "mod"}
_ALLOWED_CMP = {ast.Eq: "eq", ast.NotEq: "ne", ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge"}

def _expr(node: ast.AST, variables: set[str]) -> Any:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in variables:
            raise TextFormulationError(f"变量 {node.id!r} 未声明取值域")
        return {"var": node.id}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _expr(node.operand, variables)
        return value if isinstance(node.op, ast.UAdd) else {"sub": [0, value]}
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN:
        return {_ALLOWED_BIN[type(node.op)]: [_expr(node.left, variables), _expr(node.right, variables)]}
    raise TextFormulationError(f"不支持的表达式结构: {type(node).__name__}")

def _constraint(line: str, variables: set[str]) -> dict[str, Any]:
    try:
        tree = ast.parse(line.strip(), mode="eval").body
    except SyntaxError as exc:
        raise TextFormulationError(f"无法解析约束 {line!r}") from exc
    if not isinstance(tree, ast.Compare) or len(tree.ops) != 1 or len(tree.comparators) != 1:
        raise TextFormulationError("每条约束必须是单一比较，例如 x+y==10 或 x>y")
    op = type(tree.ops[0])
    if op not in _ALLOWED_CMP:
        raise TextFormulationError("不支持该比较运算")
    return {_ALLOWED_CMP[op]: [_expr(tree.left, variables), _expr(tree.comparators[0], variables)]}

def formulate_from_text(spec: dict[str, Any]) -> dict[str, Any]:
    """Compile explicit variable domains plus semicolon/newline-separated constraints."""
    if not isinstance(spec, dict):
        raise TextFormulationError("输入必须是对象")
    domains = spec.get("domains")
    if not isinstance(domains, dict) or not domains:
        raise TextFormulationError("必须显式提供 domains，系统不会擅自猜测未知量取值范围")
    names = set(domains)
    if any(not isinstance(n, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n) for n in names):
        raise TextFormulationError("变量名必须是安全标识符")
    raw = spec.get("text")
    if not isinstance(raw, str) or not raw.strip():
        raise TextFormulationError("text 必须包含约束描述")
    raw = raw.replace("；", ";").replace("，", ";").replace("＝", "==").replace("≤", "<=").replace("≥", ">=").replace("≠", "!=")
    # In this grammar a single '=' denotes equality; translate only standalone equals.
    raw = re.sub(r"(?<![<>=!])=(?!=)", "==", raw)
    lines = [x.strip() for x in re.split(r"[;\n]+", raw) if x.strip()]
    constraints = [_constraint(line, names) for line in lines]
    return {"problem_id": str(spec.get("problem_id", "text-formulated-problem")),
            "title": str(spec.get("title", "Text formulated finite-domain problem")),
            "variables": domains, "constraints": constraints,
            "max_assignments": spec.get("max_assignments", 1_000_000),
            "goal": spec.get("goal", "find_all_solutions"),
            "formulation": {"source_text": spec["text"], "parser": "safe_arithmetic_constraint_grammar",
                            "constraint_count": len(constraints),
                            "assumptions": ["变量域由输入明确给出", "每个分号/换行分隔项是一条独立比较约束"],
                            "unsupported": ["自由形式自然语言", "量词", "因果关系", "隐含单位与时间语义"]}}
