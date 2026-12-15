"""Safe user-defined operators with static validation and bounded composition.

Definitions are declarative expressions, never Python source. Evaluation walks
an approved AST and enforces call-depth, step, and numeric bounds.
"""
from __future__ import annotations
import ast, math
from dataclasses import dataclass
from typing import Any

class OperatorProgrammingError(ValueError):
    pass

_ALLOWED_BIN = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_ALLOWED_CMP = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
_ALLOWED_UNARY = (ast.UAdd, ast.USub, ast.Not)
_BUILTINS = {"abs": 1, "min": None, "max": None, "round": None}

@dataclass(frozen=True)
class CompiledOperator:
    name: str
    parameters: tuple[str, ...]
    tree: ast.Expression
    description: str = ""

class OperatorProgram:
    def __init__(self, definitions: list[dict[str, Any]], *, max_depth: int = 32, max_steps: int = 10000):
        if not isinstance(definitions, list) or not definitions:
            raise OperatorProgrammingError("operators must be a non-empty list")
        if not 1 <= max_depth <= 128 or not 1 <= max_steps <= 1_000_000:
            raise OperatorProgrammingError("resource limits out of range")
        self.max_depth, self.max_steps = max_depth, max_steps
        self.operators: dict[str, CompiledOperator] = {}
        for i, item in enumerate(definitions):
            if not isinstance(item, dict): raise OperatorProgrammingError(f"operators[{i}] must be an object")
            name, params, source = item.get("name"), item.get("parameters"), item.get("expression")
            if not isinstance(name, str) or not name.isidentifier() or name in self.operators or name in _BUILTINS:
                raise OperatorProgrammingError(f"operators[{i}].name must be a unique identifier")
            if not isinstance(params, list) or not params or any(not isinstance(p, str) or not p.isidentifier() for p in params) or len(set(params)) != len(params):
                raise OperatorProgrammingError(f"operator {name}: parameters must be unique identifiers")
            if not isinstance(source, str) or not source.strip() or len(source) > 2000:
                raise OperatorProgrammingError(f"operator {name}: expression must be non-empty text <= 2000 chars")
            try: tree = ast.parse(source, mode="eval")
            except SyntaxError as exc: raise OperatorProgrammingError(f"operator {name}: invalid expression: {exc.msg}") from exc
            self.operators[name] = CompiledOperator(name, tuple(params), tree, str(item.get("description", "")))
        self._validate_all()

    def _validate_all(self) -> None:
        graph: dict[str, set[str]] = {}
        for name, op in self.operators.items():
            calls: set[str] = set()
            self._validate_node(op.tree.body, set(op.parameters), name, calls)
            graph[name] = calls
        visiting, visited = set(), set()
        def visit(name: str):
            if name in visiting: raise OperatorProgrammingError(f"recursive operator cycle detected at {name}")
            if name in visited: return
            visiting.add(name)
            for dep in graph[name]: visit(dep)
            visiting.remove(name); visited.add(name)
        for name in graph: visit(name)

    def _validate_node(self, node: ast.AST, params: set[str], owner: str, calls: set[str]) -> None:
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float, bool) or (isinstance(node.value, float) and not math.isfinite(node.value)):
                raise OperatorProgrammingError(f"{owner}: only finite numeric/boolean literals are allowed")
            return
        if isinstance(node, ast.Name):
            if node.id not in params: raise OperatorProgrammingError(f"{owner}: unknown variable {node.id!r}")
            return
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN:
            self._validate_node(node.left, params, owner, calls); self._validate_node(node.right, params, owner, calls); return
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
            self._validate_node(node.operand, params, owner, calls); return
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _ALLOWED_CMP and len(node.comparators) == 1:
            self._validate_node(node.left, params, owner, calls); self._validate_node(node.comparators[0], params, owner, calls); return
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)) and len(node.values) >= 2:
            for x in node.values: self._validate_node(x, params, owner, calls)
            return
        if isinstance(node, ast.IfExp):
            for x in (node.test, node.body, node.orelse): self._validate_node(x, params, owner, calls)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fname = node.func.id
            if fname in _BUILTINS:
                arity = _BUILTINS[fname]
                if arity is not None and len(node.args) != arity: raise OperatorProgrammingError(f"{owner}: {fname} expects {arity} argument(s)")
                if fname in {"min", "max"} and len(node.args) < 1: raise OperatorProgrammingError(f"{fname} expects at least one argument")
                if fname == "round" and not 1 <= len(node.args) <= 2: raise OperatorProgrammingError("round expects one or two arguments")
            elif fname in self.operators:
                target = self.operators[fname]
                if len(node.args) != len(target.parameters): raise OperatorProgrammingError(f"{owner}: {fname} expects {len(target.parameters)} arguments")
                calls.add(fname)
            else: raise OperatorProgrammingError(f"{owner}: function {fname!r} is not registered")
            for x in node.args: self._validate_node(x, params, owner, calls)
            return
        raise OperatorProgrammingError(f"{owner}: forbidden expression node {type(node).__name__}")

    def _eval(self, node: ast.AST, env: dict[str, Any], depth: int, budget: list[int]) -> Any:
        budget[0] -= 1
        if budget[0] < 0: raise OperatorProgrammingError("execution step budget exceeded")
        if depth > self.max_depth: raise OperatorProgrammingError("operator call depth exceeded")
        if isinstance(node, ast.Constant): return node.value
        if isinstance(node, ast.Name): return env[node.id]
        if isinstance(node, ast.BinOp):
            a, b = self._eval(node.left, env, depth, budget), self._eval(node.right, env, depth, budget)
            if isinstance(node.op, ast.Add): out = a + b
            elif isinstance(node.op, ast.Sub): out = a - b
            elif isinstance(node.op, ast.Mult): out = a * b
            elif isinstance(node.op, ast.Div): out = a / b
            elif isinstance(node.op, ast.FloorDiv): out = a // b
            elif isinstance(node.op, ast.Mod): out = a % b
            else:
                if abs(b) > 10000: raise OperatorProgrammingError("exponent magnitude exceeds 10000")
                out = a ** b
            return self._bounded(out)
        if isinstance(node, ast.UnaryOp):
            v = self._eval(node.operand, env, depth, budget)
            return +v if isinstance(node.op, ast.UAdd) else (-v if isinstance(node.op, ast.USub) else not bool(v))
        if isinstance(node, ast.Compare):
            a, b = self._eval(node.left, env, depth, budget), self._eval(node.comparators[0], env, depth, budget)
            op = node.ops[0]
            return {ast.Eq: lambda: a == b, ast.NotEq: lambda: a != b, ast.Lt: lambda: a < b, ast.LtE: lambda: a <= b, ast.Gt: lambda: a > b, ast.GtE: lambda: a >= b}[type(op)]()
        if isinstance(node, ast.BoolOp):
            vals = [bool(self._eval(x, env, depth, budget)) for x in node.values]
            return all(vals) if isinstance(node.op, ast.And) else any(vals)
        if isinstance(node, ast.IfExp): return self._eval(node.body if self._eval(node.test, env, depth, budget) else node.orelse, env, depth, budget)
        if isinstance(node, ast.Call):
            name = node.func.id; args = [self._eval(x, env, depth, budget) for x in node.args]
            if name == "abs": out = abs(args[0])
            elif name == "min": out = min(args)
            elif name == "max": out = max(args)
            elif name == "round": out = round(*args)
            else:
                op = self.operators[name]
                out = self._eval(op.tree.body, dict(zip(op.parameters, args)), depth + 1, budget)
            return self._bounded(out)
        raise OperatorProgrammingError("internal evaluator encountered forbidden node")

    @staticmethod
    def _bounded(value: Any) -> Any:
        if type(value) not in (int, float, bool): raise OperatorProgrammingError("operator result must be numeric or boolean")
        if isinstance(value, float) and not math.isfinite(value): raise OperatorProgrammingError("non-finite numeric result")
        if isinstance(value, int) and value.bit_length() > 4096: raise OperatorProgrammingError("integer result exceeds 4096 bits")
        if isinstance(value, float) and abs(value) > 1e300: raise OperatorProgrammingError("numeric result exceeds magnitude limit")
        return value

    def execute(self, name: str, *args: Any) -> Any:
        if name not in self.operators: raise OperatorProgrammingError(f"unknown operator {name!r}")
        op = self.operators[name]
        if len(args) != len(op.parameters): raise OperatorProgrammingError(f"{name} expects {len(op.parameters)} arguments")
        if any(type(x) not in (int, float, bool) for x in args): raise OperatorProgrammingError("arguments must be numeric or boolean")
        try: return self._bounded(self._eval(op.tree.body, dict(zip(op.parameters, args)), 1, [self.max_steps]))
        except (ArithmeticError, OverflowError, TypeError) as exc: raise OperatorProgrammingError(f"operator execution failed: {exc}") from exc

    def describe(self) -> list[dict[str, Any]]:
        return [{"name": x.name, "parameters": list(x.parameters), "expression": ast.unparse(x.tree), "description": x.description} for x in self.operators.values()]
