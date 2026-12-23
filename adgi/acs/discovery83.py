"""Autonomous structure discovery: candidates are *built*, then judged, and nothing is told.

The discoverer gets rows ``(x1, x2, y, z)`` and nothing else. It is not told the relation, the
number of relevant variables, or that a relation exists at all. It builds candidate functions from
primitives by composition, prices each one by description length plus the cost of the errors it
makes, and then picks. The selection rule is the only thing that varies between arms.

Two design choices are load-bearing and should be read as claims:

* **Candidates are constructed, not looked up.** The space is the closure of ``{x1, x2, z, 0, 1}``
  under unary negation and four binary operators up to depth two, de-duplicated by truth table. The
  target relation is not privileged in that construction; it is one of many reachable functions.
* **Description length is charged per operator.** A one-operator answer is cheaper than a
  four-operator equivalent, which is the only thing standing between MDL and the "memorise the
  table" solution.

What the discoverer is deliberately *not* allowed to do: read the generator, import it, or see the
labels of the evaluation set. ``prior_audit83`` checks the first two mechanically.
"""
from __future__ import annotations

import dataclasses
import functools
import itertools
import math

DOMAIN = tuple(itertools.product((0, 1), (0, 1), (0, 1)))   # (x1, x2, z)
VARIABLES = ("x1", "x2", "z")

OPS = {
    "and": lambda a, b: a & b,
    "or": lambda a, b: a | b,
    "xor": lambda a, b: a ^ b,
    "nand": lambda a, b: 1 - (a & b),
    "nor": lambda a, b: 1 - (a | b),
    "not": lambda a: 1 - a,
}


@dataclasses.dataclass(frozen=True)
class Expression:
    """A tiny program. ``args`` empty means an atom."""

    op: str
    args: tuple = ()
    variable: str | None = None
    constant: int | None = None

    def evaluate(self, row) -> int:
        if self.variable is not None:
            return int(getattr(row, self.variable))
        if self.constant is not None:
            return self.constant
        values = [a.evaluate(row) for a in self.args]
        if self.op == "not":
            return int(OPS["not"](values[0]))
        return int(OPS[self.op](values[0], values[1]))

    @property
    def depth(self) -> int:
        if not self.args:
            return 0
        return 1 + max(a.depth for a in self.args)

    @property
    def size(self) -> int:
        return 1 + sum(a.size for a in self.args)

    @property
    def description_bits(self) -> float:
        """Atoms cost 2 bits (which variable), constants 1 bit, each operator 1 bit."""
        if self.variable is not None:
            return 2.0
        if self.constant is not None:
            return 1.0
        return 1.0 + sum(a.description_bits for a in self.args)

    def render(self) -> str:
        if self.variable is not None:
            return self.variable
        if self.constant is not None:
            return str(self.constant)
        return f"{self.op}({', '.join(a.render() for a in self.args)})"

    def truth_table(self) -> tuple:
        return tuple(self.evaluate(_Row(*cell)) for cell in DOMAIN)


@dataclasses.dataclass(frozen=True)
class _Row:
    """Bare cell, so candidate evaluation does not depend on the observation dataclass."""

    x1: int
    x2: int
    z: int
    y: int = 0


def atoms() -> list[Expression]:
    return [Expression("atom", variable=v) for v in VARIABLES] + \
           [Expression("const", constant=0), Expression("const", constant=1)]


FULL = 0xFF
_TABLES = {
    "x1": 0b11110000,
    "x2": 0b11001100,
    "z":  0b10101010,
}
_BIN = {
    "and": lambda a, b: a & b,
    "or": lambda a, b: a | b,
    "xor": lambda a, b: a ^ b,
    "nand": lambda a, b: FULL & ~(a & b),
    "nor": lambda a, b: FULL & ~(a | b),
}


def _atom(variable):
    return Expression("atom", variable=variable)


def _const(value):
    return Expression("const", constant=value)


@functools.lru_cache(maxsize=8)
def build_candidates(max_depth: int = 2) -> tuple:
    """Closure under composition, built as 8-bit truth tables and de-duplicated by table.

    Tables are integers over the eight cells of ``(x1, x2, z)``, so composition is one bitwise
    operation instead of eight recursive evaluations. The cheapest description of each function is
    what survives; that is what makes the space both finite and honest about complexity.
    """
    atoms = [( _TABLES[v], _atom(v)) for v in VARIABLES] + [(0, _const(0)), (FULL, _const(1))]
    level1: dict[int, tuple] = {}
    pool1 = list(atoms) + [(FULL & ~t, Expression("not", (e,))) for t, e in atoms]
    for table, expr in pool1:
        cost = expr.description_bits
        if table not in level1 or cost < level1[table][0]:
            level1[table] = (cost, expr)

    levels = [level1]
    current = level1
    for _depth in range(max_depth):
        nxt: dict[int, tuple] = {}
        items = list(current.items())
        for t1, (c1, e1) in items:
            for t2, (c2, e2) in items:
                for op, fn in _BIN.items():
                    table = fn(t1, t2)
                    cost = c1 + c2 + 1.0
                    if table not in nxt or cost < nxt[table][0]:
                        nxt[table] = (cost, Expression(op, (e1, e2)))
        for table, (cost, expr) in nxt.items():
            if table not in current or cost < current[table][0]:
                current[table] = (cost, expr)
        levels.append(nxt)

    merged: dict[int, tuple] = {}
    for level in levels:
        for table, (cost, expr) in level.items():
            if table not in merged or cost < merged[table][0]:
                merged[table] = (cost, expr)
    return tuple(sorted((expr for _cost, expr in merged.values()),
                        key=lambda e: (e.description_bits, e.render())))


def accuracy(expression: Expression, rows) -> float:
    if not rows:
        return 0.0
    return sum(1 for r in rows if expression.evaluate(r) == r.y) / len(rows)


def _entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def orient(expression: Expression, rows) -> tuple:
    """Pick the polarity that fits better, and charge one bit for having to say so.

    Without this the coder is broken in a way that is easy to miss: a structure and its negation
    have *identical* entropy (0.03 and 0.97 are equally compressible), so MDL is indifferent between
    "the answer is h" and "the answer is not h" and breaks the tie on description length alone. On a
    conjunction that means the discoverer can confidently report a rule that is wrong everywhere.
    The polarity bit makes the correct orientation strictly cheaper, which is what a real code does.
    """
    n = len(rows)
    errors = sum(1 for r in rows if expression.evaluate(r) != r.y)
    if n and errors * 2 > n:
        return Expression("not", (expression,)), n - errors, True
    return expression, errors, False


def total_bits(expression: Expression, rows) -> dict:
    """L(h) + L(D | h), with errors coded at their empirical entropy and polarity paid for."""
    n = len(rows)
    oriented, errors, flipped = orient(expression, rows)
    p = (errors + 0.5) / (n + 1.0)
    data_bits = n * _entropy(p) + 0.5 * math.log2(max(n, 2))     # entropy code + count
    structure_bits = expression.description_bits + (1.0 if flipped else 0.0)
    return {"structure_bits": structure_bits, "data_bits": data_bits,
            "total_bits": structure_bits + data_bits, "errors": errors,
            "accuracy": 1 - errors / n if n else 0.0,
            "expression": oriented, "flipped": flipped}


BASE_RATE_MARGIN = 0.05


def base_rate(rows) -> float:
    if not rows:
        return 0.5
    ones = sum(r.y for r in rows)
    return max(ones, len(rows) - ones) / len(rows)


@dataclasses.dataclass
class Discovery:
    arm: str
    expression: Expression | None
    abstained: bool
    reason: str
    train_accuracy: float
    validation_accuracy: float
    structure_bits: float
    total_bits: float
    evaluated: int

    def predict(self, row) -> int:
        if self.expression is None:
            return 0
        return self.expression.evaluate(row)


def discover(train, validation=None, *, arm: str = "F", budget: int = 200,
             max_depth: int = 2, seed: int = 0) -> Discovery:
    """One entry point, six arms. Budget is counted in candidate evaluations, not in seconds.

    Arms:
        A  no structure at all (majority of the training set)
        B  random sample of candidates, best training accuracy
        C  fixed rule: best training accuracy among one-operator candidates only
        D  compression only: minimise the data term, complexity free
        E  prediction only: maximise training accuracy
        F  autonomous: minimise L(h)+L(D|h), then validate, and abstain if inconclusive
    """
    import random

    validation = list(validation or [])
    if arm == "A":
        majority = 1 if sum(r.y for r in train) * 2 >= len(train) else 0
        expr = Expression("const", constant=majority)
        return Discovery("A", expr, False, "no structure: majority class", accuracy(expr, train),
                         accuracy(expr, validation) if validation else float("nan"),
                         expr.description_bits, float("nan"), 0)

    pool = list(build_candidates(max_depth))
    rng = random.Random(9000 + seed)
    if arm == "C":
        pool = [e for e in pool if e.depth <= 1]
    if arm == "B":
        rng.shuffle(pool)
    pool = pool[:budget]

    scored = [(total_bits(e, train)["expression"], total_bits(e, train)) for e in pool]
    if not scored:
        return Discovery(arm, None, True, "no candidates", 0.0, 0.0, 0.0, float("nan"), 0)

    if arm == "D":
        # "compression" read literally: only the data term is priced, complexity is free
        best = min(scored, key=lambda pair: (pair[1]["data_bits"], pair[0].size))
    elif arm in ("B", "E"):
        best = min(scored, key=lambda pair: (-pair[1]["accuracy"], pair[0].description_bits))
    elif arm in ("C", "F"):
        best = min(scored, key=lambda pair: (pair[1]["total_bits"], pair[0].size))
    else:
        raise ValueError(arm)

    expr, stats = best
    val_acc = accuracy(expr, validation) if validation else float("nan")
    abstained = False
    reason = "selected by " + {"B": "random+fit", "C": "fixed simplicity", "D": "data term only",
                               "E": "fit only", "F": "MDL + validation"}[arm]
    if arm == "F" and validation:
        floor = base_rate(validation) + BASE_RATE_MARGIN
        if val_acc <= floor:
            abstained = True
            reason += f"; validation {val_acc:.3f} <= floor {floor:.3f}, no usable structure"

    return Discovery(arm, None if abstained else expr, abstained, reason,
                     stats["accuracy"], val_acc, stats["structure_bits"], stats["total_bits"],
                     len(scored))


def structure_signature(expression: Expression | None) -> dict:
    """What the discoverer would hand to another mechanism: a function, not a file."""
    if expression is None:
        return {"abstained": True}
    table = {f"{a}{b}": expression.evaluate(_Row(a, b, 0)) for a, b in
             ((0, 0), (0, 1), (1, 0), (1, 1))}
    return {"render": expression.render(), "depth": expression.depth,
            "size": expression.size, "table": table,
            "uses_z": "z" in expression.render()}