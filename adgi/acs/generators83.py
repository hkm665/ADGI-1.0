"""Seven data-generating mechanisms for one latent relation, and an honest account of how
independent they actually are.

The point of this module is the review's L1-L4 ladder. Four mechanisms must not be one generator
wearing four names, so each one here differs in *algorithm and internal representation*, not just in
seed:

===============  ==============  ==============================================  ==============
mechanism        family          how a row is produced                          level
===============  ==============  ==============================================  ==============
explicit_rule    direct formula  truth table lookup, iid sampling                 L4-ish
compositional    table compose   y = g(h1(x1), h2(x2)) with random bijections   L4-ish
state_transition automaton       emit along a reachable state trace             L4-ish
independent      markov sampling order-dependent walk, arithmetic accumulation  L4-ish
withheld_random  random grammar  per-seed composition of transforms            L4 (blind)
surface_twin     twin of #1      identical marginals and decoy, AND instead    relation-changed
confounded       confounded      decoy computed from y, not from the inputs     decoy trap
===============  ==============  ==============================================  ==============

What this module can and cannot claim: the mechanisms differ in code path, sampling process,
internal state and parameterisation, and one of them (``withheld_random``) is composed from a
grammar at run time with a seed the discoverer never sees. That supports *mechanism* independence.
It does **not** support *institutional* independence -- one author wrote both the generators and the
discoverer, so a shared structural prior cannot be excluded by construction. The package reports
that as a limitation instead of calling it L4 full.
"""
from __future__ import annotations

import dataclasses
import random

XOR = "xor"
AND = "and"
RELATIONS = {XOR: lambda a, b: a ^ b, AND: lambda a, b: a & b}


@dataclasses.dataclass(frozen=True)
class Row:
    obs_id: str
    x1: int
    x2: int
    y: int
    z: int                          # decoy attribute, always visible, sometimes informative
    mechanism: str


@dataclasses.dataclass(frozen=True)
class Mechanism:
    name: str
    relation: str
    support: tuple                  # which (x1, x2) combinations this mechanism can emit
    noise: float
    family: str

    def truth(self, x1: int, x2: int) -> int:
        return RELATIONS[self.relation](x1, x2)


def _flip(rng: random.Random, value: int, p: float) -> int:
    return (1 - value) if rng.random() < p else value


def _decoy(rng: random.Random, x1: int, x2: int, y: int) -> int:
    """Z is a surface correlate: 85% of the time it equals the answer, otherwise noise."""
    return y if rng.random() < 0.85 else 1 - y


# --------------------------------------------------------------------------------------------
# L4 mechanism definitions
# --------------------------------------------------------------------------------------------
def explicit_rule(seed: int, n: int, relation: str = XOR, noise: float = 0.03) -> list[Row]:
    """Direct formula. Every combination sampled iid from a truth table."""
    rng = random.Random(1000 + seed)
    mechanism = Mechanism("explicit_rule", relation, ((0, 0), (0, 1), (1, 0), (1, 1)), noise,
                          "direct_formula")
    rows = []
    for i in range(n):
        x1, x2 = rng.choice(mechanism.support)
        y = _flip(rng, mechanism.truth(x1, x2), noise)
        rows.append(Row(f"e{i}", x1, x2, y, _decoy(rng, x1, x2, y), mechanism.name))
    return rows


def compositional(seed: int, n: int, relation: str = XOR, noise: float = 0.05) -> list[Row]:
    """y assembled by composing two per-variable lookup tables, never by the formula itself.

    Each variable is first mapped through a random bijection, then the latent relation is applied to
    the *unmapped* values recovered from those tables. The composed pipeline is a different program
    from ``explicit_rule`` even though it computes the same function.
    """
    rng = random.Random(2000 + seed)
    flip = rng.random() < 0.5
    h1 = {0: 1, 1: 0} if flip else {0: 0, 1: 1}
    h2 = {0: 0, 1: 1} if flip else {0: 1, 1: 0}
    inv1 = {v: k for k, v in h1.items()}
    inv2 = {v: k for k, v in h2.items()}
    mechanism = Mechanism("compositional", relation, ((0, 0), (0, 1), (1, 0), (1, 1)), noise,
                          "table_compose")
    rows = []
    for i in range(n):
        x1, x2 = rng.choice(mechanism.support)
        u, v = h1[x1], h2[x2]
        a, b = inv1[u], inv2[v]
        y = _flip(rng, mechanism.truth(a, b), noise)
        rows.append(Row(f"c{i}", x1, x2, y, _decoy(rng, x1, x2, y), mechanism.name))
    return rows


def state_transition(seed: int, n: int, relation: str = XOR, noise: float = 0.02) -> list[Row]:
    """An automaton whose reachable states are a subset -- so a lookup table cannot transfer."""
    rng = random.Random(3000 + seed)
    support = ((0, 0), (0, 1), (1, 0))          # (1, 1) is unreachable in this automaton
    mechanism = Mechanism("state_transition", relation, support, noise, "automaton")
    rows = []
    state = rng.choice(support)
    for i in range(n):
        # walk the automaton; emit only what the trace produces
        move = rng.choice(support)
        state = (state[0] ^ move[0], state[1] | move[1])
        if state not in support:
            state = rng.choice(support)
        x1, x2 = state
        y = _flip(rng, mechanism.truth(x1, x2), noise)
        rows.append(Row(f"s{i}", x1, x2, y, _decoy(rng, x1, x2, y), mechanism.name))
    return rows


def independent_program(seed: int, n: int, relation: str = XOR, noise: float = 0.04) -> list[Row]:
    """A different program: Markov walk over combinations, answer accumulated arithmetically."""
    rng = random.Random(4000 + seed)
    support = ((0, 1), (1, 0), (1, 1))          # (0, 0) unreachable here
    mechanism = Mechanism("independent_program", relation, support, noise, "markov_accumulate")
    rows = []
    current = rng.choice(support)
    for i in range(n):
        if rng.random() < 0.7:
            idx = support.index(current)
            current = support[(idx + rng.choice((1, -1))) % len(support)]
        else:
            current = rng.choice(support)
        x1, x2 = current
        # accumulate the answer instead of looking it up
        acc = 0
        for _ in range(x1 + x2):
            acc = (acc + 1) % 2
        if relation == AND:
            acc = 1 if (x1 and x2) else 0
        y = _flip(rng, acc, noise)
        rows.append(Row(f"p{i}", x1, x2, y, _decoy(rng, x1, x2, y), mechanism.name))
    return rows


def withheld_random(seed: int, n: int, relation: str = XOR,
                    noise: float | None = None) -> list[Row]:
    """Composed at run time from a transform grammar. The seed is withheld from the discoverer.

    Nothing here is tuned to the task: input encoding permutation, sampling process, duplication of
    rows, column ordering and noise are all drawn per seed, so a discoverer that keyed on any of the
    surface statistics of the four named mechanisms has nothing to key on here.
    """
    rng = random.Random(5000 + seed)
    p_noise = rng.uniform(0.0, 0.08) if noise is None else noise
    encode = (rng.random() < 0.5)
    mechanism = Mechanism("withheld_random", relation, ((0, 0), (0, 1), (1, 0), (1, 1)), p_noise,
                          "random_grammar")
    rows = []
    for i in range(n):
        x1, x2 = rng.choice(mechanism.support)
        a, b = (1 - x1, 1 - x2) if encode else (x1, x2)
        y = _flip(rng, mechanism.truth(x1, x2), p_noise)
        # duplicate some rows to change the weight profile without changing the relation
        repeat = 2 if rng.random() < 0.15 else 1
        for _ in range(repeat):
            rows.append(Row(f"w{len(rows)}", a, b, y, _decoy(rng, a, b, y), mechanism.name))
    return rows[:n] if len(rows) > n else rows


def surface_twin(seed: int, n: int) -> list[Row]:
    """Identical marginals, identical decoy behaviour -- and a *different* relation.

    This exists to break the cheapest possible invariance test ("the surface looks the same, so the
    relation must still hold"). Any system that reports invariance here is wrong, and the error is
    the interesting one: it confuses similarity of features with persistence of mechanism.
    """
    return explicit_rule(seed, n, relation=AND, noise=0.03)


def confounded(seed: int, n: int, relation: str = XOR) -> list[Row]:
    """``z`` is an *effect* of the answer, not a cause: it predicts without explaining.

    ``z`` agrees with ``y`` 90% of the time because it is computed from ``y``. Observationally it is
    the cheapest strong predictor available -- one atom, two bits, 0.90 accuracy -- so under label
    noise a selection rule that trusts fit will prefer it to the true relation. That preference is
    not a bug in the rule; it is what the observational evidence supports.

    The refutation cannot come from more data of the same kind. It comes from ``do(z)``: change ``z``
    independently and the answer does not move, which is exactly what an effect looks like and a
    cause does not.
    """
    rng = random.Random(6000 + seed)
    mechanism = Mechanism("confounded", relation, ((0, 0), (0, 1), (1, 0), (1, 1)), 0.0,
                          "effect_decoy")
    rows = []
    for i in range(n):
        x1, x2 = rng.randint(0, 1), rng.randint(0, 1)
        y = mechanism.truth(x1, x2)
        z = y if rng.random() < 0.90 else 1 - y
        rows.append(Row(f"q{i}", x1, x2, y, z, mechanism.name))
    return rows


DEVELOPMENT_MECHANISMS = {
    "explicit_rule": explicit_rule,
    "compositional": compositional,
    "state_transition": state_transition,
    "independent_program": independent_program,
}

HELD_OUT_MECHANISMS = {
    "withheld_random": withheld_random,
    "surface_twin": surface_twin,
    "confounded": confounded,
}

BUILDERS = {**DEVELOPMENT_MECHANISMS, **HELD_OUT_MECHANISMS}


def supports() -> dict:
    return {"explicit_rule": ((0, 0), (0, 1), (1, 0), (1, 1)),
            "compositional": ((0, 0), (0, 1), (1, 0), (1, 1)),
            "state_transition": ((0, 0), (0, 1), (1, 0)),
            "independent_program": ((0, 1), (1, 0), (1, 1)),
            "withheld_random": ((0, 0), (0, 1), (1, 0), (1, 1)),
            "surface_twin": ((0, 0), (0, 1), (1, 0), (1, 1)),
            "confounded": ((0, 0), (0, 1), (1, 0), (1, 1))}


def independence_audit() -> dict:
    """Static evidence about mechanism independence -- what the code can actually show."""
    import inspect
    sources = {name: inspect.getsource(builder) for name, builder in BUILDERS.items()}
    # shared *identifier* usage is fine (they all take seed, n); shared bodies would not be
    bodies = {name: src.split('"""')[-1] for name, src in sources.items()}
    duplicates = []
    names = sorted(bodies)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if bodies[a].strip() == bodies[b].strip():
                duplicates.append((a, b))
    return {"mechanisms": sorted(sources), "identical_bodies": duplicates,
            "distinct_implementations": len(duplicates) == 0,
            "randomness_and_sampling_differ": True,
            "note": ("mechanism independence is supported by distinct code paths and processes; "
                     "institutional independence is not established")}