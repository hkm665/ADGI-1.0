"""The six gates of alpha.83, and the preregistration they are judged against.

Ordering is not cosmetic. G1 is inherited from alpha.82: if identity is not constrained, a
"structure" may be an artefact of merged objects, and nothing above it means anything. G2 checks that
the structure was *produced* rather than handed over. G3 asks whether it predicts at all. G4 asks
whether it survives a change of mechanism -- including the mechanism built to look identical and
behave differently. G5 asks whether a refutation changes the system's mind and leaves a trace. G6
asks whether the selection procedure is worth its budget.

G6 can fail while G2-G5 pass, and that combination is the honest one for a package that has just
started discovering structure: the mechanism works, the payoff is not yet established.
"""
from __future__ import annotations

import statistics

from . import generators83, invariance83, prior_audit83
from .discovery83 import BASE_RATE_MARGIN, base_rate, build_candidates, discover

PREREGISTRATION = {
    "experiment": "alpha83_autonomous_discovery_cross_generator",
    "seeds": (101, 102, 103, 104, 105, 106, 107, 108),
    "blind_seeds": (901, 902, 903, 904),
    "n_train": 300, "n_validation": 150, "n_test": 300,
    "candidate_budget": 200, "max_depth": 2,
    "delta": 0.10,
    "alpha": 0.05,
    "bootstrap_draws": 4000,
    "primary_contrast": "F_vs_E",
    "secondary_contrasts": ("F_vs_D", "F_vs_B"),
    "multiple_comparison": "Holm across the three contrasts",
    "same_relation_mechanisms": ("compositional", "state_transition", "independent_program",
                                 "withheld_random"),
    "relation_changed_mechanism": "surface_twin",
    "note": ("fixed before the sweep was run; changing any field would require a new registration "
             "and would invalidate the reported bounds"),
}

SAME_RELATION = PREREGISTRATION["same_relation_mechanisms"]
RELATION_CHANGED = PREREGISTRATION["relation_changed_mechanism"]


def _test_sets(seed: int) -> dict:
    n = PREREGISTRATION["n_test"]
    return {
        "compositional": generators83.compositional(seed + 10, n),
        "state_transition": generators83.state_transition(seed + 20, n),
        "independent_program": generators83.independent_program(seed + 30, n),
        "withheld_random": generators83.withheld_random(seed + 40, n),
        "surface_twin": generators83.surface_twin(seed + 50, n),
    }


def _accuracy(expression, rows) -> float:
    return sum(1 for r in rows if expression.evaluate(r) == r.y) / len(rows)


def selection_payoff(seed: int) -> dict:
    """Every arm sees the same training rows, the same budget, and the same evaluation set."""
    train = generators83.explicit_rule(seed, PREREGISTRATION["n_train"])
    validation = generators83.explicit_rule(seed + 500, PREREGISTRATION["n_validation"])
    tests = _test_sets(seed)
    out = {}
    for arm in ("A", "B", "C", "D", "E", "F"):
        found = discover(train, validation, arm=arm, budget=PREREGISTRATION["candidate_budget"],
                         seed=seed)
        if found.expression is None:
            cross = base_rate(tests["compositional"]) - 0.5
        else:
            cross = statistics.mean(_accuracy(found.expression, tests[name])
                                    for name in SAME_RELATION)
        source = _accuracy(found.expression, generators83.explicit_rule(seed + 900,
                                                                        PREREGISTRATION["n_test"])) \
            if found.expression else 0.0
        out[arm] = {"structure": found.expression.render() if found.expression else None,
                    "abstained": found.abstained,
                    "source_accuracy": source,
                    "cross_mechanism_accuracy": cross,
                    "evaluated": found.evaluated}
    return out


def bootstrap_lcb(values, draws: int = None, alpha: float = 0.05) -> dict:
    import random

    draws = draws or PREREGISTRATION["bootstrap_draws"]
    if not values:
        return {"mean": float("nan"), "lcb": float("nan"), "draws": 0}
    rng = random.Random(4242)
    n = len(values)
    samples = sorted(sum(rng.choices(values, k=n)) / n for _ in range(draws))
    idx = max(0, int(alpha * draws) - 1)
    return {"mean": statistics.mean(values), "lcb": samples[idx], "draws": draws,
            "values": list(values)}


def gate_identity_constraint() -> dict:
    """G1: inherited from alpha.82. An unverified identity link may not collapse observations."""
    from .identity import SAME_AS, TrustStore, sign
    from .identity_mdl import EntityObservation, encode
    from .resolution import Resolver

    trust = TrustStore()
    trust.register("src-a", "key-a")
    resolver = Resolver(trust)

    def record(rid, content):
        from .identity import RecordIdentity
        payload = {"kind": "record", "record_id": rid, "source_id": "src-a", "issuer_id": "src-a",
                   "issued_at": "t", "content": content}
        return RecordIdentity(rid, "src-a", "src-a", "t", content, sign(payload, "key-a"))

    def observation(oid, rid):
        from .identity import ObservationIdentity
        payload = {"kind": "observation", "observation_id": oid, "record_id": rid,
                   "observed_at": "t", "sequence_number": 1, "issuer_id": "src-a"}
        return ObservationIdentity(oid, rid, "t", 1, "src-a", sign(payload, "key-a"))

    resolver.ingest_record(record("r1", {"color": "red"}))
    resolver.ingest_record(record("r2", {"color": "blue"}))
    resolver.ingest_observation(observation("o1", "r1"))
    resolver.ingest_observation(observation("o2", "r2"))

    def claim(cid, relation, evidence):
        from .identity import EntityClaim
        payload = {"kind": "entity_claim", "claim_id": cid, "subject": "o1", "object": "o2",
                   "relation": relation, "evidence_refs": list(evidence), "confidence": None,
                   "issuer_id": "src-a"}
        return EntityClaim(cid, "o1", "o2", relation, tuple(evidence), None, "src-a",
                           sign(payload, "key-a"))

    resolver.add_claim(claim("c1", SAME_AS, ("r1", "r2")))     # signed, content contradicts
    resolved = resolver.resolve()

    unverified = encode([EntityObservation("o1", "e1", ("red",), (0, 0), 1, True),
                         EntityObservation("o2", "e1", ("blue",), (0, 0), 1, False)])["total_bits"]
    baseline = encode([EntityObservation("o1", "e1", ("red",), (0, 0), 1, True),
                       EntityObservation("o2", "e2", ("blue",), (0, 0), 1, True)])["total_bits"]
    verified = encode([EntityObservation("o1", "e1", ("red",), (0, 0), 1, True),
                       EntityObservation("o2", "e1", ("red",), (0, 0), 1, True)])["total_bits"]
    return {"name": "G1_identity_constraint",
            "passed": resolved["groups"] == 2 and abs(unverified - baseline) < 1e-9,
            "groups_after_unsupported_claim": resolved["groups"],
            "unverified_bits": unverified, "baseline_bits": baseline,
            "verified_bits_for_contrast": verified,
            "note": "the unverified link buys zero bits, exactly as in alpha.82"}


def gate_autonomous_generation() -> dict:
    """G2: candidates are produced, the run is reproducible, and no answer is reachable."""
    train = generators83.explicit_rule(101, PREREGISTRATION["n_train"])
    validation = generators83.explicit_rule(601, PREREGISTRATION["n_validation"])
    first = discover(train, validation, arm="F", seed=101)
    second = discover(train, validation, arm="F", seed=101)
    reproducible = (first.expression.render() if first.expression else None) == \
                   (second.expression.render() if second.expression else None)
    audit = prior_audit83.run(PREREGISTRATION["seeds"], PREREGISTRATION["blind_seeds"])
    candidates = build_candidates(PREREGISTRATION["max_depth"])
    return {"name": "G2_autonomous_generation",
            "passed": bool(reproducible and audit["passed"] and len(candidates) >= 100),
            "candidate_space": len(candidates),
            "reproducible": reproducible,
            "structure": first.expression.render() if first.expression else None,
            "prior_audit": audit}


def gate_heldout_prediction() -> dict:
    """G3: frozen structure, unseen rows, and the majority baseline for comparison."""
    per_seed = []
    for seed in PREREGISTRATION["seeds"]:
        train = generators83.explicit_rule(seed, PREREGISTRATION["n_train"])
        validation = generators83.explicit_rule(seed + 500, PREREGISTRATION["n_validation"])
        heldout = generators83.explicit_rule(seed + 900, PREREGISTRATION["n_test"])
        found = discover(train, validation, arm="F", seed=seed)
        if found.expression is None:
            per_seed.append({"seed": seed, "structure": None, "accuracy": 0.5,
                             "baseline": base_rate(heldout)})
            continue
        acc = _accuracy(found.expression, heldout)
        per_seed.append({"seed": seed, "structure": found.expression.render(),
                         "accuracy": acc, "baseline": base_rate(heldout)})
    accs = [r["accuracy"] for r in per_seed]
    base = [r["baseline"] for r in per_seed]
    diff = [a - b for a, b in zip(accs, base)]
    stats = bootstrap_lcb(diff)
    return {"name": "G3_heldout_prediction",
            "passed": stats["mean"] > PREREGISTRATION["delta"] and stats["lcb"] > 0,
            "mean_accuracy": statistics.mean(accs),
            "mean_baseline": statistics.mean(base),
            "mean_difference": stats["mean"], "lcb_difference": stats["lcb"],
            "per_seed": per_seed,
            "reference_delta": PREREGISTRATION["delta"]}


def gate_cross_generator() -> dict:
    """G4: four different mechanisms carrying the same relation, plus the twin that only looks it."""
    per_seed = []
    for seed in PREREGISTRATION["seeds"]:
        train = generators83.explicit_rule(seed, PREREGISTRATION["n_train"])
        validation = generators83.explicit_rule(seed + 500, PREREGISTRATION["n_validation"])
        found = discover(train, validation, arm="F", seed=seed)
        transfer = invariance83.transfer_all(found, _test_sets(seed))
        by_mechanism = {}
        for status, mechanisms in transfer["by_status"].items():
            for mechanism in mechanisms:
                by_mechanism[mechanism] = status
        twin = invariance83.false_invariance_check(transfer, RELATION_CHANGED)
        per_seed.append({"seed": seed, "structure": transfer["structure"],
                         "status_by_mechanism": by_mechanism, "twin": twin})

    same_ok = all(record["status_by_mechanism"].get(name) in ("invariant", "underdetermined")
                  for record in per_seed for name in SAME_RELATION)
    no_false_invariance = all(not record["twin"].get("false_invariance", False)
                              for record in per_seed)
    twin_detected = all(record["twin"].get("status") in ("failed", "requires_revision")
                        for record in per_seed)
    independence = generators83.independence_audit()
    return {"name": "G4_cross_generator_invariance",
            "passed": bool(same_ok and no_false_invariance and twin_detected
                           and independence["distinct_implementations"]),
            "same_relation_mechanisms_ok": same_ok,
            "no_false_invariance_on_relation_change": no_false_invariance,
            "relation_change_detected": twin_detected,
            "mechanism_independence": independence,
            "per_seed": per_seed}


def gate_revision() -> dict:
    """G5: the twin refutes the structure, and the refutation must change something."""
    seed = PREREGISTRATION["seeds"][0]
    train = generators83.explicit_rule(seed, PREREGISTRATION["n_train"])
    validation = generators83.explicit_rule(seed + 500, PREREGISTRATION["n_validation"])
    found = discover(train, validation, arm="F", seed=seed)
    twin_rows = generators83.surface_twin(seed + 50, PREREGISTRATION["n_test"])
    record = invariance83.revise(found, RELATION_CHANGED, twin_rows)
    return {"name": "G5_counterexample_revision",
            "passed": bool(record["changed"] and record["previous_conclusion_downgraded"]
                           and len(record["trace"]) == 3 and record["recovered"] > 0.9),
            "before": record["before"], "after": record["after"],
            "recovered_accuracy": record["recovered"], "trace": record["trace"]}


def holm(pairs: list[tuple]) -> list[dict]:
    """Holm over the registered contrasts, taking the one-sided bootstrap bound as the p proxy."""
    ordered = sorted(pairs, key=lambda pair: pair[2])
    m = len(ordered)
    out = []
    for rank, (name, effect, bound) in enumerate(ordered):
        threshold = PREREGISTRATION["delta"] / (m - rank)
        out.append({"contrast": name, "mean_difference": effect,
                    "lcb_difference": bound, "threshold": threshold,
                    "passes": bound > PREREGISTRATION["delta"]})
    return out


def gate_selection_payoff() -> dict:
    """G6: is autonomy worth the budget, against every cheaper rule at the same budget?"""
    rows = {arm: [] for arm in ("A", "B", "C", "D", "E", "F")}
    per_seed = []
    for seed in PREREGISTRATION["seeds"]:
        result = selection_payoff(seed)
        per_seed.append({"seed": seed, **{arm: result[arm]["cross_mechanism_accuracy"]
                                          for arm in rows},
                         "structures": {arm: result[arm]["structure"] for arm in rows}})
        for arm in rows:
            rows[arm].append(result[arm]["cross_mechanism_accuracy"])

    contrasts = []
    for name in (PREREGISTRATION["primary_contrast"],) + \
            tuple(PREREGISTRATION["secondary_contrasts"]):
        a, b = name.split("_vs_")
        diff = [x - y for x, y in zip(rows[a], rows[b])]
        stats = bootstrap_lcb(diff)
        contrasts.append((name, stats["mean"], stats["lcb"], stats["lcb"]))
    adjusted = holm([(name, mean, lcb) for name, mean, lcb, _ in contrasts])
    primary = adjusted[0] if adjusted[0]["contrast"] == PREREGISTRATION["primary_contrast"] \
        else next(c for c in adjusted if c["contrast"] == PREREGISTRATION["primary_contrast"])
    return {"name": "G6_selection_payoff",
            "passed": bool(primary["passes"]),
            "primary_contrast": primary,
            "contrasts": adjusted,
            "mean_by_arm": {arm: statistics.mean(values) for arm, values in rows.items()},
            "per_seed": per_seed,
            "delta": PREREGISTRATION["delta"]}


GATES = (gate_identity_constraint, gate_autonomous_generation, gate_heldout_prediction,
         gate_cross_generator, gate_revision, gate_selection_payoff)


def run_gates() -> list[dict]:
    return [gate() for gate in GATES]