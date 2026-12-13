"""alpha.84: does the system know when it must run an experiment, choose the experiment that
separates its rivals, and refuse to conclude when no experiment can?"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from adgi.acs import causal84, gates84, machine, revision84


def main() -> int:
    result = gates84.run_gates()
    verdict = machine.decide_alpha84(gates=result["gates"])
    by_gate = {g["gate"]: g for g in result["gates"]}

    # the revision demonstration, kept in the report so the audit trail is inspectable
    registry = revision84.ModelRegistry()
    registry.register("xor(x1,x2)", "simulated",
                      [(0, 0), (0, 1), (1, 0), (1, 1)], {"holdout_accuracy": 0.970})
    revision = registry.revise({"cell": [1, 1], "observed": 1, "predicted": 0},
                               "and(x1,x2)", [(0, 0), (0, 1), (1, 0), (1, 1)],
                               {"scope": [(1, 1)], "holdout_accuracy": 0.990})

    report = {
        "protocol": {
            "experiment": "autonomous causal discrimination and intervention selection",
            "preregistration": gates84.PREREGISTRATION,
            "note": ("the seed list, the arm definitions, the metric, the minimum effect and the "
                     "multiplicity correction were fixed before the sweep ran"),
        },
        "scenarios": {name: {"truth": s.truth, "support": [list(c) for c in s.support],
                             "noise": s.noise, "exec_fail": s.exec_fail, "costs": s.costs,
                             "budget": s.budget, "interventable": list(s.interventable),
                             "frozen": list(s.frozen), "question": s.question}
                      for name, s in causal84.SCENARIOS.items()},
        "gates": result["gates"],
        "gate_summary": {g["gate"]: g["pass"] for g in result["gates"]},
        "per_arm": {seed["seed"]: {arm: {k: v for k, v in seed["arms"][arm].items()}
                                  for arm in "ABCDEF"}
                    for seed in [{"seed": s["seed"], "arms": s["arms"]}
                                 for s in _summaries()]},
        "revision_example": revision,
        "registry": registry.snapshot(),
        "inherited": result["inherited"],
        "overall": verdict["state"],
        "machine": verdict,
        "scope": verdict.get("scope"),
        "limits": [
            "every intervention here is simulated; do(x) inside a model says nothing about a real "
            "system",
            "six candidate hypotheses over three binary variables: a closed and very small space",
            "the scenario suite was written by the same author as the selector, so this shows "
            "mechanism behaviour, not institutional independence",
            "the decoy challenge is a policy choice made in advance, not a discovered insight",
        ],
    }
    out = pathlib.Path(__file__).resolve().parents[1] / "artifacts" / "alpha84_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"overall: {report['overall']}")
    for gate in result["gates"]:
        print(f"  {gate['gate']}: {'pass' if gate['pass'] else 'FAIL'}")
    g3 = by_gate["G3 identification under ambiguity"]["detail"]
    print(f"identification: F {g3['mean_F']:.3f} vs E {g3['mean_E']:.3f} "
          f"({g3['F_minus_E']:+.3f}, CI {g3['ci95'][0]:+.3f}..{g3['ci95'][1]:+.3f})")
    g6 = by_gate["G6 intervention efficiency"]["detail"]
    print("cost to identify:", {k: (round(v, 2) if v is not None else None)
                                for k, v in g6["cost_to_identify"].items()})
    print(f"wrote {out.relative_to(out.parents[2])}")
    return 0


def _summaries():
    from adgi.acs import design84
    out = []
    for seed in gates84.PREREGISTRATION["seeds"]:
        result = design84.evaluate(seed)
        out.append({"seed": seed, "arms": design84.score(result["rows"])})
    return out


if __name__ == "__main__":
    raise SystemExit(main())