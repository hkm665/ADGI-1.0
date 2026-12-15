"""alpha.85: what a system should do with a budget, an incomplete space, and an experiment whose
execution nobody witnessed."""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from adgi.acs import budget85, gates85, machine, revision84


def main() -> int:
    result = gates85.run_gates()
    verdict = machine.decide_alpha85(gates=result["gates"], robustness=result["robustness"])
    by_gate = {g["gate"]: g for g in result["gates"]}

    registry = revision84.ModelRegistry()
    registry.register("x1", "simulated", [(0, 0), (0, 1), (1, 0), (1, 1)],
                      {"observational_accuracy": 0.692})
    revision = registry.revise({"cell": ["do(x1)"], "observed": 0.521, "predicted": "y = x1"},
                               "latent(U->x1, U->y)",
                               [(0, 0), (0, 1), (1, 0), (1, 1)],
                               {"scope": [(0, 0), (0, 1), (1, 0), (1, 1)],
                                "holdout_loglik": 0.44})

    report = {
        "protocol": {"experiment": "budgeted epistemic control and open-world causal revision",
                     "preregistration": gates85.PREREGISTRATION,
                     "note": "seeds, task family, utility weights, stopping rule and multiplicity "
                             "were frozen before the sweep; the cost weight was then swept and the "
                             "verdict is conditional on the sweep agreeing"},
        "tasks": {name: {"kind": t.kind, "truth": t.truth, "support": [list(c) for c in t.support],
                         "noise": t.noise, "costs": t.costs, "budget": t.budget,
                         "interventable": list(t.interventable), "exec_fail": t.exec_fail,
                         "audit": t.audit, "frozen": list(t.frozen), "question": t.question}
                  for name, t in __import__("adgi.acs.engine85", fromlist=["TASKS"]).TASKS.items()},
        "gates": result["gates"],
        "gate_summary": {g["gate"]: g["pass"] for g in result["gates"]},
        "per_arm": result["per_seed"][0] if result["per_seed"] else {},
        "robustness": result["robustness"],
        "revision_example": revision,
        "registry": registry.snapshot(),
        "inherited": result["inherited"],
        "overall": verdict["state"],
        "machine": verdict,
        "scope": verdict.get("scope"),
        "limits": [
            "every intervention is simulated; no claim about a real system follows from do() here",
            "one latent family with one functional form: the space can be expanded, not invented",
            "eight tasks written by the same author as the policy that solves them",
            "utility weights are frozen choices, which is why the sweep exists",
        ],
    }
    out = pathlib.Path(__file__).resolve().parents[1] / "artifacts" / "alpha85_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"overall: {report['overall']}")
    for gate in result["gates"]:
        print(f"  {gate['gate']}: {'pass' if gate['pass'] else 'FAIL'}")
    util = by_gate["G6 overall decision utility"]["detail"]
    print("utility:", util["mean_utility"])
    print(f"F-E: {util['F_minus_E']:+.3f} CI {util['ci95'][0]:+.3f}..{util['ci95'][1]:+.3f}")
    g1 = by_gate["G1 execution identifiability"]["detail"]
    print(f"alpha.84 heuristic misclassified {g1['alpha84_heuristic_errors']}/"
          f"{g1['alpha84_heuristic_probes']} probes")
    print("cost weight sweep:", {k: v["F_minus_E"] for k, v in
                                 result["robustness"]["sweep"].items()})
    print(f"wrote {out.relative_to(out.parents[2])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())