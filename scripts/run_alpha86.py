"""alpha.86: can the system find a variable nobody told it about, and admit when it cannot."""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from adgi.acs import engine86, evidence86, gates86, machine, revision84


def main() -> int:
    result = gates86.run_gates()
    verdict = machine.decide_alpha86(gates=result["gates"], robustness=result["robustness"])

    registry = revision84.ModelRegistry()
    registry.register("x1", "simulated", [(0, 0), (0, 1), (1, 0), (1, 1)],
                      {"observational_accuracy": 0.69})
    example = next(r for r in result["rows"] if r["arm"] == "F86"
                   and r["task"] == "hidden_via_mediator" and r["outcome"] == "correct")
    claim = example["claim"]
    revision = registry.revise({"cell": ["do(x1)"], "observed": claim["derived_from"],
                               "predicted": "y = x1"},
                              f"latent(U->{claim['parents'][0]}, U->{claim['parents'][-1]})",
                              [(0, 0), (0, 1), (1, 0), (1, 1)],
                              {"scope": [(0, 0), (0, 1), (1, 0), (1, 1)],
                               "verified_on": "two fresh do batches issued after construction"})

    report = {
        "protocol": {"experiment": "autonomous variable discovery and cognitive structure "
                                   "generation",
                     "preregistration": gates86.PREREGISTRATION,
                     "evidence_chain": [evidence86.REQUESTED, evidence86.ACKNOWLEDGED,
                                        evidence86.APPLIED, evidence86.EFFECT_OBSERVED],
                     "note": "seeds, task family, thresholds, utilities and multiplicity were "
                             "frozen before the sweep; nothing in the task family names the hidden "
                             "variable or its parent set"},
        "tasks": {name: {"kind": t.kind, "truth_parents": list(t.parents) if t.parents else None,
                         "n_obs": t.n_obs, "q": t.q, "r": t.r, "noise": t.noise,
                         "ack_forgery": t.ack_forgery, "only_refusal": t.only_refusal,
                         "question": t.question}
                  for name, t in engine86.TASKS.items()},
        "gates": result["gates"],
        "gate_summary": {g["gate"]: g["pass"] for g in result["gates"]},
        "per_arm": result["per_arm"],
        "robustness": result["robustness"],
        "revision_example": revision,
        "registry": registry.snapshot(),
        "inherited": result["inherited"],
        "overall": verdict["state"],
        "machine": verdict,
        "scope": verdict.get("scope"),
        "limits": [
            "every intervention is simulated; no claim about a real system follows from do() here",
            "the admitted structure is a binary latent-class model: the form is constrained even "
            "though the coupling set and the number of classes are not",
            "six tasks, one author, and a shared generator: mechanism evidence, not institutional "
            "independence",
            "risk weights and the cost weight are authored choices, which is why both sweeps exist",
        ],
    }
    out = pathlib.Path(__file__).resolve().parents[1] / "artifacts" / "alpha86_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"overall: {report['overall']}")
    for gate in result["gates"]:
        print(("PASS " if gate["pass"] else "FAIL ") + gate["gate"])
    print("utility:", {a: round(v["decision_utility"], 3) for a, v in result["per_arm"].items()})
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())