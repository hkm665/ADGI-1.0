"""alpha.88: the review's four questions, answered with gates instead of paragraphs."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from adgi.acs import engine88, gates88, infer87, machine, prereg88


def main() -> int:
    declared = prereg88.digest()
    report = engine88.run(seeds=prereg88.DECLARATION["seeds"])
    gates = gates88.evaluate(report, reported_digest=declared)
    verdict = machine.decide_alpha88(gates=gates, report=report)

    out = {
        "protocol": {
            "version": prereg88.VERSION,
            "experiment": "review response: dead state, reference dependence, pre-registration, "
                          "seed audit",
            "preregistration": prereg88.DECLARATION,
            "preregistration_digest": declared,
            "preregistration_check": prereg88.check(declared),
            "states": list(infer87.STATES),
            "note": "expected states are hashed before the run and the hash is carried into this "
                    "report; a mismatch is reported, not repaired",
        },
        "review_items": {
            "MODEL_INCOMPLETE_untested": "closed by two out-of-grammar parity tasks (G/H)",
            "verifier_reference_dependence": "measured and gated; thin references now refuse",
            "preregistration_is_narration": "hashed and re-hashed; tamper probe included",
            "reproducibility_claim": "static audit plus the alpha.87 cross-process digest",
            "autonomous_form_generation": "STILL_NOT_ESTABLISHED; grammar remains designer-supplied",
            "external_independence": "STILL_NOT_ESTABLISHED; author_independence=False",
        },
        "tasks": {name: {"truth": t.truth,
                         "allowed_experiments": list(t.allowed),
                         "expected_state": t.expected_state,
                         "expected_survivor": t.expected_survivor,
                         "n_obs": t.n_obs,
                         "note": t.note}
                  for name, t in engine88.engine87.TASK_TABLE.items()},
        "out_of_grammar_tasks": {k: {"note": v["note"], "expected": infer87.MODEL_INCOMPLETE}
                                 for k, v in engine88.MISS_TASKS.items()},
        "states": report["states"],
        "misspecified": report["misspecified"],
        "states_reached": report["states_reached"],
        "attribution": report["attribution"],
        "verifier_power_exact_reference": report["power"],
        "verifier_power_fitted_reference": report["power_reference_aware"],
        "reference_sensitivity": report["reference_sensitivity"],
        "grammar": report["grammar"],
        "gates": gates,
        "summary": gates88.summary(gates),
        "verdict": verdict,
    }
    root = pathlib.Path(__file__).resolve().parents[1]
    target = root / "artifacts" / "alpha88_report.json"
    target.parent.mkdir(exist_ok=True)
    body = json.dumps(out, indent=1, sort_keys=True)
    target.write_text(body + "\n")

    digest = hashlib.sha256(body.encode()).hexdigest()
    print(f"gates {out['summary']['gates_passed']}/{out['summary']['gates_total']}")
    for g in gates:
        print(("PASS " if g["pass"] else "FAIL ") + g["gate"])
    print(f"verdict {verdict['state']}")
    print(f"preregistration {declared}")
    print(f"report digest {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())