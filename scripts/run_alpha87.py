"""alpha.87: identifiability and attribution, reported with their own limits attached."""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from adgi.acs import engine87, gates87, machine, space87


def main() -> int:
    report = engine87.run(seeds=gates87.PREREGISTRATION["seeds"])
    gates = gates87.evaluate(report)
    verdict = machine.decide_alpha87(gates=gates)

    out = {
        "protocol": {
            "version": gates87.PREREGISTRATION["version"],
            "experiment": "identifiability of competing cognitive structures and open-form "
                          "generation",
            "preregistration": gates87.PREREGISTRATION,
            "states": list(__import__("adgi.acs.infer87", fromlist=["STATES"]).STATES),
            "note": "expected states are fixed before the run; a mismatch is reported, not repaired",
        },
        "tasks": {name: {"truth": t.truth,
                         "allowed_experiments": list(t.allowed),
                         "expected_state": t.expected_state,
                         "expected_survivor": t.expected_survivor,
                         "n_obs": t.n_obs,
                         "note": t.note}
                  for name, t in engine87.TASK_TABLE.items()},
        "states": report["states"],
        "attribution": report["attribution"],
        "verifier_power": report["power"],
        "grammar": report["grammar"],
        "gates": gates,
        "summary": gates87.summary(gates),
        "verdict": verdict,
    }
    root = pathlib.Path(__file__).resolve().parents[1]
    target = root / "artifacts" / "alpha87_report.json"
    target.parent.mkdir(exist_ok=True)
    body = json.dumps(out, indent=1, sort_keys=True)
    target.write_text(body + "\n")

    digest = hashlib.sha256(body.encode()).hexdigest()
    print(f"gates {out['summary']['gates_passed']}/{out['summary']['gates_total']}")
    for g in gates:
        print(("PASS " if g["pass"] else "FAIL ") + g["gate"])
    print(f"verdict {verdict['state']}")
    print(f"report digest {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())