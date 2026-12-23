"""alpha.83: autonomous structure discovery, L4 cross-generator invariance, intervention, and the
prior-contamination audit -- all judged against a registration written before the sweep."""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from adgi.acs import gates83, intervention83, machine, prior_audit83


def main() -> int:
    registration = gates83.PREREGISTRATION
    gates = gates83.run_gates()
    verdict = machine.decide_alpha83(gates=gates)

    interventions = [intervention83.run_suite(seed) for seed in registration["seeds"][:3]]
    audit = prior_audit83.run(registration["seeds"], registration["blind_seeds"])

    by_name = {g["name"]: g for g in gates}
    report = {
        "protocol": {"experiment": registration["experiment"],
                     "preregistration": {k: (list(v) if isinstance(v, tuple) else v)
                                         for k, v in registration.items()},
                     "note": ("registration was fixed before the sweep; G6 bounds are Holm-adjusted "
                              "across the three registered contrasts")},
        "gates": gates,
        "gate_summary": {g["name"]: g["passed"] for g in gates},
        "interventions": interventions,
        "prior_audit": audit,
        "coding_note": {
            "preregistered": "flag and parameter prices from alpha.81/82 carried unchanged",
            "sensitivity": "alpha.82 critical values apply: reuse flag 4.708 bit, label price 2.670 bit",
            "unchanged": True,
        },
        "overall": verdict["state"],
        "machine": verdict,
        "scope": verdict.get("scope"),
    }
    out = pathlib.Path(__file__).resolve().parents[1] / "artifacts" / "alpha83_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"overall: {report['overall']}")
    for gate in gates:
        print(f"  {gate['name']}: {'pass' if gate['passed'] else 'FAIL'}")
    g3 = by_name["G3_heldout_prediction"]
    print(f"held-out: {g3['mean_accuracy']:.3f} vs baseline {g3['mean_baseline']:.3f} "
          f"(LCB {g3['lcb_difference']:+.3f})")
    g4 = by_name["G4_cross_generator_invariance"]
    first = g4["per_seed"][0]["status_by_mechanism"]
    print("transfer:", ", ".join(f"{k}={v}" for k, v in sorted(first.items())))
    g6 = by_name["G6_selection_payoff"]
    print("payoff by arm:", {k: round(v, 3) for k, v in g6["mean_by_arm"].items()})
    print("primary contrast:", g6["primary_contrast"]["contrast"],
          f"{g6['primary_contrast']['mean_difference']:+.3f}",
          f"LCB {g6['primary_contrast']['lcb_difference']:+.3f}",
          f"threshold {g6['primary_contrast']['threshold']:.3f}")
    print(f"prior audit: {audit['passed']} (author independence: {audit['author_independence']})")
    print(f"wrote {out.relative_to(out.parents[2])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
