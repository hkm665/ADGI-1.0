"""alpha.82: identity provenance and entity resolution, plus the encoding sensitivity audit."""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from adgi.acs import adversarial, coding_audit, identity_mdl, identity_gates, machine
from adgi.acs.identity import EntityClaim, ObservationIdentity, RecordIdentity, TrustStore, sign
from adgi.acs.resolution import Resolver


def main() -> int:
    gates = identity_gates.run_gates()
    scenarios = adversarial.run_all()
    audit = coding_audit.sweep()
    contamination = identity_mdl.contamination_gain()
    evidence = identity_mdl.evidence_gain()

    try:
        from adgi.acs.runner import run_acs05
        alpha81 = run_acs05()
        alpha81_state = alpha81["overall"]
        alpha81_summary = {"state": alpha81_state,
                           "gamma": alpha81["comparison"]["interaction_gamma"],
                           "lcb": alpha81["gates"][-1].get("gamma", {}).get("lcb"),
                           "calibration_passed": alpha81["calibration"]["passed"]}
    except Exception as exc:                                  # never let a carried state invent one
        alpha81_state, alpha81_summary = None, {"error": repr(exc)}

    verdict = machine.decide_acs06(gates=gates, alpha81_state=alpha81_state)
    report = {
        "protocol": {"experiment": "acs06_identity_provenance",
                     "gates": [g["name"] for g in gates],
                     "note": ("alpha.82 gates are independent of alpha.81's; passing them does not "
                              "move the action-payoff gate")},
        "gates": gates,
        "adversarial": scenarios,
        "adversarial_score": f"{sum(1 for s in scenarios if s['detected'])}/{len(scenarios)}",
        "identity_mdl": {"contamination": contamination, "evidence_gain": evidence},
        "coding_audit": {
            "reference_matches_shipped_encoder": audit["reference"],
            "critical_reuse_flag_bits": audit["critical_reuse_flag_bits"],
            "critical_label_price_bits": audit["critical_label_price_bits"],
            "g1_holds_at_every_tested_flag_cost": all(r["g1_holds"] for r in audit["rows"]),
            "g2_holds_under_all_param_schemes": audit["g2_holds_under_all_param_schemes"],
            "g2_by_scheme": {k: {"gain_bits": v["gain_bits"], "pays": v["pays"]}
                             for k, v in audit["g2_by_scheme"].items()},
            "verdict": ("G1 is robust in the tested range but only up to a computable price; G2 is "
                        "encoding-sensitive and holds only below a computed per-label price"),
        },
        "alpha81_state": alpha81_summary,
        "overall": verdict["state"],
        "machine": verdict,
    }
    out = pathlib.Path(__file__).resolve().parents[1] / "artifacts" / "acs06_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"overall: {report['overall']}")
    for gate in gates:
        print(f"  {gate['name']}: {'pass' if gate['passed'] else 'FAIL'}")
    print(f"adversarial P1-P8: {report['adversarial_score']}")
    print(f"contamination gain: {contamination['gain_bits']:+.4f} bit  "
          f"(evidence gain {evidence['gain_bits']:+.4f})")
    print(f"critical reuse-flag price: {audit['critical_reuse_flag_bits']:.3f} bit  |  "
          f"critical label price: {audit['critical_label_price_bits']:.3f} bit")
    print(f"G2 holds under every param scheme: {audit['g2_holds_under_all_param_schemes']}")
    print(f"alpha.81 carried: {alpha81_state}")
    print(f"wrote {out.relative_to(out.parents[2])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
