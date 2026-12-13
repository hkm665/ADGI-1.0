"""Run the ACS 0.2 protocol end to end and write the report.

Nothing here decides anything: the runner does, under the registration object passed in. This
script exists so that the experiment can be re-run from a clean checkout with one command and
produce byte-comparable structure.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from adgi.acs.runner import default_registration, run   # noqa: E402


def summarise(report: dict) -> str:
    lines = []
    lines.append(f"overall: {report['overall']}")
    if report["overall"] == "blocked":
        lines.append(f"blocked: {report['blocked_reason']}")
        return "\n".join(lines)
    gate = report["L0_h_gate"]
    for mode, gate_report in gate.items():
        metrics = gate_report["metrics"]
        lines.append(f"H-Gate {mode}: {gate_report['status']}  "
                     f"recognise={metrics['recognition_rate']} gain={metrics['prediction_gain']} "
                     f"invariance={metrics['relation_invariance']} "
                     f"migration={metrics['error_migration_rate']}")
    lines.append(f"router exact match: {report['L1_router']['exact_match_rate']} "
                 f"(explicit unknown-gap case handled: "
                 f"{report['L1_router']['unknown_gap_not_forced']})")
    for name, verdict in report["L2_signals"].items():
        lines.append(f"{name}: {verdict['status']}  delta={verdict['point']}  "
                     f"CI={verdict['ci']}  p={verdict.get('p_raw')}")
    power = report["L3_effect"].get("power", {})
    if power:
        lines.append(f"power: sd={power['sd']} required_n={power['required_n']} "
                     f"-> {power['verdict']} at n={power['observed_n']}")
    for cell, data in report["L4_counterfactuals"]["cells"].items():
        if data["valid"]:
            lines.append(f"{cell}: " + ", ".join(
                f"{s} {g['vs_random']:+.4f}" for s, g in data["gains"].items()))
        else:
            lines.append(f"{cell}: invalid ({data['check']})")
    attribution = report["L4_counterfactuals"].get("attribution")
    if attribution:
        lines.append(f"specificity: {attribution['specificity_established']} "
                     f"({attribution['reason']})")
    lines.append(f"L5 transfer: {report['L5_transfer']['status']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="artifacts/acs02_report.json")
    parser.add_argument("--seeds", default="", help="comma separated; overrides the registration")
    parser.add_argument("--delta", type=float, default=None)
    args = parser.parse_args(argv)

    registration = default_registration()
    if args.delta is not None:
        registration = dataclasses.replace(registration, delta=args.delta,
                                           delta_rationale="overridden on the command line")
    if args.seeds:
        seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
        registration = dataclasses.replace(registration, seeds=seeds)

    report = run(registration)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summarise(report))
    print(f"\nreport -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())