"""Run ACS 0.3 (mechanism identification first) and write the report."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from adgi.acs.runner import default_registration, run_acs03   # noqa: E402


def summarise(report: dict) -> str:
    lines = [f"state: {report['overall']}  --  {report['machine']['meaning']}"]
    for step in report["machine"]["trace"]:
        lines.append(f"  {step['stage']:<28}{step['outcome']}")
    if report.get("audit"):
        audit = report["audit"]
        lines.append(f"audit: tau={audit['kendall_tau_mean']} "
                     f"affine={audit['affine_fraction']} "
                     f"slope={audit['affine_slope_range']} "
                     f"distinct scores I/M={audit['distinct_scores_mean']}")
    if report.get("orth"):
        orth = report["orth"]
        lines.append(f"orth: target response={orth['target_response_all']} "
                     f"non-target equivalence={orth['non_target_equivalence_all']} "
                     f"-> established={orth['orthogonality_established']}")
        for name, cell in orth["cells"].items():
            changed = {s: v["mean_abs_change"] for s, v in cell["score_layer"].items()}
            lines.append(f"  {name:<20} target={cell['target']:<15}"
                         + " ".join(f"{s[:1]}={v:+.4g}" for s, v in changed.items()))
    if report.get("factorial"):
        effects = report["factorial"]["main_effects"]
        for signal, value in effects.items():
            lines.append(f"  {signal:<15} effect of compressibility={value['of_compressibility']:+.4f}"
                         f"  of disagreement={value['of_disagreement']:+.4f}")
    if report.get("live_replication"):
        lines.append(f"live: {report['live_replication']['conclusion']}")
    if report.get("design"):
        design = report["design"]
        lines.append(f"design: paired sd={design['paired_sd']} "
                     f"n(Holm,delta)={design['n_for_holm_power']} "
                     f"smallest effect at n={design['feasible_n']}: "
                     f"{design['smallest_detectable_effect']}")
        lines.append(f"  {design['verdict']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="artifacts/acs03_report.json")
    parser.add_argument("--prior", default="artifacts/acs02_report.json")
    parser.add_argument("--feasible-n", type=int, default=100)
    args = parser.parse_args(argv)

    prior = None
    prior_path = pathlib.Path(args.prior)
    if prior_path.exists():
        prior = json.loads(prior_path.read_text())

    report = run_acs03(default_registration(), prior_report=prior,
                       feasible_n=args.feasible_n)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summarise(report))
    print(f"\nreport -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())