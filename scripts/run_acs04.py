"""Write the ACS 0.4 report: trace, four-cell cross, architecture decision."""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from adgi.acs.runner import run_acs04  # noqa: E402


def main() -> int:
    report = run_acs04()
    out = pathlib.Path("artifacts/acs04_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    cross = report["cross"]
    print(f"overall: {report['overall']}")
    print(f"interaction gamma: {cross['interaction_gamma']:+.4f}")
    print(f"delta_M {cross['delta_M']:+.4f}  delta_I {cross['delta_I']:+.4f} "
          f"delta_MI {cross['delta_MI']:+.4f}")
    print(f"architecture: {report['architecture']['verdict']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
