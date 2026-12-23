"""Write the ACS 0.5 report: raw-data entry, four gates, calibration, replication."""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from adgi.acs.runner import run_acs05  # noqa: E402


def main() -> int:
    report = run_acs05()
    out = pathlib.Path("artifacts/acs05_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"overall: {report['overall']}")
    for gate in report["gates"]:
        print(f"  {gate['name']}: {'pass' if gate['passed'] else 'FAIL'}")
    c = report["comparison"]
    print(f"gamma {c['interaction_gamma']:+.4f}  LCB {report['gates'][-1]['gamma']['lcb']:+.4f}")
    print(f"calibration passed: {report['calibration']['passed']} "
          f"(beats constant: {report['calibration']['beats_constant_auc']})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
