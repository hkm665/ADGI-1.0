#!/usr/bin/env python3
"""Validate a complete, matched A0-A9 Native experiment manifest matrix."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from adgi.native_experiment_manifest import validate_experiment_matrix


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", action="append", required=True, metavar="JSON",
        help="path to one sealed run-manifest JSON; repeat for all A0-A9 runs",
    )
    parser.add_argument("--minimum-seeds", type=int, default=3)
    args = parser.parse_args(argv)
    manifests: list[dict[str, Any]] = []
    for raw_path in args.manifest:
        path = Path(raw_path)
        try:
            with path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"cannot read manifest {path}: {exc}")
        if not isinstance(value, dict):
            parser.error(f"manifest {path} must contain a JSON object")
        manifests.append(value)
    try:
        report = validate_experiment_matrix(
            manifests, minimum_seeds=args.minimum_seeds,
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
