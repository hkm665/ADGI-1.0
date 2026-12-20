"""Measure generation collector scan cost with synthetic lease populations.

This is a filesystem microbenchmark, not a production workload simulator.
It reports scan/retention time and does not delete the temporary fixture.
"""
from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

from adgi.generation_lifecycle import collect_old_generations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=int, default=10000)
    parser.add_argument("--leases-per-generation", type=int, default=1)
    args = parser.parse_args(argv)
    if args.generations < 1 or args.leases_per_generation < 0:
        parser.error("generations must be positive and leases-per-generation non-negative")

    with tempfile.TemporaryDirectory(prefix="adgi-generation-gc-bench-") as temp:
        root = Path(temp)
        generations = root / "generations"
        generations.mkdir()
        for index in range(args.generations):
            generation_id = f"generation-{index:08d}"
            lease_dir = generations / generation_id / ".leases"
            lease_dir.mkdir(parents=True)
            for lease_index in range(args.leases_per_generation):
                payload = {
                    "pid": 100000 + lease_index,
                    "host_identity": "benchmark-remote-host|unknown-boot|unknown-pid-namespace",
                    "generation_id": generation_id,
                }
                (lease_dir / f"{lease_index:08d}.json").write_text(
                    json.dumps(payload, sort_keys=True), encoding="utf-8"
                )
        current = f"generation-{args.generations - 1:08d}"
        (root / "CURRENT").write_text(current + "\\n", encoding="utf-8")

        started = time.perf_counter()
        result = collect_old_generations(root, keep_last=1)
        elapsed = time.perf_counter() - started
        print(json.dumps({
            "python": platform.python_version(),
            "platform": platform.platform(),
            "generations_scanned": args.generations,
            "lease_records_created": args.generations * args.leases_per_generation,
            "retained": len(result["retained"]),
            "removed": len(result["removed"]),
            "elapsed_seconds": round(elapsed, 6),
            "generations_per_second": round(args.generations / elapsed, 2) if elapsed else None,
            "note": "Unknown-host leases are intentionally retained; fixture is temporary.",
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
