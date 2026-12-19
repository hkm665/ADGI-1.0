"""Fresh-interpreter worker for benchmark checkpoint round-trip verification."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

if __name__ == "__main__" and ("--help" in sys.argv or "-h" in sys.argv):
    print("usage: python -m adgi.checkpoint_roundtrip_worker PAYLOAD.json")
    print("Restore and verify a long-context checkpoint in a fresh process.")
    print("Install native support with: pip install 'adgi[native]'")
    raise SystemExit(0)

from .long_context_benchmark import _checkpoint_round_trip
from .native_transformer import NativeTransformerConfig


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        raise SystemExit("usage: python -m adgi.checkpoint_roundtrip_worker PAYLOAD.json")
    payload = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    config = NativeTransformerConfig(**payload.pop("config"))
    parent_process_id = payload.pop("parent_process_id")
    report = _checkpoint_round_trip(config=config, **payload)
    report["round_trip_process_id"] = os.getpid()
    report["parent_process_id"] = parent_process_id
    report["fresh_process"] = os.getpid() != parent_process_id
    report["scope"] = (
        "fresh OS process restored the on-disk checkpoint written by the benchmark; "
        "not evidence that the 614400-byte canonical optimizer run has completed"
    )
    if not report["fresh_process"]:
        raise AssertionError("checkpoint worker did not run in a fresh process")
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
