"""Generate a corpus that needs five varying positions, to test the slot ceiling.

With ``max_slots`` capped at 4 this corpus is unrepresentable by construction, which
is the point: the ceiling used to be a property of the code, not of the data.

Run: python3 scripts/build_alpha72_five_variable.py
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "examples" / "structural_discovery"

FRAME_HEAD = ["ka"]
FRAME_TAIL = ["lo"]
VALUES = ["v1", "v2", "v3"]


def main():
    rows = []
    for combo in itertools.product(VALUES, repeat=5):
        tokens = FRAME_HEAD + list(combo) + FRAME_TAIL
        spans = [{"start": 0, "end": len(tokens)}]
        for i in range(1, 6):
            spans.append({"start": i, "end": i + 1, "kind": "slot"})
        rows.append({"id": "", "tokens": tokens, "gold_spans": spans})
    rows.sort(key=lambda r: r["tokens"])
    holdout = [r for i, r in enumerate(rows) if i % 17 == 0]
    holdout_ids = {id(r) for r in holdout}
    train = [r for r in rows if id(r) not in holdout_ids]
    for i, r in enumerate(train):
        r["id"] = f"tr-{i:04d}"
    for i, r in enumerate(holdout):
        r["id"] = f"ho-{i:04d}"
    payload = {
        "schema_version": 1,
        "provenance": "alpha.72 ceiling corpus: seven-token frame with five varying positions",
        "design": {"fixed_tokens": 2, "slot_positions": 5, "values": len(VALUES),
                   "note": "no model with max_slots <= 4 can express this corpus"},
        "training": train,
        "holdout": holdout,
        "annotation_policy": "gold spans come from the generator, never from a model output",
    }
    path = OUT / "alpha72_five_variable.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)} ({len(train)} train / {len(holdout)} holdout)")


if __name__ == "__main__":
    main()