"""Deterministic 10k synthetic stress test; not a natural-language benchmark."""
from __future__ import annotations
import json, time, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adgi.abstract_patterns import induce_abstract_patterns, parse_with_abstract_patterns

rows = [
    {"id": f"stress-{i:05d}", "tokens": ["ka", f"a{i % 97}", "mi", "JOIN", "zu", f"b{i % 113}", "lo"]}
    for i in range(10_000)
]
start = time.perf_counter()
model = induce_abstract_patterns({"training": rows, "holdout": []}, min_support=3,
                                 max_window=7, max_slots=2, min_fixed=3)
elapsed = time.perf_counter() - start
parsed = parse_with_abstract_patterns(["ka", "novel_subject", "mi", "JOIN", "zu", "novel_object", "lo"], model)
report = {
    "dataset": "synthetic_generated_stress_only",
    "training_sequences": len(rows),
    "elapsed_seconds": round(elapsed, 6),
    "induced_pattern_count": len(model["patterns"]),
    "pattern_width": model["patterns"][0]["width"] if model["patterns"] else None,
    "slot_positions": model["patterns"][0]["slot_positions"] if model["patterns"] else [],
    "novel_fillers_status": parsed["status"],
    "novel_fillers_coverage": parsed["covered_token_ratio"],
    "fingerprint": model["fingerprint"],
    "claim_boundary": "synthetic throughput/stability stress; not real-language scale or cross-generator evidence"
}
(ROOT / "artifacts" / "alpha69_10k_synthetic_stress.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(report, ensure_ascii=False, indent=2))
