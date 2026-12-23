"""Build the alpha.71 scale benchmark for conditional slot statistics.

The alpha.70 corpora were 6-15 sentences. That is enough to show a mechanism but
not enough to claim it holds under a realistic filler vocabulary. This corpus
keeps the same construction (a marker agrees with the subject) and scales it to
a vocabulary where the marginal baseline is much harder to beat by accident.

Design:
  * two surface templates, so a single template cannot be memorised;
  * 20 subjects in two agreement classes, 30 objects, so the fill vocabulary is
    large relative to the number of training sentences;
  * the marker is a deterministic function of the subject's class, therefore
    fully predictable from context and never from the marginal;
  * holdout combinations are excluded from training.

Run: python3 scripts/build_alpha71_scale_benchmark.py
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples" / "structural_discovery" / "alpha71_agreement_scale.json"

SUBJECTS = [
    ("nara", "a"), ("beko", "a"), ("quill", "b"), ("zorp", "b"), ("tavi", "a"),
    ("runi", "b"), ("meko", "a"), ("sabu", "b"), ("lome", "a"), ("dazi", "b"),
    ("kero", "a"), ("vani", "b"), ("puno", "a"), ("gesh", "b"), ("hiba", "a"),
    ("juno", "b"), ("maku", "a"), ("neso", "b"), ("obri", "a"), ("pela", "b"),
]
MARKER = {"a": "mi", "b": "mu"}
OBJECTS = [f"o{i:02d}" for i in range(1, 31)]
TEMPLATES = [
    ("t1", ["ka", "{S}", "{M}", "JOIN", "zu", "{O}", "lo"]),
    ("t2", ["po", "{S}", "{M}", "ne", "{O}", "ta"]),
]


def _row(rid: str, template: list[str], subject: str, marker: str, obj: str) -> dict:
    return {"id": rid,
            "tokens": [token.format(S=subject, M=marker, O=obj) for token in template],
            "agreement": f"{subject}:{marker}", "object": obj}


def main() -> None:
    training, holdout = [], []
    counter = 0
    for name, template in TEMPLATES:
        for si, (subject, cls) in enumerate(SUBJECTS):
            marker = MARKER[cls]
            for oi, obj in enumerate(OBJECTS):
                # Every 20th combination is withheld so the holdout holds no
                # exact training duplicate.
                if (si + oi) % 20 == 0:
                    counter += 1
                    holdout.append(_row(f"ho-{counter:04d}", template, subject, marker, obj))
                else:
                    counter += 1
                    training.append(_row(f"tr-{counter:04d}", template, subject, marker, obj))
    payload = {"schema_version": 1,
               "provenance": "alpha.71 scale benchmark: marker agrees with subject across two templates",
               "design": ("20 subjects in two agreement classes, 30 objects, two surface templates; "
                          "the marker is a deterministic function of the subject's class"),
               "vocabulary": {"subjects": [s for s, _ in SUBJECTS],
                              "markers": sorted(set(MARKER.values())),
                              "objects": OBJECTS},
               "training": training, "holdout": holdout,
               "annotation_policy": ("agreement and object fields are evaluation-only; induction consumes "
                                     "ids and tokens")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(training)} train / {len(holdout)} holdout)")


if __name__ == "__main__":
    main()