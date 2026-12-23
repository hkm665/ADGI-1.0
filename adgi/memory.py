from __future__ import annotations
import json
from pathlib import Path
from .models import RunRecord


class JsonlMemory:
    """Append-only run history; records are never silently overwritten."""
    def __init__(self, path: str | Path = "artifacts/runs.jsonl") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: RunRecord) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
