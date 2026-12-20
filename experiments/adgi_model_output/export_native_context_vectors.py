"""Export ADGI-native contextual vectors for the document-disjoint evaluator.

The CLI loads only checkpoints whose exact codec metadata and model code
identities pass the strict native checkpoint loader.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from adgi.natural_language_codec import FixedWidthNaturalLanguageCodec
from adgi.native_code_checkpoint import load_native_code_checkpoint


REQUIRED_FIELDS = {
    "document_id", "text", "expression", "start_char", "end_char", "code", "sense_id"
}


def export_native_context_vectors(
    records: Sequence[Mapping],
    model,
    codec: FixedWidthNaturalLanguageCodec,
    *,
    batch_size: int = 16,
) -> list[dict]:
    """Pool one ADGI-native hidden vector for each annotated expression span.

    start_char/end_char are Python Unicode code-point offsets into the original
    text. The annotated expression must correspond to exactly one registered
    ADGI code unit; multi-code expressions are rejected rather than silently
    assigning an arbitrary aggregate to one code.
    """
    if not isinstance(codec, FixedWidthNaturalLanguageCodec):
        raise TypeError("codec must be FixedWidthNaturalLanguageCodec")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    rows = list(records)
    if not rows:
        raise ValueError("at least one annotated occurrence is required")
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        missing = REQUIRED_FIELDS - row.keys()
        if missing:
            raise ValueError(f"record {index} is missing fields {sorted(missing)}")
        for field in ("document_id", "text", "expression", "sense_id"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"record {index} field {field} must be non-empty text")
        for field in ("start_char", "end_char", "code"):
            if isinstance(row[field], bool) or not isinstance(row[field], int):
                raise TypeError(f"record {index} field {field} must be an integer")
        if row["start_char"] < 0 or row["end_char"] <= row["start_char"] or row["end_char"] > len(row["text"]):
            raise ValueError(f"record {index} has an invalid source-character span")
        if row["text"][row["start_char"]:row["end_char"]] != row["expression"]:
            raise ValueError(f"record {index} expression does not match its original-text span")
        if codec.decode([row["code"]]) != row["expression"]:
            raise ValueError(f"record {index} expression does not match the supplied ADGI code")
        if "language" in row and (not isinstance(row["language"], str) or not row["language"].strip()):
            raise ValueError(f"record {index} language must be non-empty text when supplied")
        if "split" in row and (
            not isinstance(row["split"], str)
            or row["split"] not in {"train", "validation", "test"}
        ):
            raise ValueError(f"record {index} split must be train, validation, or test")

    if not callable(getattr(model, "encode_texts", None)):
        raise TypeError("model must expose encode_texts(codec, texts)")
    pooler = getattr(model, "encoder", model)
    if not callable(getattr(pooler, "pool_character_span", None)):
        raise TypeError("model must expose pool_character_span through itself or its encoder")

    output = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        encoded = model.encode_texts(codec, [row["text"] for row in batch])
        hidden = encoded["hidden_states"]
        offsets = encoded["offsets"]
        for batch_index, row in enumerate(batch):
            expected = (row["code"], row["start_char"], row["end_char"])
            matches = [item for item in offsets[batch_index] if item == expected]
            if len(matches) != 1:
                raise ValueError(
                    f"record {start + batch_index} span is not represented by exactly one matching ADGI code unit"
                )
            vector = pooler.pool_character_span(
                hidden, offsets, batch_index, row["start_char"], row["end_char"]
            )
            result = {
                "document_id": row["document_id"],
                "expression": row["expression"],
                "code": row["code"],
                "sense_id": row["sense_id"],
                "context_text": row["text"],
                "context_vector": vector.detach().float().cpu().tolist(),
            }
            if "language" in row:
                result["language"] = row["language"]
            if "split" in row:
                result["split"] = row["split"]
            output.append(result)
    return output


def write_jsonl(records: Iterable[Mapping], path: str | Path) -> int:
    """Write exported occurrence records as UTF-8 JSONL and return row count."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
    return count



def load_annotation_jsonl(path: str | Path) -> list[dict]:
    """Load annotated occurrence JSONL; each row is validated by the exporter."""
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on annotation line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"annotation line {line_number} must be a JSON object")
            rows.append(row)
    if not rows:
        raise ValueError("annotation JSONL must contain at least one occurrence")
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, help="JSONL of human-annotated expression spans")
    parser.add_argument("--codebook", required=True, help="JSON from codec.to_metadata()")
    parser.add_argument("--checkpoint", required=True, help="Validated native best.pt or last.pt")
    parser.add_argument("--output", required=True, help="Output occurrence-vector JSONL")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    codec_metadata = json.loads(Path(args.codebook).read_text(encoding="utf-8"))
    codec = FixedWidthNaturalLanguageCodec.from_metadata(codec_metadata)
    model, checkpoint_info = load_native_code_checkpoint(
        args.checkpoint, codec, device=args.device
    )
    annotations = load_annotation_jsonl(args.annotations)
    vectors = export_native_context_vectors(
        annotations, model, codec, batch_size=args.batch_size
    )
    count = write_jsonl(vectors, args.output)
    print(json.dumps({
        "exported_occurrences": count,
        "output": str(args.output),
        "codebook_sha256": codec.codebook_sha256,
        "checkpoint": checkpoint_info,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
