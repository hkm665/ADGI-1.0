"""Compare native ADGI code-unit counts with a pinned external tokenizer.

The adapter is deliberately optional: the repository core stays dependency-free.
An adapter module must expose load_tokenizer() returning an object with:
  encode(text) -> a sequence of token IDs/units
  metadata -> mapping with name, version, revision, normalization_policy
The exact same original text is passed to both encoders.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Mapping, Sequence

from experiments.adgi_model_output.benchmark_compact_symbol_codec import (
    load_measurement_corpus,
)
from adgi.natural_language_codec import FixedWidthNaturalLanguageCodec


_REQUIRED_METADATA = ("name", "version", "revision", "normalization_policy")


def _adapter_metadata(adapter) -> dict:
    metadata = getattr(adapter, "metadata", None)
    if not isinstance(metadata, Mapping):
        raise ValueError("tokenizer adapter metadata must be a mapping")
    missing = [key for key in _REQUIRED_METADATA if not isinstance(metadata.get(key), str) or not metadata[key].strip()]
    if missing:
        raise ValueError("tokenizer adapter metadata missing non-empty fields: " + ", ".join(missing))
    return {key: metadata[key] for key in _REQUIRED_METADATA}


def _token_count(adapter, text: str) -> int:
    encoded = adapter.encode(text)
    if isinstance(encoded, (str, bytes)) or not isinstance(encoded, Sequence):
        raise TypeError("tokenizer encode(text) must return a sequence of token units")
    return len(encoded)


def benchmark_sequence_lengths(
    rows: Sequence[Mapping[str, str]],
    codec: FixedWidthNaturalLanguageCodec,
    tokenizer_adapter,
) -> dict:
    """Compare sequence lengths without changing or normalizing source text."""
    if not rows:
        raise ValueError("evaluation corpus must not be empty")
    metadata = _adapter_metadata(tokenizer_adapter)
    details = []
    adgi_total = tokenizer_total = 0
    for row in rows:
        document_id, text = row.get("document_id"), row.get("text")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("every row requires a non-empty document_id")
        if not isinstance(text, str):
            raise ValueError(f"document {document_id!r} text must be a string")
        adgi_count = len(codec.encode(text, add_bos=False, add_eos=False))
        tokenizer_count = _token_count(tokenizer_adapter, text)
        adgi_total += adgi_count
        tokenizer_total += tokenizer_count
        details.append({
            "document_id": document_id,
            "original_utf8_bytes": len(text.encode("utf-8")),
            "adgi_native_code_units": adgi_count,
            "tokenizer_units": tokenizer_count,
            "adgi_to_tokenizer_ratio": (
                adgi_count / tokenizer_count if tokenizer_count else None
            ),
        })
    ratios = [row["adgi_to_tokenizer_ratio"] for row in details if row["adgi_to_tokenizer_ratio"] is not None]
    return {
        "schema": "adgi-native-vs-tokenizer-sequence-length-v1",
        "tokenizer": metadata,
        "input_policy": {
            "text_source": "original JSONL text field passed unchanged to both encoders",
            "adgi_special_tokens": "BOS/EOS excluded",
            "tokenizer_special_tokens": "adapter-defined; must be declared in adapter metadata normalization_policy",
            "normalization_by_benchmark": "none",
        },
        "document_count": len(details),
        "totals": {
            "adgi_native_code_units": adgi_total,
            "tokenizer_units": tokenizer_total,
            "adgi_to_tokenizer_ratio": (
                adgi_total / tokenizer_total if tokenizer_total else None
            ),
            "tokenizer_units_saved": tokenizer_total - adgi_total,
        },
        "per_document_ratio": {
            "mean": mean(ratios) if ratios else None,
            "median": median(ratios) if ratios else None,
            "min": min(ratios) if ratios else None,
            "max": max(ratios) if ratios else None,
        },
        "documents": details,
        "interpretation": (
            "This measures model-facing sequence units only. It does not measure "
            "serialized bytes, training FLOPs, throughput, or language quality. "
            "A ratio below 1 means fewer ADGI native code units on this corpus; "
            "it is not by itself evidence of lower end-to-end cost."
        ),
    }


def _load_adapter(path: str):
    adapter_path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("adgi_external_tokenizer_adapter", adapter_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load tokenizer adapter from {adapter_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    factory = getattr(module, "load_tokenizer", None)
    if not callable(factory):
        raise ValueError("adapter module must define load_tokenizer()")
    return factory()


def _manifest(path: str, record_count: int) -> dict:
    source = Path(path)
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return {"file_name": source.name, "sha256": digest.hexdigest(), "bytes": size, "records": record_count}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="JSONL with document_id and original text")
    parser.add_argument("--codebook", required=True, help="JSON from codec.to_metadata()")
    parser.add_argument("--tokenizer-adapter", required=True, help="Trusted Python adapter file implementing load_tokenizer()")
    parser.add_argument("--output", required=True, help="Output JSON report")
    args = parser.parse_args(argv)
    rows = load_measurement_corpus(args.corpus)
    codec = FixedWidthNaturalLanguageCodec.from_metadata(
        json.loads(Path(args.codebook).read_text(encoding="utf-8"))
    )
    adapter = _load_adapter(args.tokenizer_adapter)
    report = benchmark_sequence_lengths(rows, codec, adapter)
    report["source_manifest"] = {
        "evaluation_corpus": _manifest(args.corpus, len(rows)),
        "lexical_codebook": _manifest(args.codebook, len(codec.entries)),
        "tokenizer_adapter": _manifest(args.tokenizer_adapter, 1),
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
