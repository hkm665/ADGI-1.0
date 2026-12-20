"""Bounded-memory iteration over prepared ADGI corpus shards.

Yields encoded examples one at a time; it never materializes the full corpus.
"""
from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Iterator
from experiments.adgi_model_output.train_native_code_lm import encode_document_chunks

def iter_shard_examples(shard_path, codec, *, max_input_length: int, shuffle_buffer_size: int = 0, seed: int = 0) -> Iterator[dict]:
    """Stream encoded chunks with optional deterministic bounded-buffer shuffle."""
    if isinstance(shuffle_buffer_size, bool) or not isinstance(shuffle_buffer_size, int) or shuffle_buffer_size < 0:
        raise ValueError("shuffle_buffer_size must be a non-negative integer")
    rng = random.Random(seed)
    buffer = []
    seen_ids = set()
    with Path(shard_path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"line {line_number} must be a JSON object")
            document_id, text = row.get("document_id"), row.get("text")
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError(f"line {line_number} document_id must be non-empty text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"line {line_number} text must be non-empty text")
            if document_id in seen_ids:
                raise ValueError(f"duplicate document_id in shard: {document_id}")
            seen_ids.add(document_id)
            for chunk_index, sequence in enumerate(encode_document_chunks(text, codec, max_input_length=max_input_length)):
                example = {"document_id": document_id, "chunk_index": chunk_index, "input": sequence[:-1], "target": sequence[1:]}
                if shuffle_buffer_size == 0:
                    yield example
                elif len(buffer) < shuffle_buffer_size:
                    buffer.append(example)
                else:
                    selected = rng.randrange(len(buffer))
                    yield buffer[selected]
                    buffer[selected] = example
    while buffer:
        yield buffer.pop(rng.randrange(len(buffer)))

def iter_batches(examples, batch_size: int):
    """Yield bounded lists from a one-pass example iterator."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    batch = []
    for example in examples:
        batch.append(example)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch