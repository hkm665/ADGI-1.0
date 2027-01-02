from __future__ import annotations

import pytest

from adgi.natural_language_codec import FixedWidthNaturalLanguageCodec, InformationUnit
from experiments.adgi_model_output.benchmark_sequence_lengths import benchmark_sequence_lengths


class FakeTokenizer:
    metadata = {
        "name": "fake-whitespace",
        "version": "1.0",
        "revision": "test-fixture",
        "normalization_policy": "split on ASCII whitespace; no special tokens",
    }

    def __init__(self):
        self.seen = []

    def encode(self, text):
        self.seen.append(text)
        return text.split()


def _codec():
    return FixedWidthNaturalLanguageCodec([
        InformationUnit(surface="hello", code=4194304, kind="word", language="en"),
        InformationUnit(surface="world", code=4194305, kind="word", language="en"),
    ])


def test_same_original_text_is_passed_unchanged_to_both_encoders():
    rows = [{"document_id": "d1", "text": "hello  world"}]
    tokenizer = FakeTokenizer()
    report = benchmark_sequence_lengths(rows, _codec(), tokenizer)
    assert tokenizer.seen == ["hello  world"]
    assert report["input_policy"]["normalization_by_benchmark"] == "none"
    assert report["document_count"] == 1
    assert report["totals"]["adgi_native_code_units"] == 4
    assert report["totals"]["tokenizer_units"] == 2


def test_reports_aggregate_and_per_document_ratios():
    rows = [
        {"document_id": "a", "text": "hello world"},
        {"document_id": "b", "text": "hello"},
    ]
    report = benchmark_sequence_lengths(rows, _codec(), FakeTokenizer())
    assert report["totals"]["adgi_to_tokenizer_ratio"] == pytest.approx(4 / 3)
    assert report["per_document_ratio"]["mean"] == pytest.approx(1.25)
    assert report["documents"][0]["original_utf8_bytes"] == len("hello world".encode())


def test_requires_pinned_tokenizer_metadata():
    class MissingMetadata:
        metadata = {"name": "unknown"}

        def encode(self, text):
            return [text]

    with pytest.raises(ValueError, match="metadata missing"):
        benchmark_sequence_lengths([{"document_id": "d", "text": "x"}], _codec(), MissingMetadata())


def test_rejects_non_sequence_tokenizer_output():
    class InvalidTokenizer:
        metadata = FakeTokenizer.metadata

        def encode(self, text):
            return "not-a-token-sequence"

    with pytest.raises(TypeError, match="sequence"):
        benchmark_sequence_lengths([{"document_id": "d", "text": "x"}], _codec(), InvalidTokenizer())


def test_empty_corpus_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        benchmark_sequence_lengths([], _codec(), FakeTokenizer())
