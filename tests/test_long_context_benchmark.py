from pathlib import Path

import pytest

from adgi.long_context_benchmark import _load_exact_utf8_source
from adgi.native_transformer import ByteTokenizer


def test_synthetic_benchmark_source_has_exact_utf8_byte_count():
    source = _load_exact_utf8_source(None, 614_400)
    assert len(source) == 614_400
    assert source.decode("utf-8", errors="strict").encode("utf-8") == source


def test_supplied_source_is_exactly_truncated_to_requested_utf8_bytes(tmp_path: Path):
    source = ("ADGI 长上下文训练数据。" * 50_000).encode("utf-8")
    path = tmp_path / "source.txt"
    path.write_bytes(source)
    # Choose a boundary ending on a complete UTF-8 code point.
    expected = source[:614_400]
    while True:
        try:
            expected.decode("utf-8", errors="strict")
            break
        except UnicodeDecodeError:
            expected = expected[:-1]
    result = _load_exact_utf8_source(str(path), len(expected))
    assert result == expected
    assert len(result) == len(expected)


def test_supplied_source_rejects_truncation_inside_utf8_codepoint(tmp_path: Path):
    path = tmp_path / "source.txt"
    path.write_bytes("中".encode("utf-8"))
    with pytest.raises(UnicodeDecodeError):
        _load_exact_utf8_source(str(path), 1)


def test_byte_tokenizer_counts_one_token_per_source_byte_plus_specials():
    source = _load_exact_utf8_source(None, 614_400).decode("utf-8")
    tokens = ByteTokenizer().encode(source, add_bos=True, add_eos=True)
    assert len(tokens) == len(source.encode("utf-8")) + 2
