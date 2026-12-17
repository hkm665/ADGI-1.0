import pytest

from scripts.generate_cmr_capacity_corpus import (
    _total_document_count_for_split,
    _training_document_count,
)
from scripts.run_cmr_capacity_sweep import _training_plan


@pytest.mark.parametrize(
    ("length", "expected_train_documents", "expected_total_documents"),
    [
        (1024, 1024, 1280),
        (4096, 256, 320),
        (16384, 64, 80),
        (65536, 16, 20),
    ],
)
def test_default_capacity_corpus_sizes_match_sweep_training_budget(length, expected_train_documents, expected_total_documents):
    train_count = _training_document_count(length, 1_048_576, 65_536, 0.01)
    total_count = _total_document_count_for_split(train_count, 0.20)
    sweep_plan = _training_plan(length, 1_048_576, 65_536, 0.01)
    assert train_count == expected_train_documents
    assert total_count == expected_total_documents
    assert total_count - round(total_count * 0.20) == expected_train_documents
    assert train_count == sweep_plan["training_documents"]
    assert sweep_plan["optimizer_steps_per_epoch"] == 16


def test_training_document_count_rejects_unachievable_token_budget():
    with pytest.raises(ValueError, match="cannot meet training-token budget"):
        _training_document_count(1024, 1_048_576, 65_536, 0.0005)


def test_split_count_rejects_invalid_validation_fraction():
    with pytest.raises(ValueError, match="validation fraction"):
        _total_document_count_for_split(12, 1.0)
