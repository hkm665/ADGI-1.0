import pytest

from scripts.generate_cmr_capacity_corpus import plan_corpus_documents
from scripts.run_cmr_capacity_sweep import _training_plan


@pytest.mark.parametrize(
    ("length", "expected_total", "expected_train", "expected_steps"),
    [
        (1024, 1280, 1024, 16),
        (4096, 320, 256, 16),
        (16384, 80, 64, 16),
        (65536, 20, 16, 16),
    ],
)
def test_generated_corpus_plan_matches_capacity_sweep_defaults(
    length, expected_total, expected_train, expected_steps
):
    generated = plan_corpus_documents(
        length, 1_048_576, 65_536, validation_fraction=0.20,
        budget_tolerance=0.01,
    )
    sweep = _training_plan(length, 1_048_576, 65_536, 0.01)

    assert generated["total_documents"] == expected_total
    assert generated["training_documents"] == expected_train
    assert generated["optimizer_steps_per_epoch"] == expected_steps
    assert generated["documents_per_step"] == sweep["documents_per_step"]
    assert generated["training_documents"] == sweep["training_documents"]
    assert generated["training_target_tokens_per_epoch"] == sweep["training_target_tokens_per_epoch"]


def test_small_budget_plan_uses_whole_documents_and_exact_split_count():
    plan = plan_corpus_documents(
        32, 310, 62, validation_fraction=0.20, budget_tolerance=0.01,
    )
    assert plan["documents_per_step"] == 2
    assert plan["optimizer_steps_per_epoch"] == 5
    assert plan["training_documents"] == 10
    assert plan["total_documents"] - plan["heldout_documents"] == 10


def test_generator_rejects_unachievable_token_budget():
    with pytest.raises(ValueError, match="cannot meet training-token budget"):
        plan_corpus_documents(
            1024, 1_000_000, 65_536, validation_fraction=0.20,
            budget_tolerance=0.0001,
        )
