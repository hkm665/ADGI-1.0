import json
from types import SimpleNamespace

import torch

from adgi.native_tokenizer_artifact import save_tokenizer_artifact
from adgi.native_transformer import ByteTokenizer
from scripts.run_cmr_capacity_sweep import (
    _training_plan, _validate_measured_training_budgets, run_sweep,
)


def test_capacity_sweep_runs_one_paired_smoke_case_and_persists_identity(tmp_path):
    corpus_dir = tmp_path / "data" / "128"
    corpus_dir.mkdir(parents=True)
    corpus = corpus_dir / "corpus.jsonl"
    rows = [
        {
            "id": f"capacity-doc-{index}",
            "text": (f"document {index} unique key value memory test. " * 4),
            "license_status": "internal_owned",
            "license_ref": "generated-test-fixture",
            "acquisition_ref": "generated-test-fixture",
            "split_family_id": f"family-{index}",
        }
        for index in range(5)
    ]
    corpus.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    tokenizer_path = tmp_path / "tokenizer.json"
    save_tokenizer_artifact(ByteTokenizer(), tokenizer_path)
    output_dir = tmp_path / "sweep"
    args = SimpleNamespace(
        data_root=str(tmp_path / "data"),
        tokenizer_artifact=str(tokenizer_path),
        output_dir=str(output_dir),
        lengths=[128],
        seeds=[17],
        length_tolerance=0.9,
        profile="smoke",
        chunk_size=8,
        memory_slots=4,
        chunk_latents=2,
        gradient_horizon_chunks=2,
        memory_aux_loss_coefficient=0.05,
        validation_fraction=0.25,
        training_token_budget=4 * 127,
        target_tokens_per_step=2 * 127,
        budget_tolerance=0.9,
        epochs=1,
        learning_rate=1e-3,
        weight_decay=0.0,
        device="cpu",
    )

    torch.set_num_threads(1)
    result = run_sweep(args)

    assert result["status"] == "MEASURED"
    assert result["classification"] == "RESEARCH_ONLY_PAIRED_MEMORY_ON_OFF"
    assert len(result["runs"]) == 1
    run = result["runs"][0]
    assert run["run_id"] == "tokens-128-seed-17"
    assert run["corpus_validation"]["split_family_overlap_count"] == 0
    assert run["memory_state_layout"]["storage_bytes"] == 4 * 32 * 4
    assert run["optimizer_steps"] == 2
    assert run["training_target_tokens"] == sum(run["tokens_per_optimizer_step"])
    assert len(run["tokens_per_optimizer_step"]) == 2
    assert run["training_memory_writes_consumed"] > 0
    assert len(run["checkpoint_sha256"]) == 64
    heldout = run["initial_heldout"]
    assert heldout and heldout[0]["target_coverage_exactly_once"]
    assert heldout[0]["memory_on_late_quarter_target_tokens"] > 0
    assert heldout[0]["memory_off"]["late_quarter_target_tokens"] > 0
    saved = json.loads((output_dir / "capacity-sweep.json").read_text(encoding="utf-8"))
    assert saved["status"] == "MEASURED"
    assert saved["runs"][0]["checkpoint_sha256"] == run["checkpoint_sha256"]



def test_capacity_training_plan_matches_total_and_per_step_token_budgets():
    lengths = [1024, 4096, 16384, 65536]
    plans = [
        _training_plan(length, 1_048_576, 65_536, 0.01)
        for length in lengths
    ]
    assert {plan["optimizer_steps_per_epoch"] for plan in plans} == {16}
    assert all(
        abs(plan["training_target_tokens_per_epoch"] - 1_048_576) / 1_048_576 <= 0.01
        for plan in plans
    )
    assert all(
        abs(plan["target_tokens_per_step"] - 65_536) / 65_536 <= 0.01
        for plan in plans
    )


def test_capacity_training_plan_rejects_unfair_budget():
    import pytest

    with pytest.raises(ValueError, match="training-token budget"):
        _training_plan(65_536, 100_000, 65_536, 0.01)



def test_capacity_budget_validation_uses_budget_tolerance_not_length_tolerance():
    import pytest

    # A 3% mismatch must fail under the 1% training-budget contract even if
    # document-length acceptance is configured more loosely at 5%.
    with pytest.raises(RuntimeError, match="requested training-token budget"):
        _validate_measured_training_budgets([1_030_000, 1_000_000], 1_000_000, 0.01)


def test_capacity_budget_validation_checks_pairwise_spread():
    import pytest

    # Both arms are within 1% of the nominal budget, but their spread exceeds 1%.
    with pytest.raises(RuntimeError, match="differ from one another"):
        _validate_measured_training_budgets([1_009_000, 991_000], 1_000_000, 0.01)
