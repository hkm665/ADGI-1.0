import json
from types import SimpleNamespace

import torch

from adgi.native_tokenizer_artifact import save_tokenizer_artifact
from adgi.native_transformer import ByteTokenizer
from scripts.run_multidocument_cmr_pretrain import run


def test_multidocument_cmr_pretrain_resets_documents_and_updates_memory(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    rows = [
        {
            "id": f"doc-{i}",
            "text": (f"document {i} causal memory training sequence. " * 12),
            "license_status": "internal_owned",
            "license_ref": "internal-test-fixture",
            "acquisition_ref": "generated-test-fixture",
        }
        for i in range(4)
    ]
    corpus.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    tokenizer_path = tmp_path / "tokenizer.json"
    save_tokenizer_artifact(ByteTokenizer(), tokenizer_path)
    checkpoint = tmp_path / "cmr.pt"
    report_path = tmp_path / "report.json"
    args = SimpleNamespace(
        data=str(corpus), tokenizer_artifact=str(tokenizer_path),
        output=str(checkpoint), report=str(report_path), profile="smoke",
        chunk_size=8, memory_slots=4, chunk_latents=2,
        gradient_horizon_chunks=2, memory_aux_loss_coefficient=0.05,
        validation_fraction=0.25, documents_per_step=2, epochs=1,
        learning_rate=1e-3, weight_decay=0.0, seed=17, device="cpu",
    )

    torch.set_num_threads(1)
    result = run(args)

    assert result["status"] == "MEASURED"
    assert result["training_memory_writes_consumed"] > 0
    assert result["memory_state_layout"]["shape"] == [1, 4, 32]
    assert result["memory_state_layout"]["storage_bytes"] == 4 * 32 * 4
    assert result["cmr_updated_parameter_count"] > 0
    assert result["optimizer_steps"] > 0
    assert len(result["initial_heldout"]) == 1
    assert result["initial_heldout"][0]["target_coverage_exactly_once"]
    assert result["initial_heldout"][0]["memory_state_bytes"] == 4 * 32 * 4
    assert result["initial_heldout"][0]["memory_on_late_quarter_target_tokens"] > 0
    assert result["initial_heldout"][0]["memory_off"]["late_quarter_target_tokens"] > 0
    assert result["initial_heldout"][0]["late_quarter_loss_delta_on_minus_off"] is not None
    assert result["initial_heldout"][0]["target_tokens"] == (
        result["initial_heldout"][0]["memory_off"]["target_tokens"]
    )
    train_stats = result["history"][0]["train"]
    assert train_stats["lm_loss_nats_per_token"] > 0
    assert train_stats["memory_aux_loss_per_write"] >= 0
    assert train_stats["cmr_gradient_l2_by_parameter"]
    assert any(value > 0 for value in train_stats["cmr_gradient_l2_by_parameter"].values())
    assert checkpoint.is_file() and report_path.is_file()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["schema"] == "adgi-long-context-causal-checkpoint-v3"
    assert saved["global_step"] == result["optimizer_steps"]
    assert all(
        item["target_coverage_exactly_once"]
        for epoch in result["history"]
        for item in epoch["heldout"]
    )
    assert all(
        item["memory_writes_consumed"] > 0
        for epoch in result["history"]
        for item in epoch["heldout"]
    )
    assert all(
        item["memory_on_late_quarter_target_tokens"] > 0
        and item["memory_off"]["late_quarter_target_tokens"] > 0
        for epoch in result["history"]
        for item in epoch["heldout"]
    )


def test_document_reset_audit_is_explicit_and_never_reuses_previous_state(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    rows = [
        {"id": f"reset-doc-{i}", "text": (f"reset document {i} " * 18),
         "license_status": "internal_owned", "license_ref": "fixture",
         "acquisition_ref": "fixture"}
        for i in range(5)
    ]
    corpus.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    tokenizer_path = tmp_path / "tokenizer.json"
    save_tokenizer_artifact(ByteTokenizer(), tokenizer_path)
    args = SimpleNamespace(
        data=str(corpus), tokenizer_artifact=str(tokenizer_path),
        output=str(tmp_path / "reset.pt"), report=str(tmp_path / "reset.json"),
        profile="smoke", chunk_size=8, memory_slots=4, chunk_latents=2,
        gradient_horizon_chunks=2, memory_aux_loss_coefficient=0.05,
        validation_fraction=0.2, documents_per_step=2, epochs=1,
        learning_rate=1e-3, weight_decay=0.0, seed=19, device="cpu",
    )
    torch.set_num_threads(1)
    result = run(args)
    audit = result["document_reset_audit"]
    assert audit["reset_count"] == sum(item["split"] == "train" for item in result["documents"])
    assert audit["cross_document_memory_reads"] == 0
    assert audit["initial_empty_state_digest"]
    assert all(event["post_reset_matches_initial_empty"] for event in audit["events"])
    assert all(not event["memory_state_passed_from_previous_document"] for event in audit["events"])
    assert all(event["cross_document_memory_reads"] == 0 for event in audit["events"])


def test_token_budget_grouping_requires_exact_equal_target_tokens():
    from scripts.run_multidocument_cmr_pretrain import _group_documents_by_target_budget
    rows = [(None, [1, 2, 3]), (None, [1, 2, 3]), (None, [1, 2, 3]), (None, [1, 2, 3])]
    groups = _group_documents_by_target_budget(rows, 4)
    assert len(groups) == 2
    assert [sum(len(ids) - 1 for _, ids in group) for group in groups] == [4, 4]
    try:
        _group_documents_by_target_budget(rows[:3], 4)
    except ValueError as exc:
        assert "exact optimizer-step budget" in str(exc)
    else:
        raise AssertionError("inexact final optimizer step must fail closed")
