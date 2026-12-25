import json
from types import SimpleNamespace
from unittest import mock

import torch

from adgi.native_tokenizer_artifact import save_tokenizer_artifact
from adgi.native_data import corpus_fingerprint, load_text_documents
from adgi.native_transformer import ByteTokenizer
from adgi.causal_memory_runtime import CausalMemoryState
from scripts.run_multidocument_cmr_pretrain import (
    run, _memory_state_digest, _memory_state_layout, _tensor_payload_bytes,
)



def _write_test_rights_manifest(corpus_path, output_path):
    documents = load_text_documents(corpus_path)
    approval = {
        "schema": "adgi-corpus-rights-approval-v1",
        "approval_status": "approved",
        "training_rights_approved": True,
        "approved_by": "ADGI test fixture reviewer",
        "approval_ref": "test-fixture-only",
        "approved_at": "2026-12-25T00:00:00Z",
        "jurisdictions": ["US"],
        "permitted_uses": ["model_training"],
        "corpus_fingerprint": corpus_fingerprint(documents),
        "document_approvals": [
            {
                "document_id": document.document_id,
                "approval_status": "approved",
                "training_rights_approved": True,
                "reviewer": "ADGI test fixture reviewer",
                "evidence_reference": "test-fixture-only",
                "reviewed_at": "2026-12-25T00:00:00Z",
                "license_status": document.license_status,
                "license_ref": document.license_ref,
                "content_sha256": __import__("hashlib").sha256(
                    document.text.encode("utf-8")
                ).hexdigest(),
            }
            for document in documents
        ],
    }
    output_path.write_text(json.dumps(approval), encoding="utf-8")
    return output_path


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
    rights_path = _write_test_rights_manifest(corpus, tmp_path / "rights.json")
    tokenizer_path = tmp_path / "tokenizer.json"
    save_tokenizer_artifact(ByteTokenizer(), tokenizer_path)
    checkpoint = tmp_path / "cmr.pt"
    report_path = tmp_path / "report.json"
    args = SimpleNamespace(
        data=str(corpus), tokenizer_artifact=str(tokenizer_path),
        approved_corpus_manifest=str(rights_path),
        output=str(checkpoint), report=str(report_path), profile="smoke",
        chunk_size=8, memory_slots=4, chunk_latents=2,
        memory_backend="latent_reducer", causal_retrieval_slots=8,
        causal_temporal_decay=1e-4,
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
    assert result["memory_reset_audit_verified"]
    train_document_count = sum(item["split"] == "train" for item in result["documents"])
    reset_events = result["memory_reset_audit"]
    assert result["memory_reset_count"] == train_document_count * args.epochs
    assert len(reset_events) == result["memory_reset_count"]
    assert reset_events[0]["state_digest_before"] == reset_events[0]["initial_empty_digest"]
    for previous, current in zip(reset_events, reset_events[1:]):
        assert current["state_digest_before"] == previous["document_final_state_digest"]
    assert all(event["state_digest_after"] == event["initial_empty_digest"] for event in reset_events)
    assert all(event["reset_verified"] for event in reset_events)
    assert all(not event["cross_document_state_injected"] for event in reset_events)
    assert len(result["initial_heldout"]) == 1
    assert result["initial_heldout"][0]["target_coverage_exactly_once"]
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
    assert saved["schema"] == "adgi-long-context-causal-checkpoint-v4"
    assert saved["global_step"] == result["optimizer_steps"]
    saved_rights = saved["metadata"]["tokenizer"]["corpus_rights_approval"]
    assert saved_rights["approval_manifest_sha256"] == result["corpus_rights_approval"]["approval_manifest_sha256"]
    assert saved_rights["corpus_fingerprint"] == result["corpus_rights_approval"]["corpus_fingerprint"]
    import hashlib
    metadata_bytes = json.dumps(
        saved["metadata"]["tokenizer"], sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    assert saved["identity"]["tokenizer_metadata_sha256"] == hashlib.sha256(metadata_bytes).hexdigest()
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



def test_multidocument_causal_retrieval_backend_supports_structured_state_and_checkpoint_identity(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    rows = [
        {
            "id": f"causal-doc-{i}",
            "text": (f"causal retrieval document {i} with prior evidence. " * (1 + i)),
            "license_status": "internal_owned",
            "license_ref": "internal-test-fixture",
            "acquisition_ref": "generated-test-fixture",
        }
        for i in range(4)
    ]
    corpus.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    rights_path = _write_test_rights_manifest(corpus, tmp_path / "rights.json")
    tokenizer_path = tmp_path / "tokenizer.json"
    save_tokenizer_artifact(ByteTokenizer(), tokenizer_path)
    checkpoint = tmp_path / "causal-cmr.pt"
    report_path = tmp_path / "causal-report.json"
    args = SimpleNamespace(
        data=str(corpus), tokenizer_artifact=str(tokenizer_path),
        approved_corpus_manifest=str(rights_path),
        output=str(checkpoint), report=str(report_path), profile="smoke",
        chunk_size=8, memory_slots=32, chunk_latents=2,
        memory_backend="causal_retrieval", causal_retrieval_slots=32,
        causal_temporal_decay=1e-4,
        gradient_horizon_chunks=2, memory_aux_loss_coefficient=0.05,
        validation_fraction=0.25, documents_per_step=2, epochs=1,
        learning_rate=1e-3, weight_decay=0.0, seed=29, device="cpu",
    )

    torch.set_num_threads(1)
    result = run(args)

    assert result["status"] == "MEASURED"
    assert result["memory_backend"] == "causal_retrieval"
    assert result["causal_retrieval_slots"] == args.causal_retrieval_slots
    assert result["causal_temporal_decay"] == 1e-4
    assert result["training_memory_writes_consumed"] > 0
    assert result["cmr_updated_parameter_count"] > 0
    assert result["memory_state_layout"]["kind"] == "CausalMemoryState"
    assert result["memory_state_layout"]["fields"]["keys"]["shape"][0] == 1
    assert result["memory_state_layout"]["fields"]["keys"]["device"] == "cpu"
    assert result["memory_state_layout"]["memory_count_max"] <= args.causal_retrieval_slots
    assert result["memory_state_layout"]["memory_count_min"] < result["memory_state_layout"]["memory_count_max"]
    assert result["memory_state_layout_observations"]
    # Aggregate memory-count range must not mutate the first document snapshot.
    first_layout = result["memory_state_layout_observations"][0]["layout"]
    assert "memory_count_min" not in first_layout
    assert "memory_count_max" not in first_layout
    observed_counts = [item["layout"]["memory_count"] for item in result["memory_state_layout_observations"]]
    assert result["memory_state_layout"]["memory_count_min"] == min(observed_counts)
    assert result["memory_state_layout"]["memory_count_max"] == max(observed_counts)
    assert result["memory_reset_audit_verified"]
    assert all(event["reset_verified"] for event in result["memory_reset_audit"])
    assert all(not event["cross_document_state_injected"] for event in result["memory_reset_audit"])
    assert checkpoint.is_file() and report_path.is_file()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["identity"]["memory_backend"] == "causal_retrieval"
    assert saved["identity"]["causal_retrieval_slots"] == args.causal_retrieval_slots
    assert saved["identity"]["causal_temporal_decay"] == 1e-4
    assert saved["global_step"] == result["optimizer_steps"]


def test_structured_causal_memory_digest_is_numpy_free_and_layout_is_stable():
    state = CausalMemoryState(
        keys=torch.empty(1, 0, 8),
        values=torch.empty(1, 0, 8),
        importance=torch.empty(1, 0),
        timestamps=torch.empty(1, 0, dtype=torch.long),
        memory_ids=torch.empty(1, 0, dtype=torch.long),
        parent_memory_ids=torch.empty(1, 0, 2, dtype=torch.long),
        next_memory_id=torch.zeros(1, dtype=torch.long),
    )
    with mock.patch.object(torch.Tensor, "numpy",
                           side_effect=AssertionError("NumPy must not be used")):
        digest = _memory_state_digest(state)
    assert len(digest) == 64
    layout = _memory_state_layout(state)
    assert layout["kind"] == "CausalMemoryState"
    assert layout["memory_count"] == 0
    assert layout["signature"]["fields"]["keys"]["shape"] == [1, "MEMORY_COUNT", 8]


def test_tensor_payload_digest_is_exact_for_views_and_storage_offsets():
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    for tensor in (base, base[:, ::2], base[1:3, 2:5], torch.tensor(3.5), torch.empty(0)):
        payload = _tensor_payload_bytes(tensor)
        expected = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        assert len(payload) == expected.numel()
        assert payload == bytes(expected.clone().untyped_storage())
