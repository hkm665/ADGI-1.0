import json
from types import SimpleNamespace

import torch

from adgi.native_tokenizer_artifact import save_tokenizer_artifact
from adgi.native_transformer import ByteTokenizer
from scripts.run_cmr_capacity_sweep import run_sweep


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
        for index in range(4)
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
        documents_per_step=2,
        target_tokens_per_optimizer_step=3 * (len(ByteTokenizer().encode(rows[0]["text"], add_bos=True, add_eos=True)) - 1),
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
    assert run["optimizer_steps"] == 1
    assert run["train_target_tokens"] == run["tokens_per_step_min"] == run["tokens_per_step_max"]
    assert run["training_memory_writes_consumed"] > 0
    assert run["document_reset_audit"]["reset_count"] == 3
    assert run["document_reset_audit"]["cross_document_memory_reads"] == 0
    assert len(run["checkpoint_sha256"]) == 64
    heldout = run["initial_heldout"]
    assert heldout and heldout[0]["target_coverage_exactly_once"]
    assert heldout[0]["memory_on_late_quarter_target_tokens"] > 0
    assert heldout[0]["memory_off"]["late_quarter_target_tokens"] > 0
    saved = json.loads((output_dir / "capacity-sweep.json").read_text(encoding="utf-8"))
    assert saved["status"] == "MEASURED"
    assert saved["runs"][0]["checkpoint_sha256"] == run["checkpoint_sha256"]
