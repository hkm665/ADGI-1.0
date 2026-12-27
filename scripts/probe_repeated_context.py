#!/usr/bin/env python3
"""Measure next-token logits after one, two, or three copies of observed loop spans.

Diagnostic only: copy count changes context length and selected loops are failure-conditioned.
"""
from __future__ import annotations
import argparse, io, json, sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.audit_repetition_artifact import longest_periodic_run

@torch.inference_mode()
def score_context(model, token_ids, target_token):
    window = token_ids[-model.config.max_seq_len:]
    input_ids = torch.tensor([window], dtype=torch.long)
    logits = model(input_ids, use_cache=False)["logits"][0, -1].float()
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    top = torch.topk(probs, k=2)
    return {
        "context_tokens": len(window),
        "target_token_id": int(target_token),
        "target_probability": float(probs[target_token].item()),
        "target_log_probability": float(log_probs[target_token].item()),
        "top1_token_id": int(top.indices[0].item()),
        "top1_probability": float(top.values[0].item()),
        "target_is_top1": bool(top.indices[0].item() == target_token),
        "entropy_nats": float((-(probs * log_probs).sum()).item()),
        "top1_top2_margin": float((top.values[0] - top.values[1]).item()),
    }

def run_probe(artifact_path, sample_indices):
    with zipfile.ZipFile(artifact_path) as archive:
        report = json.loads(archive.read("training-report.json"))
        payload = torch.load(io.BytesIO(archive.read(Path(report["best_checkpoint"]).name)), map_location="cpu", weights_only=True)
        records = [json.loads(line) for line in archive.read("heldout-generations.jsonl").decode("utf-8").splitlines() if line.strip()]
    records = [row for row in records if row.get("record_type") != "evaluation_summary"]
    config = NativeTransformerConfig(**payload["model_config"])
    tokenizer = ByteBPETokenizer.from_metadata(payload["tokenizer_metadata"])
    model = build_model(config)
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()
    results = []
    for sample_index in sample_indices:
        row = records[sample_index - 1]
        generated = row.get("greedy_raw_token_ids", [])
        loop = longest_periodic_run(generated)
        if not loop:
            continue
        start, period = loop["start_token"], loop["period_tokens"]
        span = generated[start:start + period]
        prefix = tokenizer.encode(row["prompt"], add_bos=True, add_eos=False) + generated[:start]
        conditions = []
        for copies in (1, 2, 3):
            metrics = score_context(model, prefix + span * copies, span[0])
            conditions.append({"loop_copies": copies, **metrics})
        results.append({
            "sample_index": sample_index, "language": row.get("language_bucket"),
            "loop_start_token": start, "loop_period_tokens": period,
            "loop_span_token_ids": span, "expected_next_cycle_token_id": span[0],
            "conditions": conditions,
            "target_probability_trend": [x["target_probability"] for x in conditions],
            "strictly_increasing_target_probability": all(
                conditions[i]["target_probability"] < conditions[i+1]["target_probability"]
                for i in range(2)
            ),
        })
    return {
        "schema": "adgi-repeated-context-probe-v1",
        "checkpoint": Path(report["best_checkpoint"]).name,
        "sample_indices_requested": sample_indices,
        "sample_count_with_detected_loops": len(results),
        "interpretation_limit": "Diagnostic only: context length changes with copy count; loops were selected from failures; no matched non-repeating control is included.",
        "samples": results,
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_zip", type=Path)
    parser.add_argument("--samples", default="2,7,8,9,11,12")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = [int(x) for x in args.samples.split(",") if x.strip()]
    if not indices: parser.error("samples must be non-empty")
    result = run_probe(args.artifact_zip, indices)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sample_count_with_detected_loops": result["sample_count_with_detected_loops"], "strictly_increasing_cases": sum(x["strictly_increasing_target_probability"] for x in result["samples"])}, indent=2))

if __name__ == "__main__":
    main()
