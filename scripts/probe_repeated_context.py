#!/usr/bin/env python3
"""Compare repeated loop spans with equal-length matched-content control spans."""
from __future__ import annotations
import argparse, io, json, sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.audit_repetition_artifact import longest_periodic_run

REFERENCE_CONTEXT_INTERPRETATION = (
    "The repeated alternative phrase controls phrase identity under equal copy count. "
    "The aligned reference condition replaces the repeated loop-history segment with "
    "the actual held-out reference continuation tokens at the same token offset and "
    "exact token width; it does not append any loop-span tokens after the reference "
    "segment. It scores the same loop-next target under a matched-length context "
    "substitution, not the reference continuation's own next-token target. "
    "A separate donor condition uses another same-language prompt and is less "
    "semantically matched. Samples remain selected by observed loop failure; "
    "neither comparison alone proves population-level causality."
)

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

def select_control_span(prefix, loop_span):
    """Choose a same-length prefix span that differs maximally from the loop span."""
    width = len(loop_span)
    candidates = [
        (sum(a != b for a, b in zip(prefix[start:start + width], loop_span)), start,
         prefix[start:start + width])
        for start in range(max(0, len(prefix) - width + 1))
    ]
    if not candidates:
        return None
    mismatch_count, _, selected = max(candidates, key=lambda item: (item[0], item[1]))
    if mismatch_count == 0:
        return None
    return list(selected)


def select_aligned_reference_segment(reference_tokens, loop_start, extra_tokens):
    """Return the true reference continuation at the loop's aligned offset."""
    if extra_tokens == 0:
        return []
    segment = reference_tokens[loop_start:loop_start + extra_tokens]
    return list(segment) if len(segment) == extra_tokens else None


def select_natural_donor_segment(donor_sequences, loop_span, extra_tokens):
    """Select a language-matched natural prompt segment without repeating it."""
    if extra_tokens == 0:
        return []
    width = len(loop_span)
    candidates = []
    for donor_index, sequence in enumerate(donor_sequences):
        for start in range(max(0, len(sequence) - extra_tokens + 1)):
            segment = sequence[start:start + extra_tokens]
            if len(segment) != extra_tokens:
                continue
            mismatch = sum(
                token != loop_span[offset % width]
                for offset, token in enumerate(segment)
            )
            candidates.append((mismatch, -donor_index, -start, segment))
    if not candidates:
        return None
    return list(max(candidates, key=lambda item: item[:3])[3])


def run_probe(artifact_path, sample_indices, generations_path=None):
    with zipfile.ZipFile(artifact_path) as archive:
        report = json.loads(archive.read("training-report.json"))
        payload = torch.load(io.BytesIO(archive.read(Path(report["best_checkpoint"]).name)), map_location="cpu", weights_only=True)
        baseline_records = [json.loads(line) for line in archive.read("heldout-generations.jsonl").decode("utf-8").splitlines() if line.strip()]
    source_records = (
        [json.loads(line) for line in Path(generations_path).read_text(encoding="utf-8").splitlines() if line.strip()]
        if generations_path is not None else baseline_records
    )
    records = [row for row in source_records if row.get("record_type") != "evaluation_summary"]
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
        control_span = select_control_span(prefix, span)
        reference_tokens = tokenizer.encode(
            row.get("expected_continuation", ""), add_bos=False, add_eos=False
        )
        donor_sequences = [
            tokenizer.encode(other["prompt"], add_bos=False, add_eos=False)
            for other_index, other in enumerate(records, start=1)
            if other_index != sample_index
            and other.get("language_bucket") == row.get("language_bucket")
        ]
        conditions = []
        for copies in (1, 2, 3):
            loop_metrics = score_context(model, prefix + span * copies, span[0])
            condition = {"loop_copies": copies, "loop_context": loop_metrics}
            if control_span is not None:
                control_metrics = score_context(model, prefix + control_span * copies, span[0])
                condition["matched_control_context"] = control_metrics
                condition["same_control_length"] = (
                    loop_metrics["context_tokens"] == control_metrics["context_tokens"]
                )
            reference_segment = select_aligned_reference_segment(
                reference_tokens, start, copies * period
            )
            if reference_segment is not None:
                reference_metrics = score_context(
                    model, prefix + reference_segment, span[0]
                )
                condition["reference_continuation_segment_token_ids"] = reference_segment
                condition["reference_continuation_context"] = reference_metrics
                condition["same_reference_length"] = (
                    loop_metrics["context_tokens"] == reference_metrics["context_tokens"]
                )
            donor_segment = select_natural_donor_segment(
                donor_sequences, span, (copies - 1) * period
            )
            if donor_segment is not None:
                donor_metrics = score_context(model, prefix + donor_segment + span, span[0])
                condition["natural_donor_segment_token_ids"] = donor_segment
                condition["natural_donor_context"] = donor_metrics
                condition["same_donor_length"] = (
                    loop_metrics["context_tokens"] == donor_metrics["context_tokens"]
                )
            conditions.append(condition)
        results.append({
            "sample_index": sample_index, "language": row.get("language_bucket"),
            "loop_start_token": start, "loop_period_tokens": period,
            "loop_span_token_ids": span, "control_span_token_ids": control_span,
            "expected_next_cycle_token_id": span[0],
            "conditions": conditions,
            "loop_target_probability_trend": [
                x["loop_context"]["target_probability"] for x in conditions
            ],
            "control_target_probability_trend": [
                x["matched_control_context"]["target_probability"]
                if "matched_control_context" in x else None for x in conditions
            ],
            "all_control_lengths_match": all(
                x.get("same_control_length", False) for x in conditions
            ) if control_span is not None else False,
            "all_reference_lengths_match": all(
                x.get("same_reference_length", False) for x in conditions
            ) if all("reference_continuation_context" in x for x in conditions) else False,
            "all_natural_donor_lengths_match": all(
                x.get("same_donor_length", False) for x in conditions
            ) if all("natural_donor_context" in x for x in conditions) else False,
        })
    return {
        "schema": "adgi-repeated-context-probe-v4",
        "checkpoint": Path(report["best_checkpoint"]).name,
        "sample_indices_requested": sample_indices,
        "sample_count_with_detected_loops": len(results),
        "interpretation_limit": REFERENCE_CONTEXT_INTERPRETATION,
        "samples": results,
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_zip", type=Path)
    parser.add_argument("--samples", default="2,7,8,9,11,12")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generations", type=Path)
    args = parser.parse_args()
    indices = [int(x) for x in args.samples.split(",") if x.strip()]
    if not indices: parser.error("samples must be non-empty")
    result = run_probe(args.artifact_zip, indices, generations_path=args.generations)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sample_count_with_detected_loops": result["sample_count_with_detected_loops"], "samples_with_equal_length_controls": sum(x["all_control_lengths_match"] for x in result["samples"]), "samples_with_equal_length_reference_continuations": sum(x["all_reference_lengths_match"] for x in result["samples"]), "samples_with_equal_length_natural_donors": sum(x["all_natural_donor_lengths_match"] for x in result["samples"])}, indent=2))

if __name__ == "__main__":
    main()
