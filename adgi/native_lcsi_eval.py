"""Matched LCSI on/off evaluation over the same checkpoint and held-out batches.

This measures the incremental effect of supplying typed cognitive-state records
without changing model weights, tokenizer, prompts, decoding, or target tokens.
It is a teacher-forced next-token benchmark, not a substitute for free-generation
task evaluation.
"""
from __future__ import annotations
from collections.abc import Iterable, Mapping
import torch
from torch.nn import functional as F


def _snapshot_training_flags(model):
    return [(module, module.training) for module in model.modules()]


def _restore_training_flags(snapshot):
    # Parent-first restoration preserves deliberately mixed child train/eval modes.
    for module, training in snapshot:
        module.training = training


def _score_logits(logits, labels):
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("logits and labels must be [batch, sequence, vocab] / [batch, sequence]")
    shifted_logits = logits[:, :-1, :].float().contiguous()
    shifted_labels = labels[:, 1:].contiguous()
    valid = shifted_labels.ne(-100)
    counts = valid.sum(dim=1)
    if torch.any(counts == 0):
        raise ValueError("every evaluation example must contain at least one scored target token")
    losses = F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.shape[-1]),
        shifted_labels.reshape(-1), reduction="none", ignore_index=-100,
    ).view_as(shifted_labels)
    per_example_nll = losses.sum(dim=1) / counts
    predictions = shifted_logits.argmax(dim=-1)
    per_example_correct = ((predictions == shifted_labels) & valid).sum(dim=1)
    per_example_accuracy = per_example_correct.to(torch.float64) / counts
    return per_example_nll, per_example_accuracy, counts, per_example_correct


@torch.no_grad()
def evaluate_lcsi_ablation(model, batches: Iterable[Mapping], *, device=None):
    """Return paired teacher-forced metrics with typed LCSI on versus off.

    Each batch must contain input_ids, labels, attention_mask and all three
    cognitive_state_* record tensors plus cognitive_state_mode. Both conditions
    use identical model weights and identical target positions. This helper does
    not authenticate split membership or data provenance; the caller must ensure
    the supplied batches are from the intended evaluation partition.
    """
    if device is None:
        device = next(model.parameters()).device
    snapshot = _snapshot_training_flags(model)
    model.eval()
    totals = {
        "with_state_nll_sum": 0.0, "without_state_nll_sum": 0.0,
        "with_state_correct": 0, "without_state_correct": 0, "target_tokens": 0,
    }
    paired = []
    try:
        for batch_index, batch in enumerate(batches):
            if not isinstance(batch, Mapping):
                raise TypeError("each evaluation batch must be a mapping")
            required = {
                "input_ids", "labels", "attention_mask",
                "cognitive_state_input_ids", "cognitive_state_type_ids",
                "cognitive_state_attention_mask", "cognitive_state_mode",
            }
            missing = required - set(batch)
            if missing:
                raise ValueError(f"evaluation batch missing fields: {sorted(missing)}")
            tensors = {key: value.to(device) for key, value in batch.items()
                       if isinstance(value, torch.Tensor)}
            mode = batch["cognitive_state_mode"]
            if mode not in ("pooled", "cross_attention"):
                raise ValueError("unsupported cognitive_state_mode")
            with_state = model(**tensors, cognitive_state_mode=mode)
            without_state = model(
                input_ids=tensors["input_ids"],
                labels=tensors["labels"],
                attention_mask=tensors["attention_mask"],
            )
            on_nll, on_acc, counts, on_correct = _score_logits(with_state["logits"], tensors["labels"])
            off_nll, off_acc, off_counts, off_correct = _score_logits(without_state["logits"], tensors["labels"])
            if not torch.equal(counts, off_counts):
                raise RuntimeError("LCSI on/off conditions scored different target-token counts")
            for row in range(counts.numel()):
                paired.append({
                    "batch_index": batch_index, "row_index": row,
                    "target_tokens": int(counts[row].item()),
                    "with_state_nll": float(on_nll[row].item()),
                    "without_state_nll": float(off_nll[row].item()),
                    "delta_nll_without_minus_with": float((off_nll[row] - on_nll[row]).item()),
                    "with_state_accuracy": float(on_acc[row].item()),
                    "without_state_accuracy": float(off_acc[row].item()),
                })
            token_count = int(counts.sum().item())
            totals["target_tokens"] += token_count
            totals["with_state_nll_sum"] += float((on_nll * counts).sum().item())
            totals["without_state_nll_sum"] += float((off_nll * counts).sum().item())
            totals["with_state_correct"] += int(on_correct.sum().item())
            totals["without_state_correct"] += int(off_correct.sum().item())
    finally:
        _restore_training_flags(snapshot)
    if totals["target_tokens"] == 0:
        raise ValueError("evaluation received no scored target tokens")
    n = len(paired)
    mean_delta = sum(row["delta_nll_without_minus_with"] for row in paired) / n
    return {
        "schema": "adgi-lcsi-matched-ablation-v1",
        "evaluation_type": "teacher_forced_next_token",
        "weights_identical": True,
        "tokenizer_and_targets_identical": True,
        "evaluation_data_provenance": "caller_supplied_unverified",
        "split_membership_verified": False,
        "examples": n,
        "target_tokens": totals["target_tokens"],
        "with_state_mean_nll": totals["with_state_nll_sum"] / totals["target_tokens"],
        "without_state_mean_nll": totals["without_state_nll_sum"] / totals["target_tokens"],
        "with_state_token_accuracy": totals["with_state_correct"] / totals["target_tokens"],
        "without_state_token_accuracy": totals["without_state_correct"] / totals["target_tokens"],
        "mean_paired_example_nll_delta_without_minus_with": mean_delta,
        "examples_with_lower_nll_when_state_supplied": sum(
            row["delta_nll_without_minus_with"] > 0 for row in paired
        ),
        "examples_with_higher_nll_when_state_supplied": sum(
            row["delta_nll_without_minus_with"] < 0 for row in paired
        ),
        "examples_tied": sum(row["delta_nll_without_minus_with"] == 0 for row in paired),
        "paired_examples": paired,
        "interpretation_boundary": (
            "Descriptive teacher-forced ablation only; does not establish free-generation "
            "reasoning gains, statistical significance, or cross-task generalization."
        ),
    }
