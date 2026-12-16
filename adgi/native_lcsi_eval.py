"""Matched LCSI on/off evaluation over the same checkpoint and held-out batches.

This measures the incremental effect of supplying typed cognitive-state records
without changing model weights, tokenizer, prompts, decoding, or target tokens.
It is a teacher-forced next-token benchmark, not a substitute for free-generation
task evaluation.
"""
from __future__ import annotations
from collections.abc import Iterable, Mapping
import math
import torch
from torch.nn import functional as F


def _snapshot_training_flags(model):
    return [(module, module.training) for module in model.modules()]


def _restore_training_flags(snapshot):
    # Parent-first restoration preserves deliberately mixed child train/eval modes.
    for module, training in snapshot:
        module.train(training)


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
    observed_mode = None
    observed_document_ids_present = None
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
            if observed_mode is None:
                observed_mode = mode
            elif mode != observed_mode:
                raise ValueError("all LCSI ablation batches must use the same cognitive_state_mode")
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
            has_document_ids = "document_ids" in batch
            if observed_document_ids_present is None:
                observed_document_ids_present = has_document_ids
            elif has_document_ids != observed_document_ids_present:
                raise ValueError("document_ids must be supplied for every batch or none")
            document_ids = batch.get("document_ids")
            if has_document_ids and (
                not isinstance(document_ids, (list, tuple))
                or len(document_ids) != counts.numel()
                or any(not isinstance(value, str) or not value.strip() for value in document_ids)
            ):
                raise ValueError("document_ids must contain one non-empty string ID per batch row")
            if document_ids is None:
                document_ids = [None] * counts.numel()
            for row in range(counts.numel()):
                paired.append({
                    "document_id": document_ids[row] if document_ids is not None else None,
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
    deltas = [row["delta_nll_without_minus_with"] for row in paired]
    mean_delta = sum(deltas) / n
    if n > 1:
        sample_variance = sum((value - mean_delta) ** 2 for value in deltas) / (n - 1)
        example_sample_std = math.sqrt(sample_variance)
        example_standard_error = example_sample_std / math.sqrt(n)
    else:
        example_sample_std = None
        example_standard_error = None

    # Multiple chunks from one source document are correlated observations.
    # Estimate document-level uncertainty only when IDs are supplied.
    deltas_by_document = {}
    for row in paired:
        document_id = row["document_id"]
        if isinstance(document_id, str) and document_id.strip():
            deltas_by_document.setdefault(document_id, []).append(
                row["delta_nll_without_minus_with"]
            )
    document_means = [
        sum(values) / len(values) for values in deltas_by_document.values()
    ]
    if len(document_means) > 1:
        document_mean_delta = sum(document_means) / len(document_means)
        document_variance = sum(
            (value - document_mean_delta) ** 2 for value in document_means
        ) / (len(document_means) - 1)
        document_sample_std = math.sqrt(document_variance)
        document_standard_error = document_sample_std / math.sqrt(len(document_means))
    else:
        document_mean_delta = None
        document_sample_std = None
        document_standard_error = None
    return {
        "schema": "adgi-lcsi-matched-ablation-v1",
        "evaluation_type": "teacher_forced_next_token",
        "cognitive_state_mode": observed_mode,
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
        "paired_example_delta_sample_std": example_sample_std,
        "paired_example_delta_standard_error": example_standard_error,
        "paired_document_mean_nll_delta_without_minus_with": document_mean_delta,
        "paired_document_delta_sample_std": document_sample_std,
        "paired_document_delta_standard_error": document_standard_error,
        "independent_document_count": len(document_means),
        "uncertainty_unit": "document" if len(document_means) > 1 else "not_estimable",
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



def _normalize_answer(value):
    import unicodedata
    return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()


def _character_f1(prediction, reference):
    from collections import Counter
    predicted = Counter(prediction)
    expected = Counter(reference)
    overlap = sum((predicted & expected).values())
    if not prediction and not reference:
        return 1.0
    if not overlap:
        return 0.0
    precision = overlap / max(1, sum(predicted.values()))
    recall = overlap / max(1, sum(expected.values()))
    return 2.0 * precision * recall / (precision + recall)


@torch.no_grad()
def evaluate_lcsi_generation(
    model, examples, *, tokenizer, max_new_tokens=64, cognitive_state_mode="cross_attention",
    device=None, include_text=False,
):
    """Paired free-generation evaluation on prompt/expected/typed-record examples.

    Each example has {id, prompt, expected, records:[{type_id,text}]}. The
    same checkpoint, prompt and decoding budget are used with typed records
    enabled and disabled. This is task-level exact-match/character-F1 evidence,
    not a semantic judge or proof of broad generalization.
    """
    if not isinstance(include_text, bool):
        raise ValueError("include_text must be a boolean")
    if cognitive_state_mode not in ("pooled", "cross_attention"):
        raise ValueError("unsupported cognitive_state_mode")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if not examples:
        raise ValueError("generation evaluation requires at least one example")
    model_config = getattr(model, "config", None)
    model_vocab_size = getattr(model_config, "vocab_size", None)
    tokenizer_vocab_size = getattr(tokenizer, "vocab_size", None)
    if (
        model_vocab_size is not None and tokenizer_vocab_size is not None
        and model_vocab_size != tokenizer_vocab_size
    ):
        raise ValueError("tokenizer vocabulary does not match model vocabulary")
    context_types = getattr(model_config, "context_types", None)
    if device is None:
        device = next(model.parameters()).device
    snapshot = _snapshot_training_flags(model)
    model.eval()
    rows = []
    seen_ids = set()
    try:
        for index, example in enumerate(examples):
            if not isinstance(example, Mapping):
                raise TypeError("each generation example must be a mapping")
            example_id = example.get("id", str(index))
            prompt, expected, records = example.get("prompt"), example.get("expected"), example.get("records")
            if not isinstance(example_id, str) or not example_id.strip():
                raise ValueError("generation example id must be a non-empty string")
            if example_id in seen_ids:
                raise ValueError(f"duplicate generation example id: {example_id}")
            seen_ids.add(example_id)
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"example {example_id} requires a non-empty prompt")
            if not isinstance(expected, str):
                raise ValueError(f"example {example_id} requires string expected output")
            if not isinstance(records, list) or not records:
                raise ValueError(f"example {example_id} requires typed state records")
            prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
            if not prompt_ids:
                raise ValueError(f"example {example_id} produced an empty prompt")
            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            max_seq_len = getattr(getattr(model, "config", None), "max_seq_len", None)
            if max_seq_len is not None and len(prompt_ids) + max_new_tokens > max_seq_len:
                raise ValueError(f"example {example_id} exceeds model context budget")
            encoded_records = []
            for record in records:
                if not isinstance(record, Mapping):
                    raise ValueError(f"example {example_id} has malformed state record")
                type_id, text = record.get("type_id"), record.get("text")
                if (
                    isinstance(type_id, bool) or not isinstance(type_id, int) or type_id < 0
                    or (context_types is not None and type_id >= context_types)
                ):
                    raise ValueError(f"example {example_id} has invalid state type_id")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"example {example_id} has empty state record text")
                token_ids = tokenizer.encode(text, add_bos=True, add_eos=True)
                if token_ids:
                    encoded_records.append((type_id, token_ids))
            if not encoded_records:
                raise ValueError(f"example {example_id} has no encodable state records")
            record_count = len(encoded_records)
            token_count = max(len(tokens) for _, tokens in encoded_records)
            state_ids = torch.full((1, record_count, token_count), tokenizer.PAD,
                                   dtype=torch.long, device=device)
            state_types = torch.zeros_like(state_ids)
            state_mask = torch.zeros_like(state_ids)
            for record_index, (type_id, token_ids) in enumerate(encoded_records):
                length = len(token_ids)
                state_ids[0, record_index, :length] = torch.tensor(token_ids, dtype=torch.long, device=device)
                state_types[0, record_index, :length] = type_id
                state_mask[0, record_index, :length] = 1
            vectors, vector_mask = model.encode_cognitive_state_records(
                state_ids, state_types, state_mask
            )
            with_output = model.generate(
                input_ids, max_new_tokens=max_new_tokens, eos_token_id=tokenizer.EOS,
                cognitive_state_vectors=vectors, cognitive_state_mask=vector_mask,
                cognitive_state_mode=cognitive_state_mode,
            )
            without_output = model.generate(
                input_ids, max_new_tokens=max_new_tokens, eos_token_id=tokenizer.EOS,
            )
            with_text = tokenizer.decode(with_output[0, len(prompt_ids):].tolist()).strip()
            without_text = tokenizer.decode(without_output[0, len(prompt_ids):].tolist()).strip()
            expected_norm = _normalize_answer(expected)
            with_norm, without_norm = _normalize_answer(with_text), _normalize_answer(without_text)
            row = {
                "id": example_id,
                "with_state_exact_match": with_norm == expected_norm,
                "without_state_exact_match": without_norm == expected_norm,
                "with_state_character_f1": _character_f1(with_norm, expected_norm),
                "without_state_character_f1": _character_f1(without_norm, expected_norm),
            }
            if include_text:
                row.update({
                    "expected": expected,
                    "with_state": with_text,
                    "without_state": without_text,
                })
            rows.append(row)
    finally:
        _restore_training_flags(snapshot)
    count = len(rows)
    return {
        "schema": "adgi-lcsi-generation-ablation-v1",
        "evaluation_type": "paired_greedy_free_generation",
        "weights_identical": True,
        "prompts_and_decoding_budget_identical": True,
        "evaluation_data_provenance": "caller_supplied_unverified",
        "split_membership_verified": False,
        "raw_text_included": include_text,
        "cognitive_state_mode": cognitive_state_mode,
        "examples": count,
        "with_state_exact_match": sum(row["with_state_exact_match"] for row in rows) / count,
        "without_state_exact_match": sum(row["without_state_exact_match"] for row in rows) / count,
        "with_state_character_f1": sum(row["with_state_character_f1"] for row in rows) / count,
        "without_state_character_f1": sum(row["without_state_character_f1"] for row in rows) / count,
        "paired_examples": rows,
        "interpretation_boundary": (
            "Held-out task benchmark only for the supplied cases; exact match and character F1 "
            "are surface metrics, not semantic correctness or broad language understanding."
        ),
    }
