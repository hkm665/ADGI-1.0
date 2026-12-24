#!/usr/bin/env python3
"""Measure held-out token prediction and next-token distribution for a dialogue SFT checkpoint."""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from adgi.native_dialogue_sft_data import DialogueSFTDataset, collate_dialogue_sft, load_dialogue_jsonl
from adgi.native_training import load_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer


def select_balanced(examples, limit):
    groups = {language: [] for language in ("zh", "en")}
    for example in examples:
        if example.language in groups:
            groups[example.language].append(example)
    selected = []
    quota = None if limit is None else limit // 2
    for language in ("zh", "en"):
        candidates = sorted(groups[language], key=lambda row: (row.tree_id, row.example_id))
        seen_trees = set()
        language_rows = []
        for row in candidates:
            if row.tree_id in seen_trees:
                continue
            seen_trees.add(row.tree_id)
            language_rows.append(row)
            if quota is not None and len(language_rows) >= quota:
                break
        selected.extend(language_rows)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--validation-jsonl", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-examples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.max_examples < 2 or args.batch_size <= 0:
        parser.error("max-examples must be at least two and batch-size must be positive")

    payload = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model_config"), dict):
        raise ValueError("checkpoint is missing model_config")
    config = NativeTransformerConfig(**payload["model_config"])
    model = build_model(config)
    restored = load_native_checkpoint(args.checkpoint, model, map_location=args.device)
    tokenizer = ByteBPETokenizer.from_metadata(restored.get("tokenizer_metadata") or {})
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("checkpoint tokenizer/model vocabulary mismatch")
    model.to(args.device).eval()

    examples = select_balanced(load_dialogue_jsonl(args.validation_jsonl), args.max_examples)
    rows, languages = [], []
    dropped = 0
    for example in examples:
        try:
            dataset = DialogueSFTDataset([example], tokenizer=tokenizer, max_seq_len=config.max_seq_len)
        except ValueError as error:
            if "no dialogue examples fit configured context length" not in str(error):
                raise
            dropped += 1
            continue
        rows.append(dataset[0])
        languages.append(example.language)
    if not rows:
        raise RuntimeError("no diagnostic validation examples fit the model context")
    loader = DataLoader(rows, batch_size=args.batch_size, shuffle=False, collate_fn=collate_dialogue_sft)

    total_nll = 0.0
    total_tokens = 0
    correct = 0
    first_correct = 0
    first_count = 0
    entropy_sum = 0.0
    maxprob_sum = 0.0
    predicted_tokens = Counter()
    target_tokens = Counter()
    first_token_records = []
    language_metrics = {language: {"tokens": 0, "correct": 0, "nll": 0.0, "first_tokens": 0, "first_correct": 0}
                        for language in ("zh", "en")}
    row_offset = 0

    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(args.device) for key, value in batch.items()}
            logits = model(**batch)["logits"]
            shifted_logits = logits[:, :-1, :]
            shifted_labels = batch["labels"][:, 1:]
            valid = shifted_labels.ne(-100)
            log_probs = torch.log_softmax(shifted_logits, dim=-1)
            probs = log_probs.exp()
            token_nll = -log_probs.gather(-1, shifted_labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            predictions = shifted_logits.argmax(dim=-1)
            total_nll += float(token_nll.masked_select(valid).sum().item())
            total_tokens += int(valid.sum().item())
            correct += int(((predictions == shifted_labels) & valid).sum().item())
            entropy_sum += float((-(probs * log_probs).sum(dim=-1).masked_select(valid)).sum().item())
            maxprob_sum += float(probs.max(dim=-1).values.masked_select(valid).sum().item())
            predicted_tokens.update(predictions.masked_select(valid).cpu().tolist())
            target_tokens.update(shifted_labels.masked_select(valid).cpu().tolist())

            for index in range(batch["input_ids"].shape[0]):
                positions = valid[index].nonzero(as_tuple=False).flatten()
                if not len(positions):
                    continue
                first_pos = int(positions[0].item())
                actual = int(shifted_labels[index, first_pos].item())
                row_logits = shifted_logits[index, first_pos]
                top_values, top_ids = torch.topk(row_logits, k=min(8, row_logits.numel()))
                first_prediction = int(top_ids[0].item())
                first_correct += int(first_prediction == actual)
                first_count += 1
                language = languages[row_offset + index]
                lm = language_metrics[language]
                lm["tokens"] += int(valid[index].sum().item())
                lm["correct"] += int(((predictions[index] == shifted_labels[index]) & valid[index]).sum().item())
                lm["nll"] += float(token_nll[index].masked_select(valid[index]).sum().item())
                lm["first_tokens"] += 1
                lm["first_correct"] += int(first_prediction == actual)
                first_token_records.append({
                    "language": language,
                    "actual_token_id": actual,
                    "predicted_token_id": first_prediction,
                    "top8": [{"token_id": int(token_id), "logit": float(value)}
                             for value, token_id in zip(top_values.cpu(), top_ids.cpu())],
                })
            row_offset += batch["input_ids"].shape[0]

    result = {
        "schema": "adgi-dialogue-next-token-diagnostic-v1",
        "scope": "held-out teacher-forced diagnostic; not semantic quality acceptance",
        "checkpoint_sha256": __import__("hashlib").sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        "examples": len(rows),
        "examples_dropped": dropped,
        "target_tokens": total_tokens,
        "token_nll": total_nll / max(1, total_tokens),
        "token_perplexity": float(torch.exp(torch.tensor(total_nll / max(1, total_tokens))).item()),
        "token_top1_accuracy": correct / max(1, total_tokens),
        "first_response_token_accuracy": first_correct / max(1, first_count),
        "mean_predictive_entropy_nats": entropy_sum / max(1, total_tokens),
        "mean_max_token_probability": maxprob_sum / max(1, total_tokens),
        "most_common_predicted_token_ids": predicted_tokens.most_common(20),
        "most_common_target_token_ids": target_tokens.most_common(20),
        "first_response_token_examples": first_token_records[:32],
        "by_language": {
            language: {
                "target_tokens": metrics["tokens"],
                "top1_accuracy": metrics["correct"] / max(1, metrics["tokens"]),
                "token_nll": metrics["nll"] / max(1, metrics["tokens"]),
                "first_response_token_accuracy": metrics["first_correct"] / max(1, metrics["first_tokens"]),
            }
            for language, metrics in language_metrics.items()
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "examples", "examples_dropped", "target_tokens", "token_nll", "token_perplexity",
        "token_top1_accuracy", "first_response_token_accuracy", "mean_predictive_entropy_nats",
        "mean_max_token_probability", "by_language",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
