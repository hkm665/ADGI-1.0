#!/usr/bin/env python3
"""Measure teacher-forced fit and first-window generation on real dialogue."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from adgi.dialogue_prompt import bounded_prompt_ids
from adgi.native_dialogue_sft_data import (
    DialogueSFTDataset,
    collate_dialogue_sft,
    load_dialogue_jsonl,
)
from adgi.native_training import load_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def teacher_forced_metrics(model, examples, tokenizer, *, max_seq_len, batch_size, device):
    dataset = DialogueSFTDataset(
        examples, tokenizer=tokenizer, max_seq_len=max_seq_len
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_dialogue_sft,
    )
    loss_sum = 0.0
    correct = 0
    target_count = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids, attention_mask=attention_mask)["logits"][:, :-1, :].float()
        targets = labels[:, 1:]
        mask = targets.ne(-100)
        count = int(mask.sum().item())
        if count == 0:
            continue
        loss_sum += float(F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        ).item())
        correct += int(((logits.argmax(dim=-1) == targets) & mask).sum().item())
        target_count += count
    if target_count != dataset.supervised_target_token_count:
        raise RuntimeError(
            f"teacher-forced target coverage mismatch: {target_count} != "
            f"{dataset.supervised_target_token_count}"
        )
    return {
        "examples": len(examples),
        "windows": len(dataset),
        "target_tokens": target_count,
        "loss": loss_sum / max(1, target_count),
        "perplexity": float(torch.exp(torch.tensor(loss_sum / max(1, target_count))).item()),
        "top1_token_accuracy": correct / max(1, target_count),
        "correct_tokens": correct,
        "context_truncated_examples": dataset.truncated_context_count,
        "segmented_targets": dataset.segmented_target_count,
        "max_target_tokens_including_eos": dataset.max_target_tokens,
    }


@torch.no_grad()
def generate_first_windows(model, examples, tokenizer, *, max_seq_len, device):
    dataset = DialogueSFTDataset(
        examples, tokenizer=tokenizer, max_seq_len=max_seq_len
    )
    rows = []
    for ex in examples:
        prompt_ids, prompt_meta = bounded_prompt_ids(
            tokenizer, ex.turns[:-1], max_seq_len
        )
        full_target = tokenizer.encode(ex.turns[-1][1], add_bos=False, add_eos=True)
        body = full_target[:-1]
        expected = body[:dataset.max_target_tokens - 1]
        if len(expected) == len(body):
            expected = expected + [tokenizer.EOS]
        if not expected:
            continue
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        output = model.generate(
            input_ids,
            max_new_tokens=len(expected),
            eos_token_id=tokenizer.EOS,
        )
        generated_ids = output[0, input_ids.shape[1]:].tolist()
        prefix_matches = 0
        for actual, wanted in zip(generated_ids, expected):
            if actual != wanted:
                break
            prefix_matches += 1
        rows.append({
            "id": ex.example_id,
            "tree_id": ex.tree_id,
            "language": ex.language,
            "prompt_context": prompt_meta,
            "reference": ex.turns[-1][1],
            "expected_first_window_token_count": len(expected),
            "generated_token_count": len(generated_ids),
            "greedy_prefix_match_tokens": prefix_matches,
            "greedy_prefix_match_rate": prefix_matches / len(expected),
            "first_window_exact_match": generated_ids == expected,
            "generated": tokenizer.decode(generated_ids).strip(),
            "expected_first_window": tokenizer.decode(expected).strip(),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--validation-jsonl", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--generated-jsonl", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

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

    train_examples = load_dialogue_jsonl(args.train_jsonl)
    validation_examples = load_dialogue_jsonl(args.validation_jsonl)
    train_tree_ids = {example.tree_id for example in train_examples}
    validation_tree_ids = {example.tree_id for example in validation_examples}
    if train_tree_ids & validation_tree_ids:
        raise ValueError("training and validation conversation trees overlap")

    train_metrics = teacher_forced_metrics(
        model, train_examples, tokenizer, max_seq_len=config.max_seq_len,
        batch_size=args.batch_size, device=args.device,
    )
    validation_metrics = teacher_forced_metrics(
        model, validation_examples, tokenizer, max_seq_len=config.max_seq_len,
        batch_size=args.batch_size, device=args.device,
    )
    per_language = {}
    for language in ("zh", "en"):
        train_group = [example for example in train_examples if example.language == language]
        validation_group = [example for example in validation_examples if example.language == language]
        per_language[language] = {
            "train": teacher_forced_metrics(
                model, train_group, tokenizer, max_seq_len=config.max_seq_len,
                batch_size=args.batch_size, device=args.device,
            ),
            "validation": teacher_forced_metrics(
                model, validation_group, tokenizer, max_seq_len=config.max_seq_len,
                batch_size=args.batch_size, device=args.device,
            ),
        }

    generated = generate_first_windows(
        model, train_examples, tokenizer,
        max_seq_len=config.max_seq_len, device=args.device,
    )
    generated_path = Path(args.generated_jsonl)
    generated_path.parent.mkdir(parents=True, exist_ok=True)
    generated_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\\n" for row in generated),
        encoding="utf-8",
    )
    first_window_summary = {}
    for language in ("zh", "en"):
        group = [row for row in generated if row["language"] == language]
        first_window_summary[language] = {
            "examples": len(group),
            "exact_matches": sum(row["first_window_exact_match"] for row in group),
            "mean_prefix_match_rate": sum(row["greedy_prefix_match_rate"] for row in group) / max(1, len(group)),
        }

    report = {
        "schema": "adgi-dialogue-fit-evaluation-v1",
        "scope": "teacher-forced fit and greedy first-window reproduction on real training dialogue; not generalization qualification",
        "initialization": "random_from_scratch",
        "model_config": config.to_dict(),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "train_jsonl_sha256": file_sha256(args.train_jsonl),
        "validation_jsonl_sha256": file_sha256(args.validation_jsonl),
        "train": train_metrics,
        "validation": validation_metrics,
        "per_language": per_language,
        "greedy_first_window_generation": {
            "examples": len(generated),
            "exact_matches": sum(row["first_window_exact_match"] for row in generated),
            "mean_prefix_match_rate": sum(row["greedy_prefix_match_rate"] for row in generated) / max(1, len(generated)),
            "per_language": first_window_summary,
            "note": "First target window only; avoids treating a fixed short generation cap as full-response exact match.",
        },
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
