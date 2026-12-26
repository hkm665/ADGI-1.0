#!/usr/bin/env python3
"""Compare greedy and seeded top-k/top-p decoding on identical held-out prompts."""
import argparse, hashlib, json, random
from pathlib import Path
import torch
from adgi.native_dialogue_sft_data import load_dialogue_jsonl
from adgi.native_training import load_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_tree_split(training_examples, validation_examples):
    training_tree_ids = {ex.tree_id for ex in training_examples}
    validation_tree_ids = {ex.tree_id for ex in validation_examples}
    overlap = sorted(training_tree_ids & validation_tree_ids)
    if overlap:
        raise ValueError(
            f"training/validation conversation-tree leakage: {len(overlap)} overlapping trees"
        )
    return {
        "status": "verified_disjoint",
        "training_trees": len(training_tree_ids),
        "validation_trees": len(validation_tree_ids),
        "overlapping_trees": 0,
    }


def filter_sampling_logits(logits, *, top_k=40, top_p=0.9):
    if logits.ndim != 1:
        raise ValueError("logits must be a one-dimensional vocabulary vector")
    if top_k <= 0 or not 0 < top_p <= 1:
        raise ValueError("top_k must be positive and top_p must be in (0, 1]")
    filtered = logits.clone()
    if top_k < filtered.numel():
        threshold = torch.topk(filtered, top_k).values[-1]
        filtered[filtered < threshold] = -torch.inf
    if top_p < 1:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True)
        probabilities = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probabilities, dim=-1)
        remove = cumulative - probabilities >= top_p
        sorted_logits[remove] = -torch.inf
        filtered.fill_(-torch.inf)
        filtered.scatter_(0, sorted_indices, sorted_logits)
    return filtered


@torch.no_grad()
def sample_response(model, input_ids, *, max_new_tokens, eos_token_id, temperature, top_k, top_p, seed):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    generator = torch.Generator(device=input_ids.device)
    generator.manual_seed(seed)
    result = input_ids.clone()
    for _ in range(max_new_tokens):
        window = result[:, -model.config.max_seq_len:]
        logits = model(window)["logits"][0, -1].float() / temperature
        probabilities = torch.softmax(filter_sampling_logits(logits, top_k=top_k, top_p=top_p), dim=-1)
        next_token = torch.multinomial(probabilities, 1, generator=generator).view(1, 1)
        result = torch.cat((result, next_token), dim=1)
        if eos_token_id is not None and int(next_token.item()) == eos_token_id:
            break
    return result


def repeated_ngram_rate(token_ids, n=3):
    if n <= 0:
        raise ValueError("n must be positive")
    grams = [tuple(token_ids[i:i + n]) for i in range(max(0, len(token_ids) - n + 1))]
    if not grams:
        return 0.0
    seen, repeated = set(), 0
    for gram in grams:
        if gram in seen:
            repeated += 1
        else:
            seen.add(gram)
    return repeated / len(grams)


def summarize_generation_rows(rows):
    def summarize(group):
        count = len(group)
        if not count:
            return {"count": 0}
        return {
            "count": count,
            "eos_stop_rate": sum(bool(x["stopped_on_eos"]) for x in group) / count,
            "truncation_rate": sum(bool(x["truncated"]) for x in group) / count,
            "empty_output_rate": sum(bool(x["empty_output"]) for x in group) / count,
            "mean_generated_tokens": sum(x["generated_token_count"] for x in group) / count,
            "mean_repeated_3gram_rate": sum(x["repeated_3gram_rate"] for x in group) / count,
        }
    return {"overall": summarize(rows), "by_language": {
        lang: summarize([row for row in rows if row["language"] == lang])
        for lang in sorted({row["language"] for row in rows})
    }}

@torch.no_grad()
def score_reference_targets(model, tokenizer, turns, *, device):
    """Teacher-force the reference assistant reply and score target tokens only."""
    from adgi.dialogue_prompt import render_prompt
    prompt_ids = tokenizer.encode(render_prompt(turns[:-1]), add_bos=True)
    target_ids = tokenizer.encode(turns[-1][1], add_bos=False, add_eos=True)
    max_len = model.config.max_seq_len
    if len(target_ids) >= max_len:
        return {"scored": False, "reason": "target_exceeds_context", "target_tokens": len(target_ids)}
    prompt_budget = max_len - len(target_ids)
    context_ids = prompt_ids[-prompt_budget:]
    input_ids = context_ids + target_ids
    tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    logits = model(tensor)["logits"][0, len(context_ids) - 1:len(input_ids) - 1].float()
    targets = torch.tensor(target_ids, dtype=torch.long, device=device)
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    predictions = logits.argmax(dim=-1)
    correct = int((predictions == targets).sum().item())
    mismatches = (predictions != targets).nonzero(as_tuple=False)
    first_divergence = int(mismatches[0].item()) if mismatches.numel() else None
    eos_targets = targets.eq(tokenizer.EOS)
    eos_predictions = predictions.eq(tokenizer.EOS)
    eos_tp = int((eos_targets & eos_predictions).sum().item())
    eos_fp = int((~eos_targets & eos_predictions).sum().item())
    eos_fn = int((eos_targets & ~eos_predictions).sum().item())
    return {"scored": True, "target_tokens": len(target_ids),
        "nll_sum": float(losses.sum().item()), "top1_correct": correct,
        "first_divergence_position": first_divergence,
        "eos_true_positive": eos_tp, "eos_false_positive": eos_fp,
        "eos_false_negative": eos_fn}


def summarize_reference_rows(rows):
    def summarize(group):
        count = sum(row["target_tokens"] for row in group if row["scored"])
        if not count:
            return {"examples": len(group), "scored_examples": 0, "target_tokens": 0,
                "nll": None, "ppl": None, "top1_accuracy": None}
        nll_sum = sum(row["nll_sum"] for row in group if row["scored"])
        correct = sum(row["top1_correct"] for row in group if row["scored"])
        eos_tp = sum(row.get("eos_true_positive", 0) for row in group if row["scored"])
        eos_fp = sum(row.get("eos_false_positive", 0) for row in group if row["scored"])
        eos_fn = sum(row.get("eos_false_negative", 0) for row in group if row["scored"])
        divergences = [row["first_divergence_position"] for row in group
            if row["scored"] and row.get("first_divergence_position") is not None]
        import math
        mean_nll = nll_sum / count
        try:
            ppl = math.exp(mean_nll)
            ppl_overflow = False
        except OverflowError:
            ppl = None
            ppl_overflow = True
        return {"examples": len(group), "scored_examples": sum(bool(row["scored"]) for row in group),
            "target_tokens": count, "nll": mean_nll,
            "ppl": ppl, "ppl_overflow": ppl_overflow, "top1_accuracy": correct / count,
            "eos_precision": eos_tp / (eos_tp + eos_fp) if eos_tp + eos_fp else None,
            "eos_recall": eos_tp / (eos_tp + eos_fn) if eos_tp + eos_fn else None,
            "mean_first_divergence_position": sum(divergences) / len(divergences) if divergences else None}
    return {"overall": summarize(rows), "by_language": {
        lang: summarize([row for row in rows if row["language"] == lang])
        for lang in sorted({row["language"] for row in rows})
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--validation-jsonl", required=True)
    parser.add_argument("--training-jsonl", help="optional training split; verifies conversation-tree isolation")
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sampling-seed", type=int, default=1701)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()
    if args.samples <= 0 or args.max_new_tokens <= 0:
        parser.error("samples and max-new-tokens must be positive")
    if args.temperature <= 0 or args.top_k <= 0 or not 0 < args.top_p <= 1:
        parser.error("temperature/top-k/top-p sampling settings are invalid")
    payload = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model_config"), dict):
        raise ValueError("checkpoint missing model_config")
    config = NativeTransformerConfig(**payload["model_config"])
    model = build_model(config)
    restored = load_native_checkpoint(args.checkpoint, model, map_location=args.device)
    tokenizer = ByteBPETokenizer.from_metadata(restored.get("tokenizer_metadata") or {})
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("checkpoint tokenizer/model vocabulary mismatch")
    model.to(args.device).eval()
    examples = load_dialogue_jsonl(args.validation_jsonl)
    validation_tree_ids = {ex.tree_id for ex in examples}
    split_verification = {"status": "unverified", "validation_trees": len(validation_tree_ids)}
    if args.training_jsonl:
        training_examples = load_dialogue_jsonl(args.training_jsonl)
        split_verification = {
            **verify_tree_split(training_examples, examples),
            "training_jsonl_sha256": sha256_file(args.training_jsonl),
        }
    rng = random.Random(17)
    groups = {lang: [] for lang in ("zh", "en")}
    for ex in examples:
        if ex.language in groups:
            groups[ex.language].append(ex)
    selected, used_trees = [], set()
    for lang in ("zh", "en"):
        candidates = list(groups[lang])
        rng.shuffle(candidates)
        for ex in candidates:
            if ex.tree_id in used_trees:
                continue
            selected.append(ex); used_trees.add(ex.tree_id)
            if sum(x.language == lang for x in selected) >= args.samples // 2:
                break
    if len(selected) < args.samples:
        candidates = list(examples); rng.shuffle(candidates)
        for ex in candidates:
            if ex.tree_id in used_trees:
                continue
            selected.append(ex); used_trees.add(ex.tree_id)
            if len(selected) >= args.samples:
                break
    selected = selected[:args.samples]
    if len(selected) < args.samples:
        raise RuntimeError("could not select requested distinct-tree held-out prompts")
    greedy_path = Path(args.output)
    sampling_path = greedy_path.with_name(greedy_path.stem + "-sampling" + greedy_path.suffix)
    greedy_path.parent.mkdir(parents=True, exist_ok=True)
    reference_rows = []
    with greedy_path.open("w", encoding="utf-8") as greedy_stream, sampling_path.open("w", encoding="utf-8") as sampling_stream:
        for index, ex in enumerate(selected):
            from adgi.dialogue_prompt import render_prompt
            prompt = render_prompt(ex.turns[:-1])
            score = score_reference_targets(model, tokenizer, ex.turns, device=args.device)
            reference_rows.append({"language": ex.language, **score})
            ids = torch.tensor([tokenizer.encode(prompt, add_bos=True)], dtype=torch.long, device=args.device)
            greedy = model.generate(ids, max_new_tokens=args.max_new_tokens, eos_token_id=tokenizer.EOS)
            sampled = sample_response(model, ids, max_new_tokens=args.max_new_tokens, eos_token_id=tokenizer.EOS,
                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, seed=args.sampling_seed + index)
            greedy_ids = greedy[0, ids.shape[1]:].tolist()
            sampled_ids = sampled[0, ids.shape[1]:].tolist()

            def generation_fields(generated_ids):
                stopped = bool(generated_ids and generated_ids[-1] == tokenizer.EOS)
                content_ids = generated_ids[:-1] if stopped else generated_ids
                generated_text = tokenizer.decode(content_ids).strip()
                return {"generated": generated_text, "generated_token_count": len(content_ids),
                    "stopped_on_eos": stopped,
                    "truncated": (not stopped and len(generated_ids) >= args.max_new_tokens),
                    "empty_output": not bool(generated_text),
                    "repeated_3gram_rate": round(repeated_ngram_rate(content_ids, 3), 6)}

            common = {"id": ex.example_id, "tree_id": ex.tree_id, "language": ex.language,
                "conversation_prefix": [{"role": role, "content": content} for role, content in ex.turns[:-1]],
                "reference": ex.turns[-1][1]}
            greedy_stream.write(json.dumps({**common, "decoding": "greedy", **generation_fields(greedy_ids)}, ensure_ascii=False) + "\n")
            sampling_stream.write(json.dumps({**common, "decoding": "seeded_top_k_top_p",
                "sampling": {"seed": args.sampling_seed + index, "temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p},
                **generation_fields(sampled_ids)}, ensure_ascii=False) + "\n")
    greedy_rows = [json.loads(line) for line in greedy_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    sampling_rows = [json.loads(line) for line in sampling_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    from collections import Counter
    summary = {"schema": "adgi-native-dialogue-generation-eval-v3", "samples_generated_per_mode": len(selected),
        "provenance": {
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "validation_jsonl_sha256": sha256_file(args.validation_jsonl),
            "validation_examples": len(examples),
            "validation_language_counts": dict(sorted(Counter(ex.language for ex in examples).items())),
            "selected_language_counts": dict(sorted(Counter(ex.language for ex in selected).items())),
            "split_verification": split_verification,
        },
        "greedy_output": str(greedy_path), "sampling_output": str(sampling_path),
        "greedy_metrics": summarize_generation_rows(greedy_rows),
        "sampling_metrics": summarize_generation_rows(sampling_rows),
        "teacher_forced_reference_metrics": summarize_reference_rows(reference_rows),
        "sampling": {"seed_base": args.sampling_seed, "temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p},
        "scope": "same checkpoint and held-out prompts; automatic metrics are diagnostics only; human review required"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
