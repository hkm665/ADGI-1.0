#!/usr/bin/env python3
"""Compare greedy and seeded top-k/top-p decoding on identical held-out prompts."""
import argparse, json, random
from pathlib import Path
import torch
from adgi.native_dialogue_sft_data import load_dialogue_jsonl
from adgi.dialogue_prompt import bounded_prompt_ids
from adgi.native_training import load_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--validation-jsonl", required=True)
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
    with greedy_path.open("w", encoding="utf-8") as greedy_stream, sampling_path.open("w", encoding="utf-8") as sampling_stream:
        for index, ex in enumerate(selected):
            prompt_ids, prompt_meta = bounded_prompt_ids(tokenizer, ex.turns[:-1], model.config.max_seq_len)
            ids = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)
            greedy = model.generate(ids, max_new_tokens=args.max_new_tokens, eos_token_id=tokenizer.EOS)
            sampled = sample_response(model, ids, max_new_tokens=args.max_new_tokens, eos_token_id=tokenizer.EOS,
                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, seed=args.sampling_seed + index)
            common = {"id": ex.example_id, "tree_id": ex.tree_id, "language": ex.language,
                "conversation_prefix": [{"role": role, "content": content} for role, content in ex.turns[:-1]],
                "reference": ex.turns[-1][1], "prompt_context": prompt_meta}
            greedy_stream.write(json.dumps({**common, "decoding": "greedy",
                "generated": tokenizer.decode(greedy[0, ids.shape[1]:].tolist()).strip()}, ensure_ascii=False) + "\n")
            sampling_stream.write(json.dumps({**common, "decoding": "seeded_top_k_top_p",
                "sampling": {"seed": args.sampling_seed + index, "temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p},
                "generated": tokenizer.decode(sampled[0, ids.shape[1]:].tolist()).strip()}, ensure_ascii=False) + "\n")
    print(json.dumps({"samples_generated_per_mode": len(selected), "greedy_output": str(greedy_path),
        "sampling_output": str(sampling_path), "sampling": {"seed_base": args.sampling_seed,
        "temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p},
        "scope": "same checkpoint and held-out prompts; human review required"}, indent=2))


if __name__ == "__main__":
    main()
