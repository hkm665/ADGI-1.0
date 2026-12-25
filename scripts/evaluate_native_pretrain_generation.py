#!/usr/bin/env python3
"""Generate held-out continuations from a randomly initialized native pretraining run."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from adgi.native_data import load_text_documents, split_text_documents
from adgi.native_training import load_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer


def _language_bucket(text: str) -> str:
    cjk = sum(1 for char in text if "\\u3400" <= char <= "\\u9fff")
    latin = sum(1 for char in text if char.isascii() and char.isalpha())
    if cjk == 0 and latin == 0:
        return "other"
    return "zh" if cjk >= latin else "en"


def _select_stratified_documents(documents, *, samples: int, seed: int):
    buckets = {"zh": [], "en": [], "other": []}
    for document in documents:
        buckets[_language_bucket(document.text)].append(document)
    rng = random.Random(seed)
    for values in buckets.values():
        values.sort(key=lambda item: item.document_id)
        rng.shuffle(values)
    selected = []
    order = [key for key in ("zh", "en", "other") if buckets[key]]
    while len(selected) < samples and any(buckets[key] for key in order):
        for key in order:
            if buckets[key] and len(selected) < samples:
                selected.append(buckets[key].pop())
    return selected


def _generation_metrics(token_ids, *, ngram_size: int = 3):
    values = [int(value) for value in token_ids]
    if not values:
        return {"unique_token_ratio": 0.0, "repeated_ngram_ratio": 0.0}
    ngrams = [tuple(values[i:i + ngram_size])
              for i in range(max(0, len(values) - ngram_size + 1))]
    repeated = 0
    seen = set()
    for gram in ngrams:
        if gram in seen:
            repeated += 1
        seen.add(gram)
    return {
        "unique_token_ratio": len(set(values)) / len(values),
        "repeated_ngram_ratio": repeated / len(ngrams) if ngrams else 0.0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--prompt-tokens", type=int, default=48)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    if min(args.samples, args.prompt_tokens, args.max_new_tokens) <= 0:
        parser.error("sample and token counts must be positive")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model_config"), dict):
        raise ValueError("checkpoint is missing native model configuration")
    config = NativeTransformerConfig(**payload["model_config"])
    model = build_model(config)
    restored = load_native_checkpoint(args.checkpoint, model, map_location="cpu")
    tokenizer = ByteBPETokenizer.from_metadata(restored.get("tokenizer_metadata") or {})
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("checkpoint tokenizer/model vocabulary mismatch")
    model.eval()

    documents = load_text_documents(args.data)
    _train, validation = split_text_documents(
        documents, validation_fraction=0.1, seed=args.seed
    )
    if not validation:
        raise ValueError("held-out validation partition is empty")
    rows = []
    selected_documents = _select_stratified_documents(
        validation, samples=args.samples, seed=args.seed
    )
    for document in selected_documents:
        tokens = tokenizer.encode(document.text, add_bos=True, add_eos=True)
        if len(tokens) <= args.prompt_tokens:
            continue
        prompt = tokens[:args.prompt_tokens]
        expected = tokens[args.prompt_tokens:args.prompt_tokens + args.max_new_tokens]
        input_ids = torch.tensor([prompt], dtype=torch.long)
        generated = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.EOS,
        )[0, len(prompt):].tolist()
        rows.append({
            "document_id": document.document_id,
            "language_bucket": _language_bucket(document.text),
            "prompt": tokenizer.decode(prompt),
            "expected_continuation": tokenizer.decode(expected),
            "generated_continuation": tokenizer.decode(generated),
            "prompt_token_count": len(prompt),
            "expected_token_count": len(expected),
            "generated_token_count": len(generated),
            "generation_metrics": _generation_metrics(generated),
        })
    if not rows:
        raise ValueError("no held-out document was long enough for generation")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(json.dumps({"sample_count": len(rows), "output": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
