#!/usr/bin/env python3
"""Tokenizer-to-embedding-to-Transformer integration experiment.

Synthetic, from-scratch diagnostic only. It compares BAPL and byte-BPE under
matched initial vocabulary size, then grows each tokenizer and migrates the
live embedding/optimizer state without changing old rows.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from typing import Iterable

import torch

from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.open_growth_tokenizer import BoundaryAwarePhraseTokenizer, _lexical_spans


def _corpora(seed: int):
    # Keep tokenizer mining bounded: this experiment isolates embedding
    # learning and append-only growth, not large-corpus phrase-miner scaling.
    train = [
        "模型根据上下文预测结果。",
        "模型根据上下文预测结果。",
        "模型根据上下文判断变化。",
        "模型根据上下文判断变化。",
    ]
    validation = [
        "模型根据上下文预测变化。",
        "如果证据缺失，模型保留不确定性。",
        "模型学习语言结构并预测结果。",
        "新的上下文会改变模型判断。",
    ]
    growth = [
        "跨模态表征整合上下文证据。",
        "跨模态表征整合上下文证据。",
        "开放词表扩展必须保留旧表示。",
        "开放词表扩展必须保留旧表示。",
    ]
    return train, validation, growth

def _batch(tokenizer, texts: Iterable[str], device):
    encoded = [tokenizer.encode(text, add_bos=True, add_eos=True) for text in texts]
    width = max(map(len, encoded))
    ids = torch.zeros((len(encoded), width), dtype=torch.long, device=device)
    mask = torch.zeros((len(encoded), width), dtype=torch.bool, device=device)
    labels = torch.full((len(encoded), width), -100, dtype=torch.long, device=device)
    for row, seq in enumerate(encoded):
        ids[row, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[row, :len(seq)] = True
        labels[row, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    return ids, mask, labels


def _evaluate(model, tokenizer, texts, device):
    ids, mask, labels = _batch(tokenizer, texts, device)
    with torch.no_grad():
        result = model(ids, attention_mask=mask, labels=labels)
    token_count = int(result["loss_token_count"])
    loss_sum = float(result["loss_sum"].item())
    raw_bytes = sum(len(text.encode("utf-8")) for text in texts)
    return {
        "loss": float(result["loss"].item()),
        "loss_sum": loss_sum,
        "target_tokens": token_count,
        "raw_utf8_bytes": raw_bytes,
        "bits_per_byte": loss_sum / raw_bytes / 0.6931471805599453,
    }


def _loss(model, tokenizer, texts, device):
    return _evaluate(model, tokenizer, texts, device)["loss"]


def _target_token_count(tokenizer, texts: Iterable[str]) -> int:
    return sum(
        len(tokenizer.encode(text, add_bos=True, add_eos=True)) - 1
        for text in texts
    )


def _run_one(name, tokenizer, train, validation, growth, *, seed, steps, device):
    torch.manual_seed(seed)
    config = NativeTransformerConfig(
        vocab_size=tokenizer.vocab_size, d_model=64, n_layers=2,
        n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=128,
        dropout=0.0, tie_embeddings=True,
    )
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    train_ids, train_mask, train_labels = _batch(tokenizer, train, device)
    train_utf8_bytes = sum(len(text.encode("utf-8")) for text in train)
    if train_utf8_bytes <= 0:
        raise AssertionError("training corpus must contain UTF-8 bytes")
    initial_train_metrics = _evaluate(model, tokenizer, train, device)
    initial_validation_metrics = _evaluate(model, tokenizer, validation, device)
    started = time.perf_counter()
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        result = model(train_ids, attention_mask=train_mask, labels=train_labels)
        # Normalize the summed next-token NLL by source UTF-8 bytes.
        # This makes the optimization objective comparable across tokenizers
        # that segment the same text into very different numbers of tokens.
        (result["loss_sum"] / train_utf8_bytes).backward()
        optimizer.step()
    train_seconds = time.perf_counter() - started
    trained_train_metrics = _evaluate(model, tokenizer, train, device)
    trained_validation_metrics = _evaluate(model, tokenizer, validation, device)

    old_vocab = model.config.vocab_size
    old_rows = model.token_embedding.weight.detach().clone()
    old_fingerprint = tokenizer.fingerprint
    grown = tokenizer.extend(growth, max_new_tokens=8)
    new_vocab = grown.vocab_size
    if new_vocab <= old_vocab:
        raise AssertionError(f"{name}: growth corpus did not add any tokens")
    model.resize_token_embeddings(new_vocab, optimizer=optimizer)
    if not torch.equal(model.token_embedding.weight[:old_vocab].detach(), old_rows):
        raise AssertionError(f"{name}: vocabulary growth changed old embedding rows")
    if model.lm_head.weight is not model.token_embedding.weight:
        raise AssertionError(f"{name}: tied embedding/head identity was not preserved")
    parameter = model.token_embedding.weight
    state = optimizer.state.get(parameter, {})
    exp_avg = state.get("exp_avg")
    if exp_avg is None or tuple(exp_avg.shape) != tuple(parameter.shape):
        raise AssertionError(f"{name}: optimizer state was not expanded with embedding")
    growth_ids, growth_mask, growth_labels = _batch(grown, growth, device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    result = model(growth_ids, attention_mask=growth_mask, labels=growth_labels)
    result["loss"].backward()
    new_row_grad = parameter.grad[old_vocab:new_vocab]
    new_row_gradient_norm = float(new_row_grad.norm().item())
    if not torch.isfinite(new_row_grad).all() or new_row_gradient_norm <= 0:
        raise AssertionError(f"{name}: newly added embedding rows did not receive finite nonzero gradients")
    optimizer.step()
    post_growth_loss = _loss(model, grown, growth, device)
    return {
        "tokenizer": name,
        "initial_vocab_size": old_vocab,
        "grown_vocab_size": new_vocab,
        "added_tokens": new_vocab - old_vocab,
        "initial_tokenizer_fingerprint": old_fingerprint,
        "grown_tokenizer_fingerprint": grown.fingerprint,
        "initial_training_metrics": initial_train_metrics,
        "trained_training_metrics": trained_train_metrics,
        "initial_validation_metrics": initial_validation_metrics,
        "trained_validation_metrics": trained_validation_metrics,
        "train_token_targets": initial_train_metrics["target_tokens"],
        "validation_token_targets": initial_validation_metrics["target_tokens"],
        "post_growth_training_loss": post_growth_loss,
        "training_steps": steps,
        "training_objective": "summed_next_token_nll_per_source_utf8_byte",
        "training_utf8_bytes_per_step": train_utf8_bytes,
        "total_training_target_positions": steps * initial_train_metrics["target_tokens"],
        "total_training_utf8_bytes": steps * train_utf8_bytes,
        "initial_training_seconds": round(train_seconds, 6),
        "old_embedding_rows_preserved": True,
        "tied_embedding_head_preserved": True,
        "optimizer_state_expanded": True,
        "new_embedding_gradient_norm": new_row_gradient_norm,
        "new_rows_trainable": True,
    }


def run_experiment(*, seed=1729, steps=32, device="cpu", bapl_max_new_tokens=8, bapl_max_phrase_units=4, budget_mode="fixed"):
    if device != "cpu" and not (device.startswith("cuda") and torch.cuda.is_available()):
        raise ValueError("requested device is unavailable")
    train, validation, growth = _corpora(seed)
    bapl = BoundaryAwarePhraseTokenizer.train(
        train, max_mining_work=250_000, max_new_tokens=bapl_max_new_tokens,
        max_phrase_units=bapl_max_phrase_units,
    )
    bpe = ByteBPETokenizer.train(train, vocab_size=bapl.vocab_size, min_frequency=2)
    matched = bapl.vocab_size == bpe.vocab_size
    if not matched:
        raise AssertionError("BAPL and byte-BPE did not reach the same initial vocabulary size")
    bapl_target_count = _target_token_count(bapl, train)
    bpe_target_count = _target_token_count(bpe, train)
    if bapl_target_count <= 0 or bpe_target_count <= 0:
        raise AssertionError("both tokenizers must produce positive training target counts")
    if budget_mode == "fixed":
        bapl_steps = steps
    elif budget_mode == "target-matched":
        bapl_steps = math.ceil(steps * bpe_target_count / bapl_target_count)
    else:
        raise ValueError(f"unsupported training budget mode: {budget_mode}")
    results = [
        _run_one("BAPL", bapl, train, validation, growth, seed=seed, steps=bapl_steps, device=device),
        _run_one("byte-BPE", bpe, train, validation, growth, seed=seed, steps=steps, device=device),
    ]
    return {
        "schema": "adgi-tokenizer-embedding-transformer-v1",
        "seed": seed,
        "bapl_max_new_tokens": bapl_max_new_tokens,
        "bapl_max_phrase_units": bapl_max_phrase_units,
        "budget_mode": budget_mode,
        "base_training_steps": steps,
        "device": device,
        "synthetic_only": True,
        "pretrained_weights_used": False,
        "initial_vocab_matched": matched,
        "initial_bapl_phrases": [
            {
                "text": phrase.decode("utf-8", errors="replace"),
                "utf8_bytes": len(phrase),
                "lexical_units": len(_lexical_spans(phrase.decode("utf-8"))),
            }
            for phrase in bapl.phrases
        ],
        "model_config": {"layers": 2, "d_model": 64, "heads": 4, "d_ff": 128},
        "training_examples": len(train),
        "validation_examples": len(validation),
        "growth_examples": len(growth),
        "results": results,
        "limitations": [
            "small synthetic corpus; not an NLP benchmark",
            "two-layer model is an integration diagnostic, not the 12-16 layer language baseline",
            "one seed and short training do not establish generalization or representation quality",
            "BAPL and byte-BPE use their own append-only token IDs after matched initial vocabulary size",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bapl-max-new-tokens", type=int, default=8)
    parser.add_argument("--bapl-max-phrase-units", type=int, default=4)
    parser.add_argument("--budget-mode", choices=("fixed", "target-matched"), default="fixed")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.seed < 0 or args.steps < 1 or args.bapl_max_new_tokens < 1 or args.bapl_max_phrase_units < 1:
        parser.error("seed must be non-negative; steps and BAPL phrase limits must be positive")
    result = run_experiment(
        seed=args.seed, steps=args.steps, device=args.device,
        bapl_max_new_tokens=args.bapl_max_new_tokens,
        bapl_max_phrase_units=args.bapl_max_phrase_units,
        budget_mode=args.budget_mode,
    )
    payload = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.write(chr(10))
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
