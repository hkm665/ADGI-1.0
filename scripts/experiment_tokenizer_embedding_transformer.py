#!/usr/bin/env python3
"""Tokenizer-to-embedding-to-Transformer integration experiment.

Synthetic, from-scratch diagnostic only. It compares BAPL and byte-BPE under
matched initial vocabulary size, then grows each tokenizer and migrates the
live embedding/optimizer state without changing old rows.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from typing import Iterable

import torch

from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.open_growth_tokenizer import BoundaryAwarePhraseTokenizer


def _corpora(seed: int):
    rng = random.Random(seed)
    subjects = ["视觉条件", "因果关系", "语言模型", "动态表示", "记忆检索", "词表扩展"]
    train = []
    for i in range(32):
        subject = subjects[i % len(subjects)]
        template = (
            "当{subject}发生变化时，模型需要根据上下文预测结果。",
            "如果{subject}缺少证据，模型应保留不确定性。",
            "模型通过训练学习{subject}中的规律。",
            "我们需要验证{subject}是否能够稳定泛化。",
        )[i % 4]
        train.append(template.format(subject=subject) + f" 样本编号{i % 4}。")
    rng.shuffle(train)
    validation = [
        "当视觉条件发生变化时，模型需要根据上下文预测结果。",
        "如果记忆检索缺少证据，模型应保留不确定性。",
        "模型通过训练学习因果关系中的规律。",
        "我们需要验证动态表示是否能够稳定泛化。",
    ]
    growth = [
        "跨模态表征需要整合新的上下文证据。",
        "开放词表扩展不应破坏旧有向量表示。",
        "新增长语义短语必须获得可训练的嵌入。",
        "模型应学习多粒度语言结构之间的联系。",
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


def _loss(model, tokenizer, texts, device):
    ids, mask, labels = _batch(tokenizer, texts, device)
    with torch.no_grad():
        return float(model(ids, attention_mask=mask, labels=labels)["loss"].item())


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
    initial_loss = _loss(model, tokenizer, validation, device)
    started = time.perf_counter()
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        result = model(train_ids, attention_mask=train_mask, labels=train_labels)
        result["loss"].backward()
        optimizer.step()
    train_seconds = time.perf_counter() - started
    trained_validation_loss = _loss(model, tokenizer, validation, device)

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
        "initial_validation_loss": initial_loss,
        "trained_validation_loss": trained_validation_loss,
        "post_growth_training_loss": post_growth_loss,
        "training_steps": steps,
        "initial_training_seconds": round(train_seconds, 6),
        "old_embedding_rows_preserved": True,
        "tied_embedding_head_preserved": True,
        "optimizer_state_expanded": True,
        "new_embedding_gradient_norm": new_row_gradient_norm,
        "new_rows_trainable": True,
    }


def run_experiment(*, seed=1729, steps=32, device="cpu"):
    if device != "cpu" and not (device.startswith("cuda") and torch.cuda.is_available()):
        raise ValueError("requested device is unavailable")
    train, validation, growth = _corpora(seed)
    bapl = BoundaryAwarePhraseTokenizer.train(train, max_mining_work=2_000_000, max_new_tokens=24)
    bpe = ByteBPETokenizer.train(train, vocab_size=bapl.vocab_size, min_frequency=2)
    matched = bapl.vocab_size == bpe.vocab_size
    if not matched:
        raise AssertionError("BAPL and byte-BPE did not reach the same initial vocabulary size")
    results = [
        _run_one("BAPL", bapl, train, validation, growth, seed=seed, steps=steps, device=device),
        _run_one("byte-BPE", bpe, train, validation, growth, seed=seed, steps=steps, device=device),
    ]
    return {
        "schema": "adgi-tokenizer-embedding-transformer-v1",
        "seed": seed,
        "device": device,
        "synthetic_only": True,
        "pretrained_weights_used": False,
        "initial_vocab_matched": matched,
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
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.seed < 0 or args.steps < 1:
        parser.error("seed must be non-negative and steps must be positive")
    result = run_experiment(seed=args.seed, steps=args.steps, device=args.device)
    payload = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload + "\\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
