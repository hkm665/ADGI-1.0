#!/usr/bin/env python3
"""Controlled post-growth embedding adaptation ablation (synthetic only).

The pre-growth BAPL tokenizer/model is trained once per seed. Three arms then
start from the exact same model state: no vocabulary growth, random new rows,
and compositional-mean new rows. Candidate phrases are mined once and held
fixed across the two growth arms. All arms receive identical continuation
steps and raw UTF-8 examples; evaluation is performed after continuation on a
held-out set using each arm's own tokenizer.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.open_growth_tokenizer import BoundaryAwarePhraseTokenizer


def _corpora():
    train = [
        "模型根据上下文预测结果。",
        "模型根据上下文预测结果。",
        "模型根据上下文判断变化。",
        "模型根据上下文判断变化。",
        "语言模型学习上下文结构。",
        "语言模型学习上下文结构。",
        "证据支持当前判断。",
        "证据支持当前判断。",
    ]
    validation = [
        "模型根据上下文预测变化。",
        "如果证据缺失，模型保留不确定性。",
        "模型学习语言结构并预测结果。",
        "新的上下文会改变模型判断。",
        "语言模型根据证据更新预测。",
        "上下文变化时重新评估结论。",
    ]
    growth = [
        "跨模态表征整合上下文证据。",
        "跨模态表征整合上下文证据。",
        "开放词表扩展必须保留旧表示。",
        "开放词表扩展必须保留旧表示。",
        "动态表示学习需要稳定更新。",
        "动态表示学习需要稳定更新。",
    ]
    return train, validation, growth


def _batch(tokenizer, texts, device):
    encoded = [tokenizer.encode(text, add_bos=True, add_eos=True) for text in texts]
    width = max(len(row) for row in encoded)
    ids = torch.zeros((len(encoded), width), dtype=torch.long, device=device)
    mask = torch.zeros((len(encoded), width), dtype=torch.bool, device=device)
    labels = torch.full((len(encoded), width), -100, dtype=torch.long, device=device)
    for index, row in enumerate(encoded):
        ids[index, :len(row)] = torch.tensor(row, dtype=torch.long, device=device)
        mask[index, :len(row)] = True
        labels[index, :len(row)] = torch.tensor(row, dtype=torch.long, device=device)
    return ids, mask, labels


def _evaluate(model, tokenizer, texts, device):
    ids, mask, labels = _batch(tokenizer, texts, device)
    model.eval()
    with torch.no_grad():
        result = model(ids, attention_mask=mask, labels=labels)
    raw_bytes = sum(len(text.encode("utf-8")) for text in texts)
    loss_sum = float(result["loss_sum"].item())
    return {
        "loss": float(result["loss"].item()),
        "loss_sum": loss_sum,
        "target_tokens": int(result["loss_token_count"]),
        "raw_utf8_bytes": raw_bytes,
        "bits_per_byte": loss_sum / raw_bytes / 0.6931471805599453,
    }


def _train_steps(model, tokenizer, texts, *, steps, lr, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    ids, mask, labels = _batch(tokenizer, texts, device)
    raw_bytes = sum(len(text.encode("utf-8")) for text in texts)
    started = time.perf_counter()
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        result = model(ids, attention_mask=mask, labels=labels)
        (result["loss_sum"] / raw_bytes).backward()
        optimizer.step()
    return optimizer, time.perf_counter() - started


def _continue_arm(name, base_state, base_optimizer_state, base_config, base_tokenizer, grown_tokenizer,
                  validation_texts, growth_texts, *, seed, steps,
                  lr, init_mode, device):
    torch.manual_seed(seed + {"no-growth": 0, "random": 1, "compositional": 2}[name])
    model = build_model(base_config).to(device)
    model.load_state_dict(copy.deepcopy(base_state))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    optimizer.load_state_dict(copy.deepcopy(base_optimizer_state))

    old_vocab = base_tokenizer.vocab_size
    old_parameter = model.token_embedding.weight
    old_rows = old_parameter.detach().clone()
    old_exp_avg = optimizer.state[old_parameter]["exp_avg"].detach().clone()
    old_exp_avg_sq = optimizer.state[old_parameter]["exp_avg_sq"].detach().clone()
    added = 0
    old_rows_preserved_at_resize = True
    optimizer_state_prefix_preserved = True
    optimizer_new_rows_zero_initialized = True
    if name != "no-growth":
        if grown_tokenizer.vocab_size <= old_vocab:
            raise AssertionError("fixed extension candidate set added no vocabulary rows")
        added = grown_tokenizer.vocab_size - old_vocab
        model.resize_token_embeddings(grown_tokenizer.vocab_size, optimizer=optimizer)
        old_rows_preserved_at_resize = torch.equal(
            model.token_embedding.weight[:old_vocab].detach(), old_rows
        )
        if not old_rows_preserved_at_resize:
            raise AssertionError("vocabulary resize changed pre-existing embedding rows")
        migrated_state = optimizer.state[model.token_embedding.weight]
        optimizer_state_prefix_preserved = (
            torch.equal(migrated_state["exp_avg"][:old_vocab], old_exp_avg)
            and torch.equal(migrated_state["exp_avg_sq"][:old_vocab], old_exp_avg_sq)
        )
        optimizer_new_rows_zero_initialized = (
            torch.count_nonzero(migrated_state["exp_avg"][old_vocab:]).item() == 0
            and torch.count_nonzero(migrated_state["exp_avg_sq"][old_vocab:]).item() == 0
        )
        if not optimizer_state_prefix_preserved or not optimizer_new_rows_zero_initialized:
            raise AssertionError("optimizer moments were not migrated with preserved prefix and zero new rows")
        if init_mode == "compositional":
            with torch.no_grad():
                for offset, phrase in enumerate(grown_tokenizer.phrases[ len(base_tokenizer.phrases): ]):
                    text = phrase.decode("utf-8", errors="strict")
                    component_ids = base_tokenizer.encode(text, add_bos=False, add_eos=False)
                    if not component_ids or any(token_id >= old_vocab for token_id in component_ids):
                        raise AssertionError("new phrase must decompose entirely into old-vocabulary IDs")
                    model.token_embedding.weight[old_vocab + offset].copy_(
                        model.token_embedding.weight[component_ids].mean(dim=0)
                    )

    tokenizer = base_tokenizer if name == "no-growth" else grown_tokenizer
    parameter = model.token_embedding.weight
    pre_adapt_rows = parameter.detach().clone()
    ids, mask, labels = _batch(tokenizer, growth_texts, device)
    raw_bytes = sum(len(text.encode("utf-8")) for text in growth_texts)
    gradient_norms = []
    started = time.perf_counter()
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        result = model(ids, attention_mask=mask, labels=labels)
        (result["loss_sum"] / raw_bytes).backward()
        if added:
            gradient_norms.append(float(parameter.grad[old_vocab:].norm().item()))
        optimizer.step()
    continuation_seconds = time.perf_counter() - started

    final_rows = parameter.detach()
    old_drift = float((final_rows[:old_vocab] - old_rows).norm().item())
    new_update = float((final_rows[old_vocab:] - pre_adapt_rows[old_vocab:]).norm().item()) if added else 0.0
    evaluation = _evaluate(model, tokenizer, validation_texts, device)
    return {
        "arm": name,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "added_tokens": added,
        "continuation_steps": steps,
        "continuation_raw_utf8_bytes": raw_bytes * steps,
        "continuation_target_positions_per_step": int(labels[:, 1:].ne(-100).sum().item()),
        "continuation_seconds": round(continuation_seconds, 6),
        "post_growth_validation": evaluation,
        "old_embedding_drift_l2": old_drift,
        "new_embedding_update_l2": new_update,
        "mean_new_embedding_gradient_norm": (
            sum(gradient_norms) / len(gradient_norms) if gradient_norms else 0.0
        ),
        "old_embedding_rows_preserved_at_resize": old_rows_preserved_at_resize,
        "tied_embedding_head_preserved": model.lm_head.weight is model.token_embedding.weight,
        "optimizer_state_expanded": (
            not added or tuple(optimizer.state[parameter]["exp_avg"].shape) == tuple(parameter.shape)
        ),
        "optimizer_state_prefix_preserved": optimizer_state_prefix_preserved,
        "optimizer_new_rows_zero_initialized": optimizer_new_rows_zero_initialized,
    }


def run_experiment(*, seed=1729, pretrain_steps=32, continuation_steps=32,
                   max_new_tokens=8, max_phrase_units=4, lr=2e-3, device="cpu"):
    if device != "cpu" and not (device.startswith("cuda") and torch.cuda.is_available()):
        raise ValueError("requested device is unavailable")
    random.seed(seed)
    torch.manual_seed(seed)
    train, validation, growth = _corpora()
    base_tokenizer = BoundaryAwarePhraseTokenizer.train(
        train, max_mining_work=250_000, max_new_tokens=8, max_phrase_units=2
    )
    grown_tokenizer = base_tokenizer.extend(
        growth, max_mining_work=250_000, max_new_tokens=max_new_tokens,
        max_phrase_units=max_phrase_units,
    )
    if grown_tokenizer.vocab_size <= base_tokenizer.vocab_size:
        raise AssertionError("growth corpus must produce at least one new phrase")

    config = NativeTransformerConfig(
        vocab_size=base_tokenizer.vocab_size, d_model=64, n_layers=2,
        n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=128,
        dropout=0.0, tie_embeddings=True,
    )
    base_model = build_model(config).to(device)
    base_optimizer, pretrain_seconds = _train_steps(
        base_model, base_tokenizer, train, steps=pretrain_steps, lr=lr, device=device
    )
    base_state = {key: value.detach().clone() for key, value in base_model.state_dict().items()}
    pre_growth_validation = _evaluate(base_model, base_tokenizer, validation, device)

    arms = [
        _continue_arm("no-growth", base_state, base_optimizer.state_dict(), config, base_tokenizer, grown_tokenizer,
                      validation, growth, seed=seed, steps=continuation_steps,
                      lr=lr, init_mode="none", device=device),
        _continue_arm("random", base_state, base_optimizer.state_dict(), config, base_tokenizer, grown_tokenizer,
                      validation, growth, seed=seed, steps=continuation_steps,
                      lr=lr, init_mode="random", device=device),
        _continue_arm("compositional", base_state, base_optimizer.state_dict(), config, base_tokenizer, grown_tokenizer,
                      validation, growth, seed=seed, steps=continuation_steps,
                      lr=lr, init_mode="compositional", device=device),
    ]
    if not all(item["old_embedding_rows_preserved_at_resize"] and
               item["tied_embedding_head_preserved"] and item["optimizer_state_expanded"]
               and item["optimizer_state_prefix_preserved"]
               and item["optimizer_new_rows_zero_initialized"]
               for item in arms):
        raise AssertionError("embedding migration invariant failed")
    return {
        "schema": "adgi-post-growth-embedding-ablation-v1",
        "seed": seed,
        "synthetic_only": True,
        "pretrained_weights_used": False,
        "base_tokenizer_fingerprint": base_tokenizer.fingerprint,
        "grown_tokenizer_fingerprint": grown_tokenizer.fingerprint,
        "new_phrases": [item.decode("utf-8") for item in
                        grown_tokenizer.phrases[len(base_tokenizer.phrases):]],
        "model_config": {"layers": 2, "d_model": 64, "heads": 4, "d_ff": 128},
        "pretrain_steps": pretrain_steps,
        "pretrain_seconds": round(pretrain_seconds, 6),
        "continuation_steps": continuation_steps,
        "pre_growth_validation": pre_growth_validation,
        "arms": arms,
        "limitations": [
            "small synthetic corpus and two-layer diagnostic model",
            "composition uses a mean of old token embeddings and may discard order",
            "the no-growth arm has a different tokenization and is a control, not a perfectly identical target sequence",
            "this experiment isolates initialization with fixed candidate phrases; it does not establish natural-language generalization",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--pretrain-steps", type=int, default=32)
    parser.add_argument("--continuation-steps", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-phrase-units", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output")
    args = parser.parse_args()
    if min(args.pretrain_steps, args.continuation_steps, args.max_new_tokens,
           args.max_phrase_units) < 1 or args.lr <= 0:
        parser.error("step counts, token limits and learning rate must be positive")
    result = run_experiment(
        seed=args.seed, pretrain_steps=args.pretrain_steps,
        continuation_steps=args.continuation_steps, max_new_tokens=args.max_new_tokens,
        max_phrase_units=args.max_phrase_units, lr=args.lr, device=args.device,
    )
    payload = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
