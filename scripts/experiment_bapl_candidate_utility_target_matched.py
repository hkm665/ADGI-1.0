#!/usr/bin/env python3
"""Target-position-matched follow-up for BAPL candidate utility.

The two candidate sets are the same as experiment_bapl_candidate_utility.py.
Each arm receives exactly the same number of supervised next-token targets per
optimizer update. Raw-byte and input-token exposure are reported separately.
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.open_growth_tokenizer import BoundaryAwarePhraseTokenizer
from scripts.experiment_bapl_candidate_utility import (
    _candidate_frequency_pool, _length_matched_control, _child_tokenizer,
)
from scripts.experiment_bapl_post_growth_embedding_ablation import (
    _batch, _corpora, _evaluate, _train_steps,
)


def _target_matched_batch(tokenizer, texts, target_budget, device):
    rows = [tokenizer.encode(text, add_bos=True, add_eos=True) for text in texts]
    selected_rows = []
    selected_texts = []
    total_targets = 0
    cursor = 0
    while total_targets < target_budget:
        row_index = cursor % len(rows)
        row = rows[row_index]
        selected_rows.append(row)
        selected_texts.append(texts[row_index])
        total_targets += max(0, len(row) - 1)
        cursor += 1
        if cursor > 10000:
            raise RuntimeError("unable to fill target-position budget")
    width = max(map(len, selected_rows))
    ids = torch.zeros((len(selected_rows), width), dtype=torch.long, device=device)
    mask = torch.zeros((len(selected_rows), width), dtype=torch.bool, device=device)
    labels = torch.full((len(selected_rows), width), -100, dtype=torch.long, device=device)
    remaining = target_budget
    for index, row in enumerate(selected_rows):
        size = len(row)
        ids[index, :size] = torch.tensor(row, dtype=torch.long, device=device)
        mask[index, :size] = True
        # The model shifts labels internally: index zero is context, and
        # supervised target positions are labels[:, 1:].
        labels[index, 0] = row[0]
        take = min(max(0, size - 1), remaining)
        if take:
            labels[index, 1:1 + take] = torch.tensor(row[1:1 + take], dtype=torch.long, device=device)
            remaining -= take
    if remaining != 0:
        raise AssertionError("target budget was not filled exactly")
    observed = int(labels[:, 1:].ne(-100).sum().item())
    if observed != target_budget:
        raise AssertionError(f"expected {target_budget} targets, got {observed}")
    return ids, mask, labels, {
        "source_documents_repeated": len(selected_rows),
        "target_positions_per_step": observed,
        "nonpad_input_tokens_per_step": int(mask.sum().item()),
        "padded_input_positions_per_step": int(ids.numel()),
        "raw_utf8_bytes_per_step": sum(len(text.encode("utf-8")) for text in selected_texts),
    }


def _adapt(name, phrases, base, state_dict, optimizer_state, config,
           validation, growth, target_budget, *, seed, steps, lr, device):
    torch.manual_seed(seed + (0 if name == "compression-selected" else 1))
    model = build_model(config).to(device)
    model.load_state_dict(copy.deepcopy(state_dict))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    optimizer.load_state_dict(copy.deepcopy(optimizer_state))
    old_vocab = base.vocab_size
    old_parameter = model.token_embedding.weight
    old_rows = old_parameter.detach().clone()
    old_avg = optimizer.state[old_parameter]["exp_avg"].detach().clone()
    old_avg_sq = optimizer.state[old_parameter]["exp_avg_sq"].detach().clone()

    tokenizer = _child_tokenizer(base, phrases)
    model.resize_token_embeddings(tokenizer.vocab_size, optimizer=optimizer)
    parameter = model.token_embedding.weight
    migrated = optimizer.state[parameter]
    assert torch.equal(parameter[:old_vocab].detach(), old_rows)
    assert torch.equal(migrated["exp_avg"][:old_vocab], old_avg)
    assert torch.equal(migrated["exp_avg_sq"][:old_vocab], old_avg_sq)
    assert torch.count_nonzero(migrated["exp_avg"][old_vocab:]).item() == 0
    assert torch.count_nonzero(migrated["exp_avg_sq"][old_vocab:]).item() == 0

    ids, mask, labels, batch_stats = _target_matched_batch(
        tokenizer, growth, target_budget, device
    )
    pre_adapt_new_rows = parameter[old_vocab:].detach().clone()
    raw_bytes_per_step = batch_stats["raw_utf8_bytes_per_step"]
    gradient_norms = []
    started = time.perf_counter()
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        result = model(ids, attention_mask=mask, labels=labels)
        actual_targets = int(result["loss_token_count"])
        if actual_targets != target_budget:
            raise AssertionError(f"model counted {actual_targets}, expected {target_budget}")
        (result["loss_sum"] / target_budget).backward()
        gradient_norms.append(float(parameter.grad[old_vocab:].norm().item()))
        optimizer.step()
    elapsed = time.perf_counter() - started
    heldout = _evaluate(model, tokenizer, validation, device)
    return {
        "arm": name,
        "phrases": [phrase.decode("utf-8") for phrase in phrases],
        "tokenizer_fingerprint": tokenizer.fingerprint,
        "target_positions_per_step": batch_stats["target_positions_per_step"],
        "target_positions_total": target_budget * steps,
        "continuation_steps": steps,
        "source_documents_repeated_per_step": batch_stats["source_documents_repeated"],
        "raw_utf8_bytes_per_step": int(raw_bytes_per_step),
        "raw_utf8_bytes_total": int(raw_bytes_per_step * steps),
        "nonpad_input_tokens_per_step": batch_stats["nonpad_input_tokens_per_step"],
        "padded_input_positions_per_step": batch_stats["padded_input_positions_per_step"],
        "continuation_seconds": round(elapsed, 6),
        "heldout": heldout,
        "new_embedding_update_l2": float(
            (parameter[old_vocab:].detach() - pre_adapt_new_rows).norm().item()
        ),
        "mean_new_embedding_gradient_norm": sum(gradient_norms) / len(gradient_norms),
        "old_embedding_prefix_preserved": True,
        "optimizer_prefix_preserved": True,
        "new_optimizer_moments_zero_at_resize": True,
        "tied_embedding_head_preserved": model.lm_head.weight is parameter,
    }


def run_experiment(seed=1729, pretrain_steps=32, continuation_steps=32,
                   max_new_tokens=8, max_phrase_units=4, lr=2e-3, device="cpu"):
    train, validation, growth = _corpora()
    base = BoundaryAwarePhraseTokenizer.train(
        train, max_mining_work=250_000, max_new_tokens=8, max_phrase_units=2
    )
    mined_child = base.extend(
        growth, max_mining_work=250_000, max_new_tokens=max_new_tokens,
        max_phrase_units=max_phrase_units,
    )
    selected = mined_child.phrases[len(base.phrases):]
    if len(selected) != max_new_tokens:
        raise AssertionError("unexpected compression-selected phrase count")
    pool = _candidate_frequency_pool(base, growth, max_phrase_units)
    control = _length_matched_control(selected, pool, seed)
    config = NativeTransformerConfig(
        vocab_size=base.vocab_size, d_model=64, n_layers=2,
        n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=128,
        dropout=0.0, tie_embeddings=True,
    )
    torch.manual_seed(seed)
    model = build_model(config).to(device)
    optimizer, pretrain_seconds = _train_steps(
        model, base, train, steps=pretrain_steps, lr=lr, device=device
    )
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    optimizer_state = copy.deepcopy(optimizer.state_dict())

    # Determine the shared supervised-target budget from each tokenizer's
    # original single-pass growth batch; use the larger arm as the target.
    counts = []
    for phrases in (selected, control):
        tokenizer = _child_tokenizer(base, phrases)
        _, _, labels = _batch(tokenizer, growth, device)
        counts.append(int(labels[:, 1:].ne(-100).sum().item()))
    target_budget = max(counts)
    arms = [
        _adapt("compression-selected", selected, base, state, optimizer_state,
               config, validation, growth, target_budget, seed=seed,
               steps=continuation_steps, lr=lr, device=device),
        _adapt("length-matched-control", control, base, state, optimizer_state,
               config, validation, growth, target_budget, seed=seed,
               steps=continuation_steps, lr=lr, device=device),
    ]
    return {
        "schema": "adgi-bapl-candidate-utility-target-matched-v1",
        "seed": seed,
        "synthetic_only": True,
        "pretrained_weights_used": False,
        "pretrain_steps": pretrain_steps,
        "pretrain_seconds": round(pretrain_seconds, 6),
        "target_budget_per_step": target_budget,
        "continuation_steps": continuation_steps,
        "original_single_pass_target_positions": {
            "compression_selected": counts[0],
            "length_matched_control": counts[1],
        },
        "arms": arms,
        "limitations": [
            "synthetic corpus and two-layer diagnostic Transformer",
            "target positions and optimizer steps are matched; raw-byte exposure and input-token processing differ",
            "this is not a compute-matched comparison; report input positions and wall time",
            "candidate control matches phrase byte lengths and nearest occurrence frequency, not semantic value",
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
