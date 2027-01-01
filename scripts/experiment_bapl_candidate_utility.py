#!/usr/bin/env python3
"""Compare compression-mined phrases with length-matched repeated controls.

Synthetic-only diagnostic. Both candidate sets start from the same pretrained
model and AdamW state, have identical size and exact phrase-byte-length
multisets, and adapt on identical raw UTF-8 examples for identical steps.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from collections import Counter

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.open_growth_tokenizer import (
    BoundaryAwarePhraseTokenizer,
    _tokenizer_mining_sequence,
)
from scripts.experiment_bapl_post_growth_embedding_ablation import (
    _batch, _corpora, _evaluate, _train_steps,
)


def _candidate_frequency_pool(base_tokenizer, texts, max_units):
    counts = Counter()
    for text in texts:
        sequence = _tokenizer_mining_sequence(text, base_tokenizer)
        for start in range(len(sequence)):
            for end in range(start + 2, min(len(sequence), start + max_units) + 1):
                phrase = b"".join(sequence[start:end])
                if phrase in base_tokenizer.phrases:
                    continue
                try:
                    phrase.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    continue
                counts[phrase] += 1
    return counts


def _length_matched_control(selected, pool, seed):
    rng = random.Random(seed ^ 0xBA91)
    available = {
        phrase: frequency for phrase, frequency in pool.items()
        if frequency >= 2 and phrase not in selected
    }
    chosen = []
    used = set()
    for target in sorted(selected, key=lambda item: (len(item), item)):
        options = [
            phrase for phrase in available
            if phrase not in used and len(phrase) == len(target)
        ]
        if not options:
            raise RuntimeError(
                f"not enough repeated control candidates with byte length {len(target)}"
            )
        target_frequency = pool[target]
        options.sort(key=lambda phrase: (
            abs(available[phrase] - target_frequency),
            available[phrase],
            phrase,
        ))
        best_key = (
            abs(available[options[0]] - target_frequency),
            available[options[0]],
        )
        tied = [
            phrase for phrase in options
            if (abs(available[phrase] - target_frequency), available[phrase]) == best_key
        ]
        choice = rng.choice(tied)
        chosen.append(choice)
        used.add(choice)
    return tuple(chosen)


def _child_tokenizer(parent, phrases):
    return BoundaryAwarePhraseTokenizer(
        (*parent.phrases, *phrases),
        parent_fingerprint=parent.fingerprint,
        lineage_fingerprints=(*parent.lineage_fingerprints, parent.fingerprint),
    )


def _adapt_arm(name, phrases, base_tokenizer, base_state, optimizer_state,
               config, validation, growth, *, seed, steps, lr, device):
    torch.manual_seed(seed + (0 if name == "compression-selected" else 1))
    model = build_model(config).to(device)
    model.load_state_dict(copy.deepcopy(base_state))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    optimizer.load_state_dict(copy.deepcopy(optimizer_state))
    old_vocab = base_tokenizer.vocab_size
    old_parameter = model.token_embedding.weight
    old_rows = old_parameter.detach().clone()
    old_avg = optimizer.state[old_parameter]["exp_avg"].detach().clone()
    old_avg_sq = optimizer.state[old_parameter]["exp_avg_sq"].detach().clone()

    tokenizer = _child_tokenizer(base_tokenizer, phrases)
    model.resize_token_embeddings(tokenizer.vocab_size, optimizer=optimizer)
    parameter = model.token_embedding.weight
    assert torch.equal(parameter[:old_vocab].detach(), old_rows)
    state = optimizer.state[parameter]
    assert torch.equal(state["exp_avg"][:old_vocab], old_avg)
    assert torch.equal(state["exp_avg_sq"][:old_vocab], old_avg_sq)
    assert torch.count_nonzero(state["exp_avg"][old_vocab:]).item() == 0
    assert torch.count_nonzero(state["exp_avg_sq"][old_vocab:]).item() == 0

    pre_adapt_new_rows = parameter[old_vocab:].detach().clone()
    ids, mask, labels = _batch(tokenizer, growth, device)
    raw_bytes = sum(len(text.encode("utf-8")) for text in growth)
    gradient_norms = []
    started = time.perf_counter()
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        result = model(ids, attention_mask=mask, labels=labels)
        (result["loss_sum"] / raw_bytes).backward()
        gradient_norms.append(float(parameter.grad[old_vocab:].norm().item()))
        optimizer.step()
    elapsed = time.perf_counter() - started
    return {
        "arm": name,
        "phrases": [phrase.decode("utf-8") for phrase in phrases],
        "tokenizer_fingerprint": tokenizer.fingerprint,
        "vocab_size": tokenizer.vocab_size,
        "continuation_steps": steps,
        "continuation_raw_utf8_bytes": raw_bytes * steps,
        "target_positions_per_step": int(labels[:, 1:].ne(-100).sum().item()),
        "continuation_seconds": round(elapsed, 6),
        "heldout": _evaluate(model, tokenizer, validation, device),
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
    random.seed(seed)
    torch.manual_seed(seed)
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
        raise AssertionError(f"expected {max_new_tokens} selected phrases, got {len(selected)}")
    pool = _candidate_frequency_pool(base, growth, max_phrase_units)
    control = _length_matched_control(selected, pool, seed)
    if sorted(map(len, selected)) != sorted(map(len, control)):
        raise AssertionError("control phrase byte-length multiset does not match")
    if set(selected) & set(control):
        raise AssertionError("control phrase set overlaps compression-selected set")

    config = NativeTransformerConfig(
        vocab_size=base.vocab_size, d_model=64, n_layers=2,
        n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=128,
        dropout=0.0, tie_embeddings=True,
    )
    model = build_model(config).to(device)
    optimizer, pretrain_seconds = _train_steps(
        model, base, train, steps=pretrain_steps, lr=lr, device=device
    )
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    optimizer_state = copy.deepcopy(optimizer.state_dict())
    pre_growth = _evaluate(model, base, validation, device)
    arms = [
        _adapt_arm("compression-selected", selected, base, state, optimizer_state,
                   config, validation, growth, seed=seed, steps=continuation_steps,
                   lr=lr, device=device),
        _adapt_arm("length-matched-control", control, base, state, optimizer_state,
                   config, validation, growth, seed=seed, steps=continuation_steps,
                   lr=lr, device=device),
    ]
    return {
        "schema": "adgi-bapl-candidate-utility-v1",
        "seed": seed,
        "synthetic_only": True,
        "pretrained_weights_used": False,
        "base_tokenizer_fingerprint": base.fingerprint,
        "pretrain_steps": pretrain_steps,
        "pretrain_seconds": round(pretrain_seconds, 6),
        "continuation_steps": continuation_steps,
        "pre_growth_validation": pre_growth,
        "selected_candidate_frequencies": {p.decode("utf-8"): pool[p] for p in selected},
        "control_candidate_frequencies": {p.decode("utf-8"): pool[p] for p in control},
        "matched_phrase_byte_lengths": sorted(map(len, selected)),
        "arms": arms,
        "limitations": [
            "synthetic corpus and two-layer diagnostic Transformer",
            "control phrases are repeated and matched by exact byte length and nearest available occurrence count, but not by compression gain",
            "fixed raw-byte exposure and optimizer steps; token target counts may differ",
            "one fixed corpus and candidate pool; no claim of natural-language generalization",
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
