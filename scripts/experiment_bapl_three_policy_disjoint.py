#!/usr/bin/env python3
"""Three-policy synthetic BAPL study with strictly separated data roles.

Candidate mining uses fixed-size samples from disjoint train/scoring roles.

The corpus is synthetic and the model is a tiny diagnostic Transformer. This
script is a mechanism probe, not a natural-language performance claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time

import torch

from adgi.bapl_predictive_utility import score_candidate_continuations
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.open_growth_tokenizer import (
    BoundaryAwarePhraseTokenizer,
    _canonical_tokenizer_metadata_size,
    _tokenizer_mining_sequence,
)
from scripts.bapl_synthetic_partitions import build_synthetic_bapl_partitions
from scripts.experiment_bapl_candidate_utility import (
    _candidate_frequency_pool,
    _child_tokenizer,
    _length_matched_control,
)
from scripts.experiment_bapl_post_growth_embedding_ablation import _batch, _evaluate


def _exact_compression_gain(base, texts, phrase):
    child = _child_tokenizer(base, (phrase,))
    before = sum(len(base.encode(text, add_bos=False, add_eos=False)) for text in texts)
    after = sum(len(child.encode(text, add_bos=False, add_eos=False)) for text in texts)
    metadata_delta = (
        _canonical_tokenizer_metadata_size(child)
        - _canonical_tokenizer_metadata_size(base)
    )
    return {
        "token_stream_bytes_saved": (before - after) * 8,
        "metadata_bytes_added": metadata_delta,
        "net_serialized_bytes_saved": (before - after) * 8 - metadata_delta,
    }


def _rank_policies(records, compression_phrases, control_phrases, count):
    usable = [row for row in records if row["predictive_nll_nats_per_byte"] is not None]
    by_phrase = {row["phrase"]: row for row in usable}
    compression = [phrase.decode("utf-8") for phrase in compression_phrases]
    control = [phrase.decode("utf-8") for phrase in control_phrases]
    if len(compression) != count or len(control) != count:
        raise RuntimeError("compression and matched-control policies must have equal requested size")
    if any(phrase not in by_phrase for phrase in compression + control):
        raise RuntimeError("every fixed-policy candidate must have a valid predictive score")
    compression_order = sorted(usable, key=lambda row: (-row["net_serialized_bytes_saved"], row["phrase"]))
    predictive_order = sorted(usable, key=lambda row: (row["predictive_nll_nats_per_byte"], row["phrase"]))
    compression_rank = {row["phrase"]: i for i, row in enumerate(compression_order)}
    predictive_rank = {row["phrase"]: i for i, row in enumerate(predictive_order)}
    hybrid_order = sorted(usable, key=lambda row: (compression_rank[row["phrase"]] + predictive_rank[row["phrase"]], row["phrase"]))
    return {
        "compression-only": compression,
        "length-frequency-matched-control": control,
        "hybrid-rank-sum": [row["phrase"] for row in hybrid_order[:count]],
    }


def _train_minibatches(model, tokenizer, texts, *, steps, batch_size, lr, seed, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = random.Random(seed)
    started = time.perf_counter()
    model.train()
    for _ in range(steps):
        indices = [rng.randrange(len(texts)) for _ in range(batch_size)]
        batch_texts = [texts[index] for index in indices]
        ids, mask, labels = _batch(tokenizer, batch_texts, device)
        raw_bytes = sum(len(text.encode("utf-8")) for text in batch_texts)
        optimizer.zero_grad(set_to_none=True)
        result = model(ids, attention_mask=mask, labels=labels)
        (result["loss_sum"] / max(1, raw_bytes)).backward()
        optimizer.step()
    return optimizer, time.perf_counter() - started


def _adapt_policy(name, phrases, base, config, base_state, optimizer_state,
                  adaptation_texts, heldout_texts, *, seed, steps, batch_size,
                  lr, device, adaptation_mode="tied"):
    if adaptation_mode not in ("tied", "input-only", "output-only"):
        raise ValueError("adaptation_mode must be tied, input-only, or output-only")
    torch.manual_seed(seed + 991)
    model = build_model(config).to(device)
    model.load_state_dict(copy.deepcopy(base_state))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    optimizer.load_state_dict(copy.deepcopy(optimizer_state))
    old_vocab = base.vocab_size
    old_parameter = model.token_embedding.weight
    old_rows = old_parameter.detach().clone()
    old_avg = optimizer.state[old_parameter]["exp_avg"].detach().clone()
    old_avg_sq = optimizer.state[old_parameter]["exp_avg_sq"].detach().clone()
    tokenizer = _child_tokenizer(base, tuple(phrase.encode("utf-8") for phrase in phrases))
    model.resize_token_embeddings(tokenizer.vocab_size, optimizer=optimizer)
    parameter = model.token_embedding.weight
    initial_new_rows = parameter[old_vocab:].detach().clone()
    migrated = optimizer.state[parameter]
    initial_head_rows = model.lm_head.weight[old_vocab:].detach().clone()
    inherited_step = migrated["step"].detach().clone()
    if not torch.equal(parameter[:old_vocab].detach(), old_rows):
        raise AssertionError("old embedding rows changed during expansion")
    if not torch.equal(migrated["exp_avg"][:old_vocab], old_avg):
        raise AssertionError("AdamW first moment prefix changed")
    if not torch.equal(migrated["exp_avg_sq"][:old_vocab], old_avg_sq):
        raise AssertionError("AdamW second moment prefix changed")
    if torch.count_nonzero(migrated["exp_avg"][old_vocab:]).item():
        raise AssertionError("new first moments must start at zero")
    if torch.count_nonzero(migrated["exp_avg_sq"][old_vocab:]).item():
        raise AssertionError("new second moments must start at zero")
    if adaptation_mode != "tied":
        # Split the tied matrix into independent input/output matrices while
        # preserving byte-identical initial rows for a clean directional test.
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
        model.lm_head.weight.requires_grad_(False)
        model.token_embedding.weight.requires_grad_(False)
        if adaptation_mode == "input-only":
            trainable_parameter = model.token_embedding.weight
        else:
            trainable_parameter = model.lm_head.weight
            trainable_parameter.requires_grad_(True)
        optimizer = torch.optim.AdamW([trainable_parameter], lr=lr)
        # Match AdamW bias-correction age to the tied arm. New rows still get
        # zero moments, exactly as they do after vocabulary expansion.
        optimizer.state[trainable_parameter] = {
            "step": inherited_step.clone(),
            "exp_avg": torch.zeros_like(trainable_parameter),
            "exp_avg_sq": torch.zeros_like(trainable_parameter),
        }
        migrated = optimizer.state[trainable_parameter]
    else:
        trainable_parameter = parameter

    # Freeze the Transformer and all old vocabulary rows. In directional
    # arms the input and output matrices are independent and start identically.
    for model_parameter in model.parameters():
        model_parameter.requires_grad_(False)
    trainable_parameter.requires_grad_(True)
    row_mask = torch.zeros_like(trainable_parameter)
    row_mask[old_vocab:] = 1
    trainable_parameter.register_hook(lambda gradient: gradient * row_mask)
    preserved_old_rows = trainable_parameter[:old_vocab].detach().clone()
    preserved_old_avg = migrated.get("exp_avg", torch.zeros_like(trainable_parameter))[:old_vocab].detach().clone()
    preserved_old_avg_sq = migrated.get("exp_avg_sq", torch.zeros_like(trainable_parameter))[:old_vocab].detach().clone()

    rng = random.Random(seed ^ 0xAD61)
    gradient_norms = []
    total_raw_bytes = total_target_positions = total_input_positions = 0
    started = time.perf_counter()
    model.train()
    for _ in range(steps):
        indices = [rng.randrange(len(adaptation_texts)) for _ in range(batch_size)]
        batch_texts = [adaptation_texts[index] for index in indices]
        ids, mask, labels = _batch(tokenizer, batch_texts, device)
        raw_bytes = sum(len(text.encode("utf-8")) for text in batch_texts)
        total_raw_bytes += raw_bytes
        total_target_positions += int(labels[:, 1:].ne(-100).sum().item())
        total_input_positions += int(mask.sum().item())
        optimizer.zero_grad(set_to_none=True)
        result = model(ids, attention_mask=mask, labels=labels)
        (result["loss_sum"] / max(1, raw_bytes)).backward()
        gradient_norms.append(float(trainable_parameter.grad[old_vocab:].norm().item()))
        optimizer.step()
        # AdamW has a parameter-wide step counter; restore the frozen prefix
        # and its moments explicitly so neither momentum nor weight decay can
        # move pre-existing representations.
        with torch.no_grad():
            trainable_parameter[:old_vocab].copy_(preserved_old_rows)
            if "exp_avg" in migrated:
                migrated["exp_avg"][:old_vocab].copy_(preserved_old_avg)
                migrated["exp_avg_sq"][:old_vocab].copy_(preserved_old_avg_sq)
    elapsed = time.perf_counter() - started
    heldout = _evaluate(model, tokenizer, heldout_texts, device)
    return {
        "policy": name,
        "adaptation_mode": adaptation_mode,
        "phrases": phrases,
        "phrase_utf8_lengths": [len(phrase.encode("utf-8")) for phrase in phrases],
        "adaptation_steps": steps,
        "adaptation_batch_size": batch_size,
        "adaptation_raw_utf8_bytes_total": total_raw_bytes,
        "adaptation_raw_utf8_bytes_per_step_mean": total_raw_bytes / steps,
        "adaptation_target_positions_total": total_target_positions,
        "adaptation_nonpad_input_positions_total": total_input_positions,
        "adaptation_seconds": round(elapsed, 6),
        "heldout": heldout,
        "new_embedding_update_l2": float(
            (trainable_parameter[old_vocab:].detach() - (initial_new_rows if adaptation_mode != "output-only" else initial_head_rows)).norm().item()
        ),
        "mean_new_embedding_gradient_norm": sum(gradient_norms) / len(gradient_norms),
        "adaptation_scope": f"{adaptation_mode}; transformer_and_old_rows_frozen",
        "old_embedding_prefix_preserved": torch.equal(parameter[:old_vocab].detach(), old_rows),
        "old_output_prefix_preserved": torch.equal(model.lm_head.weight[:old_vocab].detach(), old_rows if adaptation_mode == "tied" else base_state["lm_head.weight"]),
        "optimizer_prefix_unchanged_during_adaptation": (
            ("exp_avg" not in migrated or (
                torch.equal(migrated["exp_avg"][:old_vocab], preserved_old_avg)
                and torch.equal(migrated["exp_avg_sq"][:old_vocab], preserved_old_avg_sq)
            ))
        ),
        "optimizer_state_initialization": (
            "inherited_full_state" if adaptation_mode == "tied"
            else "fresh_zero_moments_with_inherited_step_age"
        ),
        "new_optimizer_moments_zero_at_resize": bool(
            torch.count_nonzero(migrated["exp_avg"][old_vocab:]).item() == 0
            and torch.count_nonzero(migrated["exp_avg_sq"][old_vocab:]).item() == 0
        ),
        "optimizer_step_at_adaptation_start": int(migrated["step"].item()),
        "tied_embedding_head_preserved": model.lm_head.weight is parameter,
        "input_output_rows_initially_equal": torch.equal(initial_new_rows, initial_head_rows),
    }


def run_experiment(seed=1729, pretrain_steps=32, adaptation_steps=32,
                   batch_size=16, candidate_pool_size=32, new_tokens=8,
                   lr=2e-3, device="cpu"):
    partitions = build_synthetic_bapl_partitions(seed)
    train_texts = partitions.train
    scoring_texts = partitions.scoring
    adaptation_texts = partitions.adaptation
    heldout_texts = partitions.heldout

    # Mining uses deterministic samples from the designated data roles;
    # model pretraining and final evaluation retain their full partitions.
    tokenizer_train_texts = train_texts[:64]
    candidate_scoring_texts = scoring_texts[:64]
    base = BoundaryAwarePhraseTokenizer.train(
        tokenizer_train_texts, max_mining_work=5_000_000,
        max_new_tokens=8, max_phrase_units=2,
    )
    config = NativeTransformerConfig(
        vocab_size=base.vocab_size, d_model=64, n_layers=2,
        n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=128,
        dropout=0.0, tie_embeddings=True,
    )
    torch.manual_seed(seed)
    model = build_model(config).to(device)
    optimizer, pretrain_seconds = _train_minibatches(
        model, base, train_texts, steps=pretrain_steps, batch_size=batch_size,
        lr=lr, seed=seed, device=device,
    )
    base_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    optimizer_state = copy.deepcopy(optimizer.state_dict())

    compression_child = base.extend(
        candidate_scoring_texts, max_mining_work=5_000_000,
        max_new_tokens=new_tokens, max_phrase_units=4,
    )
    compression_phrases = list(compression_child.phrases[len(base.phrases):])
    if len(compression_phrases) != new_tokens:
        raise RuntimeError("compression policy did not produce requested number of phrases")

    frequency_pool = _candidate_frequency_pool(base, candidate_scoring_texts, max_units=4)
    ranked_pool = sorted(
        (phrase for phrase, count in frequency_pool.items() if count >= 2),
        key=lambda phrase: (-frequency_pool[phrase], phrase),
    )
    control_phrases = _length_matched_control(compression_phrases, frequency_pool, seed)
    candidate_phrases = list(dict.fromkeys(compression_phrases + list(control_phrases) + ranked_pool))[:candidate_pool_size]
    if len(candidate_phrases) < new_tokens:
        raise RuntimeError("candidate pool is too small for three-policy comparison")

    candidate_records = []
    model.eval()
    for phrase in candidate_phrases:
        compression = _exact_compression_gain(base, candidate_scoring_texts, phrase)
        predictive = score_candidate_continuations(
            model, base, candidate_scoring_texts, phrase, device=device
        )
        candidate_records.append({
            "phrase": phrase.decode("utf-8"),
            "occurrences_in_scoring_partition": frequency_pool.get(phrase, 0),
            **compression,
            "predictive_nll_nats_per_byte": predictive["mean_nll_nats_per_byte"],
            "predictive_nll_std": predictive["std_nll_nats_per_byte"],
            "scored_occurrences": predictive["scored_occurrences"],
            "skipped_unaligned_occurrences": predictive["skipped_unaligned_occurrences"],
            "scoring_model_input_positions": predictive["model_input_positions"],
        })
    policies = _rank_policies(candidate_records, compression_phrases, control_phrases, new_tokens)
    arms = [
        _adapt_policy(
            name, phrases, base, config, base_state, optimizer_state,
            adaptation_texts, heldout_texts, seed=seed, steps=adaptation_steps,
            batch_size=batch_size, lr=lr, device=device,
        )
        for name, phrases in policies.items()
    ]
    # Directional mechanism ablation: same compression-selected phrase set,
    # same initialization, same adaptation batches, but untied input/output
    # matrices so only one side can learn in each arm.
    for mode in ("input-only", "output-only"):
        arms.append(_adapt_policy(
            "compression-only-directional", policies["compression-only"],
            base, config, base_state, optimizer_state,
            adaptation_texts, heldout_texts, seed=seed, steps=adaptation_steps,
            batch_size=batch_size, lr=lr, device=device, adaptation_mode=mode,
        ))
    return {
        "schema": "adgi-bapl-three-policy-disjoint-synthetic-v1",
        "seed": seed,
        "synthetic_only": True,
        "pretrained_weights_used": False,
        "data_roles": {
            "base_model_training_documents": len(train_texts),
            "candidate_mining_and_scoring_partition_documents": len(scoring_texts),
            "candidate_mining_and_scoring_sample_documents": len(candidate_scoring_texts),
            "tokenizer_training_partition_documents": len(train_texts),
            "tokenizer_training_sample_documents": len(tokenizer_train_texts),
            "embedding_adaptation_documents": len(adaptation_texts),
            "final_heldout_documents": len(heldout_texts),
            "document_sets_pairwise_disjoint": True,
        },
        "model": {
            "layers": config.n_layers,
            "d_model": config.d_model,
            "max_seq_len": config.max_seq_len,
            "pretrain_steps": pretrain_steps,
            "pretrain_batch_size": batch_size,
            "pretrain_seconds": round(pretrain_seconds, 6),
        },
        "candidate_records": candidate_records,
        "policy_phrase_sets": policies,
        "arms": arms,
        "limitations": [
            "synthetic compositional text only; not evidence of natural-language capability",
            "two-layer diagnostic Transformer; no claim about the 12-16 layer baseline",
            "candidate mining and predictive scoring use deterministic 64-document samples from the designated scoring partition",
            "matched-control arm matches exact phrase byte-length multiset and nearest occurrence frequencies, not semantic value",
            "hybrid arm is selected by the sum of compression-gain and low-NLL ranks",
            "adaptation updates only new embedding rows; Transformer and old rows are frozen",
            "the tied output head shares new rows, so new-row gradients include input and output roles",
            "input-only and output-only arms split the tied matrix after expansion and adapt one side only",
            "directional arms use fresh zero-state AdamW on the trainable matrix; this is not inherited optimizer-state continuation",
            "adaptation compute and token exposure can differ across policies",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--pretrain-steps", type=int, default=32)
    parser.add_argument("--adaptation-steps", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--candidate-pool-size", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run_experiment(
        seed=args.seed, pretrain_steps=args.pretrain_steps,
        adaptation_steps=args.adaptation_steps, batch_size=args.batch_size,
        candidate_pool_size=args.candidate_pool_size, new_tokens=args.new_tokens,
        lr=args.lr, device=args.device,
    )
    payload = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
