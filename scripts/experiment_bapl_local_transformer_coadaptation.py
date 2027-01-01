#!/usr/bin/env python3
"""Four-arm local Transformer co-adaptation probe; synthetic data only."""
from __future__ import annotations
import argparse, copy, json, random, time
import torch
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.open_growth_tokenizer import BoundaryAwarePhraseTokenizer
from scripts.bapl_synthetic_partitions import build_synthetic_bapl_partitions
from scripts.experiment_bapl_candidate_utility import _child_tokenizer
from scripts.experiment_bapl_three_policy_disjoint import _train_minibatches
from scripts.experiment_bapl_post_growth_embedding_ablation import _batch, _evaluate

ARM_MODULES = {
    "embedding": (),
    "attention": ("attention",),
    "ffn": ("feed_forward",),
    "joint": ("attention", "feed_forward"),
    "joint_ffn_delta_010": ("attention", "feed_forward"),
    "joint_ffn_delta_025": ("attention", "feed_forward"),
    "joint_ffn_delta_050": ("attention", "feed_forward"),
}

ARM_FFN_DELTA_MULTIPLIER = {"joint_ffn_delta_010": 0.10, "joint_ffn_delta_025": 0.25, "joint_ffn_delta_050": 0.50}

def _allowed_names(model, arm):
    if arm not in ARM_MODULES:
        raise ValueError(f"unknown arm: {arm}")
    names = {"token_embedding.weight"}
    block = model.layers[-1]
    if "attention" in ARM_MODULES[arm]:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            names.add(f"layers.{len(model.layers)-1}.attention.{name}.weight")
    if "feed_forward" in ARM_MODULES[arm]:
        if not all(hasattr(block.feed_forward, name) for name in ("gate_proj", "up_proj", "down_proj")):
            raise ValueError("local FFN co-adaptation requires SwiGLU gate/up/down projections")
        for name in ("gate_proj", "up_proj", "down_proj"):
            names.add(f"layers.{len(model.layers)-1}.feed_forward.{name}.weight")
    return names

def _evaluate_old_vocab(model, tokenizer, texts, old_vocab, device):
    """Score old-token prediction only, excluding newly added output classes."""
    import torch.nn.functional as F
    ids, mask, labels = _batch(tokenizer, texts, device)
    model.eval()
    with torch.no_grad():
        logits = model(ids, attention_mask=mask)["logits"]
        shifted_logits = logits[:, :-1, :old_vocab].contiguous()
        targets = labels[:, 1:].contiguous()
        loss_sum = F.cross_entropy(
            shifted_logits.view(-1, old_vocab), targets.view(-1),
            reduction="sum", ignore_index=-100,
        )
    raw_bytes = sum(len(t.encode("utf-8")) for t in texts)
    return {
        "old_vocab_only_bits_per_byte": float(loss_sum.item()) / max(1, raw_bytes) / 0.6931471805599453,
        "target_positions": int(targets.ne(-100).sum().item()),
        "raw_utf8_bytes": raw_bytes,
    }

def _adapt_arm(arm, phrases, base, config, base_state, optimizer_state,
               adaptation_texts, heldout_texts, *, seed, steps, batch_size, lr, device):
    torch.manual_seed(seed + 991)
    model = build_model(config).to(device)
    model.load_state_dict(copy.deepcopy(base_state))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    optimizer.load_state_dict(copy.deepcopy(optimizer_state))
    old_vocab = base.vocab_size
    old_vocab_validation_before = _evaluate_old_vocab(model, base, heldout_texts, old_vocab, device)
    old_rows = model.token_embedding.weight.detach()[:old_vocab].clone()
    tokenizer = _child_tokenizer(base, tuple(p.encode("utf-8") for p in phrases))
    model.resize_token_embeddings(tokenizer.vocab_size, optimizer=optimizer)
    emb = model.token_embedding.weight
    migrated = optimizer.state[emb]
    old_avg = migrated["exp_avg"][:old_vocab].clone()
    old_sq = migrated["exp_avg_sq"][:old_vocab].clone()
    inherited_step = int(migrated["step"].item())
    if torch.count_nonzero(migrated["exp_avg"][old_vocab:]) or torch.count_nonzero(migrated["exp_avg_sq"][old_vocab:]):
        raise AssertionError("new embedding rows must start with zero moments")
    allowed = _allowed_names(model, arm)
    params = dict(model.named_parameters())
    for name, p in params.items():
        p.requires_grad_(name in allowed)
    row_mask = torch.zeros_like(emb)
    row_mask[old_vocab:] = 1
    emb.register_hook(lambda grad: grad * row_mask)
    old_blocked = {n: p.detach().clone() for n,p in params.items() if n not in allowed}
    initial_allowed = {n: p.detach().clone() for n,p in params.items() if n in allowed}
    rng = random.Random(seed ^ 0xBA91)
    total_bytes = total_targets = total_inputs = 0
    grad_norms = {n: [] for n in allowed}
    ffn_names = [n for n in allowed if ".feed_forward." in n]
    ffn_delta_multiplier = ARM_FFN_DELTA_MULTIPLIER.get(arm, 1.0)
    ffn_update_l2_total = 0.0
    attention_update_l2_total = 0.0
    started = time.perf_counter()
    model.train()
    for _ in range(steps):
        batch = [adaptation_texts[rng.randrange(len(adaptation_texts))] for _ in range(batch_size)]
        ids, mask, labels = _batch(tokenizer, batch, device)
        raw_bytes = sum(len(t.encode("utf-8")) for t in batch)
        total_bytes += raw_bytes
        total_targets += int(labels[:,1:].ne(-100).sum().item())
        total_inputs += int(mask.sum().item())
        optimizer.zero_grad(set_to_none=True)
        result = model(ids, attention_mask=mask, labels=labels)
        (result["loss_sum"] / max(1,raw_bytes)).backward()
        for n in allowed:
            if params[n].grad is not None:
                grad_norms[n].append(float(params[n].grad.norm().item()))
        ffn_before = {n: params[n].detach().clone() for n in ffn_names}
        attention_names = [n for n in allowed if ".attention." in n]
        attention_before = {n: params[n].detach().clone() for n in attention_names}
        optimizer.step()
        with torch.no_grad():
            # Scale the actual post-AdamW FFN parameter delta, not its gradient.
            # Adam moments therefore remain comparable and are intentionally not scaled.
            for n, before in ffn_before.items():
                delta = params[n].detach() - before
                ffn_update_l2_total += float(delta.norm().item())
                params[n].copy_(before + ffn_delta_multiplier * delta)
            for n, before in attention_before.items():
                attention_update_l2_total += float((params[n].detach() - before).norm().item())
            emb[:old_vocab].copy_(old_rows)
            migrated["exp_avg"][:old_vocab].copy_(old_avg)
            migrated["exp_avg_sq"][:old_vocab].copy_(old_sq)
    elapsed = time.perf_counter()-started
    changed = {n: not torch.equal(p.detach(), (initial_allowed[n] if n in initial_allowed else old_blocked[n]))
               for n,p in params.items()}
    excluded_unchanged = all(not changed[n] for n in old_blocked)
    allowed_changed = {n: changed[n] for n in allowed}
    if not excluded_unchanged or not torch.equal(emb[:old_vocab].detach(),old_rows):
        raise AssertionError("parameter-scope or old-row invariant failed")
    if not all(allowed_changed.values()):
        raise AssertionError(f"one or more intended parameters did not update: {allowed_changed}")
    evaluation = _evaluate(model, tokenizer, heldout_texts, device)
    return {
        "arm": arm, "trainable_parameter_names": sorted(allowed),
        "changed_trainable_parameter_names": sorted(n for n,v in allowed_changed.items() if v),
        "excluded_parameters_bitwise_unchanged": excluded_unchanged,
        "old_embedding_prefix_preserved": torch.equal(emb[:old_vocab].detach(),old_rows),
        "old_embedding_optimizer_moments_preserved": (
            torch.equal(migrated["exp_avg"][:old_vocab],old_avg)
            and torch.equal(migrated["exp_avg_sq"][:old_vocab],old_sq)),
        "optimizer_step_at_adaptation_start": inherited_step,
        "new_embedding_moments_zero_at_resize": True,
        "adaptation_steps": steps, "adaptation_target_positions_total": total_targets,
        "adaptation_raw_utf8_bytes_total": total_bytes,
        "adaptation_nonpad_input_positions_total": total_inputs,
        "adaptation_seconds": round(elapsed,6), "heldout": evaluation,
        "old_vocab_validation_before": old_vocab_validation_before,
        "old_vocab_validation_after": _evaluate_old_vocab(model, base, heldout_texts, old_vocab, device),
        "new_embedding_update_l2": float((emb[old_vocab:].detach()-initial_allowed["token_embedding.weight"][old_vocab:]).norm().item()),
        "module_update_l2": {n: float((params[n].detach()-initial_allowed[n]).norm().item()) for n in allowed if n!="token_embedding.weight"},
        "ffn_parameter_delta_multiplier": ffn_delta_multiplier,
        "ffn_unscaled_step_delta_l2_sum": ffn_update_l2_total,
        "attention_step_delta_l2_sum": attention_update_l2_total,
        "mean_gradient_norm": {n: sum(v)/len(v) if v else 0.0 for n,v in grad_norms.items()},
    }

def run_experiment(seed=1729, pretrain_steps=32, adaptation_steps=32, batch_size=16,
                   new_tokens=8, lr=2e-3, device="cpu"):
    if device!="cpu" and not(device.startswith("cuda") and torch.cuda.is_available()):
        raise ValueError("requested device is unavailable")
    parts=build_synthetic_bapl_partitions(seed)
    train, scoring, adaptation, heldout = parts.train, parts.scoring, parts.adaptation, parts.heldout
    base=BoundaryAwarePhraseTokenizer.train(train[:64],max_mining_work=5_000_000,max_new_tokens=8,max_phrase_units=2)
    config=NativeTransformerConfig(vocab_size=base.vocab_size,d_model=64,n_layers=2,n_heads=4,n_kv_heads=2,d_ff=128,max_seq_len=128,dropout=0.0,tie_embeddings=True)
    torch.manual_seed(seed)
    model=build_model(config).to(device)
    optimizer,pretrain_seconds=_train_minibatches(model,base,train,steps=pretrain_steps,batch_size=batch_size,lr=lr,seed=seed,device=device)
    state={k:v.detach().clone() for k,v in model.state_dict().items()}
    opt_state=copy.deepcopy(optimizer.state_dict())
    child=base.extend(scoring[:64],max_mining_work=5_000_000,max_new_tokens=new_tokens,max_phrase_units=4)
    phrases=[p.decode("utf-8") for p in child.phrases[len(base.phrases):]]
    if len(phrases)!=new_tokens: raise RuntimeError("compression-selected phrase set size mismatch")
    arms=[_adapt_arm(a,phrases,base,config,state,opt_state,adaptation,heldout,seed=seed,steps=adaptation_steps,batch_size=batch_size,lr=lr,device=device) for a in ARM_MODULES]
    if len({(a["adaptation_target_positions_total"],a["adaptation_raw_utf8_bytes_total"]) for a in arms})!=1:
        raise AssertionError("four arms did not receive identical target and byte exposure")
    if len({a["optimizer_step_at_adaptation_start"] for a in arms})!=1:
        raise AssertionError("optimizer ages differ across arms")
    return {
        "schema":"adgi-bapl-local-transformer-coadaptation-v2","seed":seed,
        "synthetic_only":True,"pretrained_weights_used":False,
        "data_roles":{"base_training":len(train),"candidate_mining_scoring":len(scoring),"adaptation":len(adaptation),"heldout":len(heldout),"document_sets_pairwise_disjoint":True},
        "model":{"layers":config.n_layers,"d_model":config.d_model,"heads":config.n_heads,"d_ff":config.d_ff},
        "pretrain_steps":pretrain_steps,"pretrain_seconds":round(pretrain_seconds,6),
        "adaptation_steps":adaptation_steps,"batch_size":batch_size,"phrases":phrases,"arms":arms,
        "limitations":["synthetic-only small corpus and two-layer diagnostic model","local adaptation is restricted to the final block","does not establish natural-language generalization or justify production architecture changes"]
    }

def main():
    p=argparse.ArgumentParser()
    for name,default,typ in (("seed",1729,int),("pretrain-steps",32,int),("adaptation-steps",32,int),("batch-size",16,int),("new-tokens",8,int),("lr",2e-3,float)):
        p.add_argument("--"+name,type=typ,default=default)
    p.add_argument("--device",default="cpu"); p.add_argument("--output")
    a=p.parse_args()
    if min(a.pretrain_steps,a.adaptation_steps,a.batch_size,a.new_tokens)<1 or a.lr<=0: p.error("all counts and learning rate must be positive")
    result=run_experiment(seed=a.seed,pretrain_steps=a.pretrain_steps,adaptation_steps=a.adaptation_steps,batch_size=a.batch_size,new_tokens=a.new_tokens,lr=a.lr,device=a.device)
    payload=json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)
    if a.output:
        with open(a.output,"w",encoding="utf-8") as f:f.write(payload+"\n")
    print(payload)
if __name__=="__main__": main()
