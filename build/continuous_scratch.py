#!/usr/bin/env python3
"""Continuous from-scratch dialogue training with visible progress and resumable checkpoints.

The stock trainer only flushes stdout at the end, so a multi-day run is a black box.
This keeps one line per 20 steps and a checkpoint every 500 steps, and stops at a
token budget rather than at an epoch count: 20 tokens/parameter is the target.
"""
import argparse, json, math, os, time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from adgi.native_dialogue_sft_data import DialogueSFTDataset, collate_dialogue_sft, load_dialogue_jsonl
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_training import save_native_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--kv-heads", type=int, default=4)
    p.add_argument("--ffn-dim", type=int, default=1408)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--token-budget", type=int, default=514_000_000)
    p.add_argument("--max-examples", type=int, default=8000)
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--tokenizer-examples", type=int, default=800)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=500)
    a = p.parse_args()

    torch.set_num_threads(2)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    examples = load_dialogue_jsonl(a.train_jsonl)
    if a.max_examples:
        examples = examples[:a.max_examples]
    tok_path = out / "tokenizer.json"
    if tok_path.exists():
        tok = ByteBPETokenizer.from_metadata(json.loads(tok_path.read_text()))
    else:
        # BPE training over the whole corpus peaks above 2 GB on a 4 GB box; a 800-conversation
        # sample gives the same merges for this corpus size and keeps the run inside memory.
        tok = ByteBPETokenizer.train([t for ex in examples[:a.tokenizer_examples] for _r, t in ex.turns], vocab_size=a.vocab_size)
        tok_path.write_text(json.dumps(tok.to_metadata()))
    ds = DialogueSFTDataset(examples, tokenizer=tok, max_seq_len=a.max_seq_len)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, collate_fn=collate_dialogue_sft)
    cfg = NativeTransformerConfig(vocab_size=tok.vocab_size, d_model=a.d_model, n_layers=a.layers,
                                  n_heads=a.heads, n_kv_heads=a.kv_heads, d_ff=a.ffn_dim,
                                  max_seq_len=a.max_seq_len, context_types=6)
    model = build_model(cfg)
    n_params = sum(x.numel() for x in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    step, tokens, best = 0, 0, float("inf")
    ckpt = out / "m.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
        step = state["step"]; tokens = state["tokens"]
        print(f"resumed at step={step} tokens={tokens:,}", flush=True)
    (out / "config.json").write_text(json.dumps({"parameters": n_params, "rows": len(ds), "args": vars(a)}, indent=1))
    print(f"params={n_params:,} windows={len(ds)} steps/epoch={len(dl)} budget={a.token_budget:,} tokens "
          f"({a.token_budget/n_params:.1f} tokens/param)", flush=True)

    model.train()
    t0 = time.time(); t_last = t0; tok_last = 0
    while tokens < a.token_budget:
        for batch in dl:
            if tokens >= a.token_budget:
                break
            lr = a.lr * min(1.0, (step + 1) / a.warmup_steps) * (0.1 + 0.9 * (1 - tokens / a.token_budget))
            for g in opt.param_groups:
                g["lr"] = lr
            logits = model(batch["input_ids"])["logits"]
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]).float(), batch["labels"][:, 1:].reshape(-1),
                ignore_index=-100)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            step += 1; tokens += int(batch["attention_mask"].sum())
            if step % a.log_every == 0:
                now = time.time()
                tps = (tokens - tok_last) / max(now - t_last, 1e-6)
                eta = (a.token_budget - tokens) / max(tps, 1e-6) / 86400
                print(f"step={step} tokens={tokens:,} ({tokens/n_params:.2f}/param) loss={loss.item():.4f} "
                      f"lr={lr:.2e} {tps:,.0f} tok/s ETA={eta:.1f}d ppl={math.exp(min(loss.item(),20)):.1f}", flush=True)
                t_last, tok_last = now, tokens
            if step % a.save_every == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                            "tokens": tokens, "model_config": cfg.to_dict(),
                            "tokenizer_metadata": tok.to_metadata()}, ckpt)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "tokens": tokens,
                "model_config": cfg.to_dict(), "tokenizer_metadata": tok.to_metadata()}, ckpt)
    print(f"DONE steps={step} tokens={tokens:,} elapsed={(time.time()-t0)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
