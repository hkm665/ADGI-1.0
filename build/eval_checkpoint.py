#!/usr/bin/env python3
"""Sample a running/long-training checkpoint on a fixed prompt set.

Used at checkpoint boundaries (every 500 steps) so a multi-day run is judged by
generated behaviour, not only by loss.
"""
import argparse, json, re, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROMPTS = [
    ("zh", "你好"),
    ("zh", "你叫什么名字"),
    ("zh", "今天天气怎么样"),
    ("zh", "我需要帮助"),
    ("en", "hello"),
    ("en", "what is your name"),
    ("en", "how are you today"),
    ("en", "thanks for your help"),
]


def norm(s):
    return re.sub(r"\s+", "", s or "").strip().lower()


def distinct_ratio(texts):
    grams = []
    for t in texts:
        s = norm(t)
        grams.append({s[i:i + 3] for i in range(max(1, len(s) - 2))})
    union = set().union(*grams) if grams else set()
    total = sum(len(g) for g in grams)
    return (len(union) / total) if total else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-new-tokens", type=int, default=80)
    a = p.parse_args()

    from adgi.dialogue_prompt import render_prompt
    from adgi.native_transformer import NativeTransformerConfig, build_model
    from adgi.native_tokenizer import ByteBPETokenizer

    payload = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = NativeTransformerConfig(**payload["model_config"])
    model = build_model(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.load_state_dict(payload["model"]); model.to(device)
    tok = ByteBPETokenizer.from_metadata(payload["tokenizer_metadata"])
    model.eval()

    rows = []
    with torch.no_grad():
        for lang, prompt in PROMPTS:
            turns = (("user", prompt),)
            ids = tok.encode(render_prompt(turns), add_bos=True)
            cur = torch.tensor([ids], dtype=torch.long, device=device)
            for _ in range(a.max_new_tokens):
                logits = model(cur[:, -cfg.max_seq_len:])["logits"][0, -1]
                nxt = int(torch.argmax(logits).item())
                cur = torch.cat((cur, torch.tensor([[nxt]], dtype=torch.long, device=device)), dim=1)
                if nxt == tok.EOS:
                    break
            text = tok.decode(cur[0, len(ids):].tolist()).strip()
            rows.append({"lang": lang, "prompt": prompt, "generated": text})
            print(f"[{lang}] {prompt} -> {text[:80]}", flush=True)

    majority = 0
    seen = {}
    for r in rows:
        seen[norm(r["generated"])] = seen.get(norm(r["generated"]), 0) + 1
    majority = max(seen.values())
    summary = {
        "checkpoint": a.checkpoint,
        "step": payload.get("step"),
        "tokens": payload.get("tokens"),
        "distinct3_ratio": round(distinct_ratio([r["generated"] for r in rows]), 3),
        "most_common_output_share": round(majority / len(rows), 3),
        "samples": rows,
    }
    Path(a.output).write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
