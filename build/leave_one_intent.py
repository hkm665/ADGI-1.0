#!/usr/bin/env python3
"""Leave-one-intent-out probe: can the model answer an intent it never saw?

If it can, the narrow probe measures composition, not template lookup.
If it cannot, the probe is an 8-way classifier wearing a dialogue costume.
"""
import json, re, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
TRAIN = ROOT / "simple-dialogue" / "train.jsonl"
HELD = ROOT / "simple-dialogue" / "held.jsonl"
OUT = ROOT / "leave-one-intent"
HYPER = ["--layers", "4", "--d-model", "192", "--heads", "8", "--kv-heads", "4",
         "--ffn-dim", "520", "--max-seq-len", "128", "--batch-size", "16",
         "--epochs", "40", "--tokenizer-vocab-size", "1024", "--learning-rate", "3e-4"]


def norm(s):
    return re.sub(r"\s+", "", s or "").strip().lower()


def load(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def intent_of(dialogue_id):
    return dialogue_id.rsplit("-", 2)[0]


def main():
    train = load(TRAIN)
    held = load(HELD)
    intents = sorted({intent_of(r["id"]) for r in train})
    results = []
    for heldout in intents:
        fold = OUT / heldout
        if fold.exists():
            shutil.rmtree(fold)
        fold.mkdir(parents=True)
        kept_all = [r for r in train if intent_of(r["id"]) != heldout]
        kept = [r for i, r in enumerate(kept_all) if i % 10 != 0]
        val = [r for i, r in enumerate(kept_all) if i % 10 == 0]
        (fold / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")
        (fold / "val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val) + "\n", encoding="utf-8")
        rows = [h for h in held if intent_of(h["id"]) == heldout]
        (fold / "held.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        subprocess.run([sys.executable, "scripts/train_native_dialogue_sft.py",
                        "--train-jsonl", str(fold / "train.jsonl"),
                        "--validation-jsonl", str(fold / "val.jsonl"),
                        "--output", str(fold / "m.pt"),
                        "--report", str(fold / "report.json"), *HYPER],
                       cwd=REPO, check=True, stdout=subprocess.DEVNULL,
                       env={**__import__("os").environ, "PYTHONPATH": str(REPO)})
        gen = greedy(fold / "m.pt", rows)
        reference_templates = {norm(r["turns"][-1]["content"]): intent_of(r["id"]) for r in train}
        hits = sum(norm(g) == norm(h["reference"]) for g, h in zip(gen, rows))
        for h, g in zip(rows, gen):
            matched = reference_templates.get(norm(g), "OTHER")
            results.append({"heldout_intent": heldout, "id": h["id"], "prompt": h["conversation_prefix"][-1]["content"],
                            "reference": h["reference"], "generated": g,
                            "exact_hit": norm(g) == norm(h["reference"]),
                            "emitted_template": matched})
        (fold / "samples.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results if r["heldout_intent"] == heldout) + "\n", encoding="utf-8")
        print(f"[{heldout}] kept={len(kept)} held={len(rows)} exact_hit={hits}/{len(rows)}", flush=True)
    (OUT / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(r["exact_hit"] for r in results)
    leaked = sum(1 for r in results if r["emitted_template"] not in ("OTHER", r["heldout_intent"]))
    print(f"TOTAL exact_hit={total}/{len(results)}  emitted_a_seen_template={leaked}/{len(results)}", flush=True)


def greedy(checkpoint, rows):
    import torch
    sys.path.insert(0, str(REPO))
    from adgi.dialogue_prompt import render_prompt
    from adgi.native_training import load_native_checkpoint
    from adgi.native_transformer import NativeTransformerConfig, build_model
    from adgi.native_tokenizer import ByteBPETokenizer
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = NativeTransformerConfig(**payload["model_config"])
    model = build_model(config)
    restored = load_native_checkpoint(checkpoint, model, map_location="cpu")
    tokenizer = ByteBPETokenizer.from_metadata(restored.get("tokenizer_metadata") or {})
    model.eval()
    out = []
    with torch.no_grad():
        for row in rows:
            turns = (("user", row["conversation_prefix"][-1]["content"]),)
            ids = tokenizer.encode(render_prompt(turns), add_bos=True)
            cur = torch.tensor([ids], dtype=torch.long)
            for _ in range(96):
                logits = model(cur[:, -config.max_seq_len:])["logits"][0, -1]
                nxt = int(torch.argmax(logits).item())
                cur = torch.cat((cur, torch.tensor([[nxt]], dtype=torch.long)), dim=1)
                if nxt == tokenizer.EOS:
                    break
            out.append(tokenizer.decode(cur[0, len(ids):].tolist()).strip())
    return out


if __name__ == "__main__":
    main()
