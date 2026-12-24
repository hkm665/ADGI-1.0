#!/usr/bin/env python3
"""Generate held-out natural-language responses from a trained dialogue SFT checkpoint."""
import argparse,json
from pathlib import Path
import torch
from adgi.native_dialogue_sft_data import load_dialogue_jsonl
from adgi.native_training import load_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig,build_model
from adgi.native_tokenizer import ByteBPETokenizer

def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("--checkpoint",required=True); p.add_argument("--validation-jsonl",required=True); p.add_argument("--output",required=True); p.add_argument("--samples",type=int,default=12); p.add_argument("--max-new-tokens",type=int,default=96); p.add_argument("--device",default="cpu"); a=p.parse_args()
 if a.samples<=0 or a.max_new_tokens<=0: p.error("samples and max-new-tokens must be positive")
 payload=torch.load(a.checkpoint,map_location=a.device,weights_only=True)
 if not isinstance(payload,dict) or not isinstance(payload.get("model_config"),dict): raise ValueError("checkpoint missing model_config")
 config=NativeTransformerConfig(**payload["model_config"]); model=build_model(config)
 restored=load_native_checkpoint(a.checkpoint,model,map_location=a.device)
 metadata=restored.get("tokenizer_metadata") or {}; tokenizer=ByteBPETokenizer.from_metadata(metadata)
 if tokenizer.vocab_size!=config.vocab_size: raise ValueError("checkpoint tokenizer/model vocabulary mismatch")
 model.to(a.device).eval(); examples=load_dialogue_jsonl(a.validation_jsonl)
 # Select a deterministic, language-balanced review set with at most one
 # assistant target per conversation tree. OASST1 stores sibling branches together.
 import random
 rng=random.Random(17)
 groups={lang:[] for lang in ("zh","en")}
 for ex in examples:
  if ex.language in groups: groups[ex.language].append(ex)
 selected=[]; used_trees=set()
 for lang in ("zh","en"):
  candidates=list(groups[lang]); rng.shuffle(candidates)
  for ex in candidates:
   if ex.tree_id in used_trees: continue
   selected.append(ex); used_trees.add(ex.tree_id)
   if sum(x.language==lang for x in selected)>=a.samples//2: break
 if len(selected)<a.samples:
  candidates=list(examples); rng.shuffle(candidates)
  for ex in candidates:
   if ex.tree_id in used_trees: continue
   selected.append(ex); used_trees.add(ex.tree_id)
   if len(selected)>=a.samples: break
 selected=selected[:a.samples]
 output=Path(a.output); output.parent.mkdir(parents=True,exist_ok=True); written=0
 with output.open("w",encoding="utf-8") as stream:
  for ex in selected:
   prompt="".join(f"\n{role}: {text}" for role,text in ex.turns[:-1])+"\nassistant:"
   ids=torch.tensor([tokenizer.encode(prompt,add_bos=True)],dtype=torch.long,device=a.device)
   with torch.no_grad(): generated=model.generate(ids,max_new_tokens=a.max_new_tokens,eos_token_id=tokenizer.EOS)
   answer=tokenizer.decode(generated[0,ids.shape[1]:].tolist()).strip()
   stream.write(json.dumps({"id":ex.example_id,"tree_id":ex.tree_id,"language":ex.language,"conversation_prefix":[{"role":r,"content":t} for r,t in ex.turns[:-1]],"reference":ex.turns[-1][1],"generated":answer},ensure_ascii=False)+"\n")
   written+=1
 if written!=len(selected) or written<a.samples: raise RuntimeError("could not produce requested distinct-tree held-out samples")
 print(json.dumps({"samples_generated":written,"output":str(output),"scope":"unscored generated outputs for human review"},indent=2))
if __name__=="__main__": main()
