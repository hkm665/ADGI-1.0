#!/usr/bin/env python3
"""Verify dialogue checkpoint model and optimizer restoration in a fresh process."""
import argparse,hashlib,json
from pathlib import Path
import torch
from adgi.native_training import load_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig,build_model

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--checkpoint",required=True); p.add_argument("--output",required=True)
 a=p.parse_args()
 path=Path(a.checkpoint)
 payload=torch.load(path,map_location="cpu",weights_only=True)
 if not isinstance(payload,dict) or not isinstance(payload.get("model_config"),dict):
  raise ValueError("checkpoint is missing its model configuration")
 config=NativeTransformerConfig(**payload["model_config"])
 model=build_model(config)
 optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0.01)
 restored=load_native_checkpoint(path,model,optimizer=optimizer,map_location="cpu")
 if restored.get("optimizer_state_restored") is not True:
  raise RuntimeError("fresh-process optimizer state restoration was not confirmed")
 if not optimizer.state:
  raise RuntimeError("restored optimizer has no parameter state; no update history was restored")
 steps=[]
 for state in optimizer.state.values():
  step=state.get("step")
  if step is not None:
   steps.append(int(step.item()) if hasattr(step,"item") else int(step))
 if not steps or max(steps)<=0:
  raise RuntimeError("optimizer state contains no positive update step")
 report={"schema":"adgi-dialogue-checkpoint-restore-v1","status":"restored","checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"optimizer_state_restored":True,"optimizer_parameter_states":len(optimizer.state),"max_optimizer_step":max(steps),"model_parameter_count":sum(p.numel() for p in model.parameters()),"model_config":config.to_dict()}
 out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2)+"\\n",encoding="utf-8")
 print(json.dumps(report,indent=2))
if __name__=="__main__": main()
