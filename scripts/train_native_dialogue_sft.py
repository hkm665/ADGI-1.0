#!/usr/bin/env python3
"""Train ADGI Native Transformer on multi-turn assistant response targets."""
import argparse,hashlib,json,random
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from adgi.native_dialogue_sft_data import DialogueSFTDataset,collate_dialogue_sft,load_dialogue_jsonl
from adgi.native_training import NativeTrainingConfig,train_native_transformer
from adgi.native_transformer import NativeTransformerConfig,build_model
from adgi.native_tokenizer import ByteBPETokenizer

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def select(rows,limit,seed):
 # Explicitly balance the first pilot across Chinese and English.
 groups={lang:[x for x in rows if x.language==lang] for lang in ("zh","en")}
 if not groups["zh"] or not groups["en"]:
  raise ValueError("bilingual dialogue pilot requires both zh and en examples in each split")
 if limit is None:
  quota={lang:len(items) for lang,items in groups.items()}
 else:
  if limit<2: raise ValueError("bilingual sample limit must be at least two")
  quota={"zh":limit//2,"en":limit//2}
  quota["zh"]+=limit%2
 selected=[]
 for lang,items in groups.items():
  ranked=sorted(items,key=lambda x:hashlib.sha256(f"{seed}\\0{lang}\\0{x.example_id}".encode()).digest())
  selected.extend(ranked[:min(quota[lang],len(ranked))])
 return sorted(selected,key=lambda x:(x.language,x.example_id))
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for flag in ("train-jsonl","validation-jsonl","output","report"): p.add_argument("--"+flag,required=True)
 p.add_argument("--layers",type=int,default=48); p.add_argument("--d-model",type=int,default=256); p.add_argument("--heads",type=int,default=8); p.add_argument("--kv-heads",type=int,default=4); p.add_argument("--ffn-dim",type=int,default=704); p.add_argument("--max-seq-len",type=int,default=512); p.add_argument("--batch-size",type=int,default=2); p.add_argument("--epochs",type=int,default=1); p.add_argument("--max-train-examples",type=int); p.add_argument("--max-validation-examples",type=int); p.add_argument("--tokenizer-vocab-size",type=int,default=512); p.add_argument("--learning-rate",type=float,default=1e-4); p.add_argument("--seed",type=int,default=17); p.add_argument("--device",default="cpu"); a=p.parse_args()
 if a.layers<=0 or a.batch_size<=0 or a.max_seq_len<32 or a.tokenizer_vocab_size<260: p.error("invalid model/training dimensions")
 tp,vp=Path(a.train_jsonl),Path(a.validation_jsonl); train=load_dialogue_jsonl(tp); val=load_dialogue_jsonl(vp)
 tt={x.tree_id for x in train}; vt={x.tree_id for x in val}
 if tt&vt: raise SystemExit("conversation-tree leakage detected")
 train=select(train,a.max_train_examples,a.seed); val=select(val,a.max_validation_examples,a.seed+1)
 random.seed(a.seed); torch.manual_seed(a.seed)
 tokenizer_corpus=[text for ex in train for _role,text in ex.turns]
 tok=ByteBPETokenizer.train(tokenizer_corpus,vocab_size=a.tokenizer_vocab_size)
 td=DialogueSFTDataset(train,tokenizer=tok,max_seq_len=a.max_seq_len); vd=DialogueSFTDataset(val,tokenizer=tok,max_seq_len=a.max_seq_len)
 gen=torch.Generator().manual_seed(a.seed)
 tl=DataLoader(td,batch_size=a.batch_size,shuffle=True,generator=gen,collate_fn=collate_dialogue_sft)
 vl=DataLoader(vd,batch_size=a.batch_size,shuffle=False,collate_fn=collate_dialogue_sft)
 config=NativeTransformerConfig(vocab_size=tok.vocab_size,d_model=a.d_model,n_layers=a.layers,n_heads=a.heads,n_kv_heads=a.kv_heads,d_ff=a.ffn_dim,max_seq_len=a.max_seq_len)
 model=build_model(config); tc=NativeTrainingConfig(epochs=a.epochs,learning_rate=a.learning_rate,seed=a.seed)
 metadata={**tok.to_metadata(),"objective":"multi-turn-natural-language-dialogue-sft","train_jsonl_sha256":sha(tp),"validation_jsonl_sha256":sha(vp),"train_tree_ids_sha256":hashlib.sha256("\n".join(sorted(tt)).encode()).hexdigest(),"validation_tree_ids_sha256":hashlib.sha256("\n".join(sorted(vt)).encode()).hexdigest(),"train_example_count":len(train),"validation_example_count":len(val),"target_loss_scope":"assistant-response-tokens-only","context_truncation_policy":"preserve-latest-user-marker-and-query-suffix; retain-older-turns-when-budget-allows","context_truncation_policy_version":"2","continuation_window_context_policy":"latest-user-query-plus-prior-assistant-response-suffix","max_seq_len":a.max_seq_len,"tokenizer_training_scope":"selected training conversations only","initialization":"random_from_scratch"}
 result=train_native_transformer(model,tl,config=tc,validation_batches=vl,checkpoint_path=a.output,tokenizer_metadata=metadata,device=a.device)
 report={"schema":"adgi-native-dialogue-sft-training-report-v1","status":"completed" if not result["stopped_at_max_steps"] else "stopped_at_max_steps","scope":"real OASST1 dialogue pilot; not production conversation-quality qualification","initialization":"random_from_scratch","model_config":config.to_dict(),"parameter_count":sum(x.numel() for x in model.parameters()),"tokenizer":tok.to_metadata(),"train_examples":len(td),"validation_examples":len(vd),"train_language_counts":{lang:sum(x.language==lang for x in train) for lang in ("zh","en")},"validation_language_counts":{lang:sum(x.language==lang for x in val) for lang in ("zh","en")},"train_context_truncated":td.truncated_context_count,"validation_context_truncated":vd.truncated_context_count,"train_long_targets_dropped":td.dropped_long_target_count,"validation_long_targets_dropped":vd.dropped_long_target_count,"train_original_examples":td.original_example_count,"validation_original_examples":vd.original_example_count,"train_segmented_targets":td.segmented_target_count,"validation_segmented_targets":vd.segmented_target_count,"train_continuation_windows":td.continuation_window_count,"validation_continuation_windows":vd.continuation_window_count,"train_continuation_windows_with_user_context":td.continuation_windows_with_user_context,"validation_continuation_windows_with_user_context":vd.continuation_windows_with_user_context,"train_continuation_windows_without_user_context":td.continuation_window_count-td.continuation_windows_with_user_context,"validation_continuation_windows_without_user_context":vd.continuation_window_count-vd.continuation_windows_with_user_context,"train_user_conditioned_windows":td.user_conditioned_window_count,"validation_user_conditioned_windows":vd.user_conditioned_window_count,"train_target_tokens":td.target_token_count,"validation_target_tokens":vd.target_token_count,"train_supervised_target_tokens":td.supervised_target_token_count,"validation_supervised_target_tokens":vd.supervised_target_token_count,"target_windowing_policy":"assistant-target-user-conditioned-continuation-v2","prompt_serialization_policy":"single-newline-full-string-tokenization-v1","train_jsonl_sha256":metadata["train_jsonl_sha256"],"validation_jsonl_sha256":metadata["validation_jsonl_sha256"],"history":result["history"],"global_step":result["global_step"],"checkpoint":str(Path(a.output)),"checkpoint_sha256":sha(Path(a.output)),"checkpoint_resume_supported":True,"limitations":["No alpha.89 pretrained weight file was available; this pilot starts from random initialization.","A small-profile run does not qualify the canonical 48-layer model.","Held-out loss is not a substitute for generated-response human evaluation."]}
 Path(a.report).parent.mkdir(parents=True,exist_ok=True); Path(a.report).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 print(json.dumps({"status":report["status"],"global_step":report["global_step"],"train_examples":len(td),"validation_examples":len(vd),"checkpoint_sha256":report["checkpoint_sha256"],"history":result["history"]},ensure_ascii=False,indent=2))
if __name__=="__main__": raise SystemExit(main())
