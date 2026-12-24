#!/usr/bin/env python3
"""Convert pinned OASST1 ready trees to tree-isolated dialogue SFT JSONL."""
import argparse,gzip,hashlib,json
from collections import Counter
from pathlib import Path
from adgi.native_dialogue_sft_data import iter_assistant_examples,split_tree_ids

def sha256(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("--archive",required=True); p.add_argument("--output-dir",required=True); p.add_argument("--validation-fraction",type=float,default=.1); p.add_argument("--seed",type=int,default=17); a=p.parse_args()
 archive=Path(a.archive); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
 rows=[]; tree_ids=set(); counts=Counter()
 with gzip.open(archive,"rt",encoding="utf-8") as stream:
  for line in stream:
   if not line.strip(): continue
   tree=json.loads(line); counts["trees_seen"]+=1
   tid=tree.get("message_tree_id")
   if isinstance(tid,str): tree_ids.add(tid)
   before=len(rows); rows.extend(iter_assistant_examples(tree)); counts["assistant_targets"]+=len(rows)-before
 if not rows or len(tree_ids)<2: raise SystemExit("insufficient valid dialogue examples")
 train_ids,val_ids=split_tree_ids(sorted(tree_ids),validation_fraction=a.validation_fraction,seed=a.seed)
 train=[]; val=[]; langs=Counter()
 for x in rows:
  row={"id":x.example_id,"tree_id":x.tree_id,"language":x.language,"turns":[{"role":r,"content":c} for r,c in x.turns]}
  langs[x.language]+=1; (val if x.tree_id in val_ids else train).append(row)
 if {x["tree_id"] for x in train}&{x["tree_id"] for x in val}: raise AssertionError("tree leakage")
 for name,data in (("train.jsonl",train),("validation.jsonl",val)):
  with (out/name).open("w",encoding="utf-8",newline="\n") as f:
   for row in data: f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
 manifest={"schema":"adgi-oasst1-dialogue-corpus-v1","source":"OpenAssistant/oasst1","source_revision":"a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb","source_file":archive.name,"source_file_sha256":sha256(archive),"license_declared":"Apache-2.0","preprocessing_version":"1.0.0","split_seed":a.seed,"validation_fraction":a.validation_fraction,"tree_count":len(tree_ids),"assistant_target_count":len(rows),"train_example_count":len(train),"validation_example_count":len(val),"train_tree_count":len(train_ids),"validation_tree_count":len(val_ids),"train_tree_ids_sha256":hashlib.sha256("\n".join(sorted(train_ids)).encode()).hexdigest(),"validation_tree_ids_sha256":hashlib.sha256("\n".join(sorted(val_ids)).encode()).hexdigest(),"language_target_counts":dict(sorted(langs.items())),"filter_policy":{"exclude_deleted":True,"exclude_review_result_false":True,"exclude_synthetic_messages":True,"exclude_positive_pii_labels":True,"require_role_alternation":True,"require_consistent_language_per_path":True,"assistant_targets_only":True},"training_eligibility":"INTERNAL_RESEARCH_PILOT_ONLY","production_training_eligibility":"NOT_APPROVED","training_status":"PILOT_TRAINING_PENDING","checkpoint":None,"counts":dict(counts)}
 (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 print(json.dumps({k:manifest[k] for k in ("tree_count","assistant_target_count","train_example_count","validation_example_count","train_tree_count","validation_tree_count","source_file_sha256","training_eligibility")},indent=2))
if __name__=="__main__": raise SystemExit(main())
