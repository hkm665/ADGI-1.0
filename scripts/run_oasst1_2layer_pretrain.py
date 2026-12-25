#!/usr/bin/env python3
"""Run a 2-layer ADGI from-scratch causal-LM pilot on pinned OASST1 text."""
import argparse, gzip, hashlib, json, random, subprocess, sys
from pathlib import Path
from adgi.native_dialogue_sft_data import split_tree_ids
from adgi.native_data import load_text_documents, split_text_documents
from adgi.native_training import load_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer
import torch

REV="a2c461b87baf5f2c581c20ca75d13e4d7b21c5cb"
ARCHIVE_SHA="2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7"
ARCHIVE_URL=f"https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/{REV}/2023-04-12_oasst_ready.trees.jsonl.gz"
LICENSE_URL="https://huggingface.co/datasets/OpenAssistant/oasst1"

def is_usable(node):
    labels=node.get("labels") or {}
    if isinstance(labels,dict): pii=labels.get("pii",{})
    elif isinstance(labels,list): pii=next((x for x in labels if isinstance(x,dict) and x.get("name")=="pii"),{})
    else: pii={}
    value=pii.get("value",0) if isinstance(pii,dict) else 0
    return (node.get("deleted") is not True and node.get("review_result") is not False
        and node.get("synthetic") is not True and not (isinstance(value,(int,float)) and value>0)
        and node.get("role") in ("prompter","assistant") and node.get("lang") in ("zh","en")
        and isinstance(node.get("text"),str) and bool(node["text"].strip()))

def collect_tree(tree):
    tid=tree.get("message_tree_id"); root=tree.get("prompt")
    if not isinstance(tid,str) or not tid or not isinstance(root,dict): return tid,{"zh":[],"en":[]}
    out={"zh":[],"en":[]}; seen=set()
    def walk(node):
        if not isinstance(node,dict) or not is_usable(node): return
        mid=node.get("message_id")
        if not isinstance(mid,str) or not mid or mid in seen: return
        seen.add(mid); role="user" if node["role"]=="prompter" else "assistant"
        out[node["lang"]].append((mid,role,node["text"].strip()))
        for child in node.get("replies") or []: walk(child)
    walk(root)
    return tid,out

def _cap_tree_ids(ids,limit,seed,partition):
    if limit is None or len(ids)<=limit: return list(ids)
    ranked=sorted(ids,key=lambda tid:hashlib.sha256(f"{seed}|{partition}|{tid}".encode()).hexdigest())
    return sorted(ranked[:limit])

def _cap_tree_ids_stratified(ids,trees,limit,seed,partition):
    """Cap complete trees while reserving half the budget for each language."""
    if limit is None or len(ids)<=limit:
        selected=list(ids)
    else:
        quota=max(1,limit//2)
        zh=sorted((tid for tid in ids if trees[tid]["zh"]),
                  key=lambda tid:hashlib.sha256(f"{seed}|{partition}|zh|{tid}".encode()).hexdigest())
        en=sorted((tid for tid in ids if trees[tid]["en"]),
                  key=lambda tid:hashlib.sha256(f"{seed}|{partition}|en|{tid}".encode()).hexdigest())
        selected_set=set(zh[:quota]) | set(en[:quota])
        remaining=sorted((tid for tid in ids if tid not in selected_set),
                         key=lambda tid:hashlib.sha256(f"{seed}|{partition}|fill|{tid}".encode()).hexdigest())
        selected_set.update(remaining[:max(0,limit-len(selected_set))])
        selected=sorted(selected_set)
    if not any(trees[tid]["zh"] for tid in selected) or not any(trees[tid]["en"] for tid in selected):
        raise ValueError(f"{partition} tree cap cannot retain both zh and en")
    return selected

def document_repeat_count(partition,language,zh_repeat):
    """Oversample Chinese training text only; keep validation at natural weight."""
    if partition not in ("train","validation"):
        raise ValueError("partition must be 'train' or 'validation'")
    if isinstance(zh_repeat,bool) or not isinstance(zh_repeat,int) or zh_repeat < 1:
        raise ValueError("zh_repeat must be a positive integer")
    return zh_repeat if partition == "train" and language == "zh" else 1

def prepare_corpus(archive,out_dir,seed=17,validation_fraction=.1,zh_repeat=4,max_train_trees=32,max_validation_trees=16):
    archive=Path(archive); out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest!=ARCHIVE_SHA: raise ValueError("pinned OASST1 archive SHA-256 mismatch")
    trees={}; counts={"zh":0,"en":0}
    with gzip.open(archive,"rt",encoding="utf-8") as stream:
        for line in stream:
            if not line.strip(): continue
            tid,items=collect_tree(json.loads(line))
            if tid:
                trees[tid]=items
                for lang in counts: counts[lang]+=len(items[lang])
    usable=sorted(t for t,x in trees.items() if x["zh"] or x["en"])
    train_ids,val_ids=split_tree_ids(usable,validation_fraction=validation_fraction,seed=seed)
    train_ids=_cap_tree_ids_stratified(train_ids,trees,max_train_trees,seed,"train")
    val_ids=_cap_tree_ids_stratified(val_ids,trees,max_validation_trees,seed,"validation")
    records=[]; partition_counts={}
    for part,ids in (("train",train_ids),("validation",val_ids)):
        texts={}; part_counts={}
        for lang in ("zh","en"):
            chunks=[f"\n{role}: {content}\n" for tid in sorted(ids) for _,role,content in trees[tid][lang]]
            texts[lang]="\n".join(chunks); part_counts[lang]=len(chunks)
        if not texts["zh"] or not texts["en"]: raise ValueError(f"{part} split lacks zh or en")
        partition_counts[part]=part_counts
        for lang in ("en","zh"):
            for copy_index in range(document_repeat_count(part,lang,zh_repeat)):
                content=texts[lang]; doc_id=f"oasst1-{part}-{lang}-{copy_index}"
                records.append({"id":doc_id,"text":content,"language":lang,"domain":"general_conversation",
                    "split_family_id":f"oasst1-tree-partition-{part}","source_corpus_id":f"oasst1-{REV}",
                    "source_id":"OpenAssistant/oasst1","source_version":REV,
                    "source_document_path":f"derived/{part}/{lang}-{copy_index}.txt",
                    "source_content_sha256":hashlib.sha256(content.encode()).hexdigest(),
                    "source_archive_sha256":digest,"acquisition_ref":ARCHIVE_URL,
                    "license_status":"licensed","license_ref":LICENSE_URL})
    corpus=out/"corpus.jsonl"
    with corpus.open("w",encoding="utf-8",newline="\n") as f:
        for row in records: f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
    manifest={"schema":"adgi-oasst1-2layer-causal-pretrain-v1","source":"OpenAssistant/oasst1",
        "source_revision":REV,"archive_sha256":digest,"declared_license":"Apache-2.0",
        "training_eligibility":"INTERNAL_RESEARCH_PILOT_ONLY","production_training_eligibility":"NOT_APPROVED",
        "training_status":"PRETRAINING_PENDING","initialization":"random_from_scratch",
        "objective":"causal_next_token_prediction_on_user_and_assistant_messages",
        "filters":{"languages":["zh","en"],"exclude_deleted":True,"exclude_rejected":True,
            "exclude_synthetic":True,"exclude_positive_pii":True},
        "tree_split":{"seed":seed,"validation_fraction":validation_fraction,
            "train_tree_count":len(train_ids),"validation_tree_count":len(val_ids)},
        "message_counts":counts,"partition_message_counts":partition_counts,
        "pilot_tree_caps":{"train":max_train_trees,"validation":max_validation_trees},
        "zh_oversampling_factor":zh_repeat,"zh_oversampling_scope":"train_only",
        "validation_oversampling_factor":1,"document_count":len(records),
        "corpus_sha256":hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "warning":"Dataset-card license declaration only; internal pilot, not legal or production-rights approval."}
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest

def mark_manifest_training_complete(manifest_path, report_path, checkpoint_path, samples_path, report):
    """Bind the final run state and artifact digests into the corpus manifest."""
    manifest_path=Path(manifest_path)
    report_path=Path(report_path)
    checkpoint_path=Path(checkpoint_path)
    samples_path=Path(samples_path)
    epochs=report.get("completed_epochs")
    if not isinstance(epochs,int) or epochs < 1:
        raise ValueError("completed pretraining report must contain a positive completed_epochs")
    if not checkpoint_path.is_file() or not samples_path.is_file() or not report_path.is_file():
        raise FileNotFoundError("cannot finalize manifest before report, checkpoint and held-out outputs exist")
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update({
        "training_status":"COMPLETED",
        "completed_epochs":epochs,
        "global_step":int(report.get("global_step",0)),
        "checkpoint_sha256":hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "pretraining_report_sha256":hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "heldout_continuations_sha256":hashlib.sha256(samples_path.read_bytes()).hexdigest(),
    })
    if manifest["global_step"] < 1:
        raise ValueError("completed pretraining report must contain a positive global_step")
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\\n",encoding="utf-8")
    return manifest

def train_and_evaluate(archive,out_dir,seed=17,max_train_trees=4096,max_validation_trees=1024,epochs=2,max_steps=8192,d_model=192,d_ff=528,heads=6,kv_heads=3,tokenizer_sample_bytes=4000000):
    out=Path(out_dir); manifest=prepare_corpus(archive,out,seed=seed,
        max_train_trees=max_train_trees,max_validation_trees=max_validation_trees)
    checkpoint=out/"adgi-2layer-base.pt"; report_path=out/"pretraining-report.json"
    command=[sys.executable,"-m","adgi.native_pretrain","--data",str(out/"corpus.jsonl"),
        "--output",str(checkpoint),"--profile","smoke","--layers","2","--d-model",str(d_model),
        "--heads",str(heads),"--kv-heads",str(kv_heads),"--d-ff",str(d_ff),"--max-seq-len","256",
        "--batch-size","16","--epochs",str(epochs),"--tokenizer-vocab-size","2048",
        "--tokenizer-sample-bytes",str(tokenizer_sample_bytes),"--learning-rate","3e-4","--seed",str(seed),
        "--device","cpu","--require-provenance","--max-steps",str(max_steps)]
    # Mirror native-pretrain output to Actions while preserving its JSON report.
    proc=subprocess.run(command,capture_output=True,text=True,check=False)
    if proc.stdout:
        sys.stdout.write(proc.stdout); sys.stdout.flush()
    if proc.stderr:
        sys.stderr.write(proc.stderr); sys.stderr.flush()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode,command,output=proc.stdout,stderr=proc.stderr)
    # Keep machine-readable stdout separate from warnings/diagnostics on stderr.
    report_path.write_text(proc.stdout,encoding="utf-8")
    try:
        report=json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("native_pretrain stdout was not a standalone JSON report") from exc
    if len(report.get("history", [])) != epochs or report.get("completed_epochs") != epochs or report.get("stopped_at_max_steps"):
        raise RuntimeError("pilot did not complete every requested epoch with validation")
    docs=load_text_documents(out/"corpus.jsonl")
    _,val_docs=split_text_documents(docs,validation_fraction=.1,seed=seed)
    payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
    config=NativeTransformerConfig(**payload["model_config"]); model=build_model(config)
    restored=load_native_checkpoint(checkpoint,model,map_location="cpu")
    tokenizer=ByteBPETokenizer.from_metadata(restored.get("tokenizer_metadata") or {})
    model.eval(); rng=random.Random(seed); generated=[]
    for lang in ("zh","en"):
        candidates=[line.strip() for doc in val_docs if doc.language==lang
                    for line in doc.text.splitlines() if len(line.strip())>=32]
        if not candidates: raise RuntimeError(f"no held-out {lang} prompts")
        rng.shuffle(candidates)
        for prompt in candidates[:6]:
            prompt=prompt[:40]
            ids=torch.tensor([tokenizer.encode(prompt,add_bos=True)],dtype=torch.long)
            output=model.generate(ids,max_new_tokens=min(96,config.max_seq_len-ids.shape[1]),
                eos_token_id=tokenizer.EOS)
            generated.append({"language":lang,"prompt":prompt,
                "generated":tokenizer.decode(output[0,ids.shape[1]:].tolist()),
                "generated_token_ids":output[0,ids.shape[1]:].tolist(),"decoding":"greedy"})
            sample_output=model.generate(ids,max_new_tokens=min(96,config.max_seq_len-ids.shape[1]),
                eos_token_id=tokenizer.EOS,do_sample=True,temperature=0.8,top_k=40,
                generator=torch.Generator(device=ids.device).manual_seed(seed+len(generated)))
            generated.append({"language":lang,"prompt":prompt,
                "generated":tokenizer.decode(sample_output[0,ids.shape[1]:].tolist()),
                "generated_token_ids":sample_output[0,ids.shape[1]:].tolist(),
                "decoding":"seeded_top_k_temperature"})
    samples=out/"heldout-continuations.jsonl"
    with samples.open("w",encoding="utf-8",newline="\n") as f:
        for row in generated: f.write(json.dumps(row,ensure_ascii=False)+"\n")
    manifest=mark_manifest_training_complete(out/"manifest.json",report_path,checkpoint,samples,report)
    result={"run_classification":report["run_classification"],"model_config":report["model_config"],
        "parameter_count":report["parameter_count"],"global_step":report["global_step"],
        "history":report["history"],"heldout_samples":len(generated),
        "heldout_continuations":generated,
        "heldout_language_counts":{"zh":6,"en":6},"decoding_counts":{"greedy":12,"seeded_top_k_temperature":12},"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "corpus_manifest_sha256":hashlib.sha256((out/"manifest.json").read_bytes()).hexdigest()}
    (out/"pilot-summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--archive",required=True)
    p.add_argument("--output-dir",required=True); p.add_argument("--seed",type=int,default=17)
    p.add_argument("--max-train-trees",type=int,default=4096); p.add_argument("--max-validation-trees",type=int,default=1024)
    p.add_argument("--epochs",type=int,default=2); p.add_argument("--max-steps",type=int,default=8192)
    p.add_argument("--d-model",type=int,default=192); p.add_argument("--d-ff",type=int,default=528)
    p.add_argument("--heads",type=int,default=6); p.add_argument("--kv-heads",type=int,default=3)
    p.add_argument("--tokenizer-sample-bytes",type=int,default=4000000)
    a=p.parse_args(); train_and_evaluate(a.archive,a.output_dir,a.seed,a.max_train_trees,a.max_validation_trees,a.epochs,a.max_steps,a.d_model,a.d_ff,a.heads,a.kv_heads,a.tokenizer_sample_bytes)
if __name__=="__main__": main()
