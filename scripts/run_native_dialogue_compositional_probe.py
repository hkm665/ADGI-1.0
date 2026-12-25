#!/usr/bin/env python3
"""From-scratch two-hop fact-composition probe with entity-combination holdouts."""
import argparse, hashlib, itertools, json, random, unicodedata
from collections import Counter
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from adgi.dialogue_prompt import render_prompt
from adgi.native_dialogue_sft_data import DialogueExample, DialogueSFTDataset, collate_dialogue_sft
from adgi.native_training import NativeTrainingConfig, load_native_checkpoint, train_native_transformer
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer

PEOPLE=["Mira","Noah","Lena","Omar","Iris","Evan","Zoe","Kai"]
PROJECTS=["Orion","Nova","Atlas","Vega","Lumen","Cedar","Aster","Sol"]
CITIES_EN=["Lisbon","Oslo","Kyoto","Lima","Accra","Perth","Riga","Quito"]
CITIES_ZH=["里斯本","奥斯陆","京都","利马","阿克拉","珀斯","里加","基多"]
EN_TEMPLATES=[
"Scenario: {person} is assigned to project {project}. Project {project} currently uses the office in {city}. Question: Which city is the office for {person}'s project in?",
"Assignment: {person} works on {project}. The current office for {project} is {city}. Where is {person}'s project office?",
"Facts: {person} -> {project}; {project} -> {city}. What city should {person} go to?",
]
ZH_TEMPLATES=[
"情境：{person} 被分配到项目 {project}。项目 {project} 当前的办公地点在{city}。问题：{person} 所在项目的办公地点是哪里？",
"分配信息：{person} 参与 {project} 项目。{project} 项目目前在{city}办公。{person} 应该去哪个城市？",
"已知：{person} -> {project}；{project} -> {city}。请问 {person} 的项目位于哪个城市？",
]
EN_REFS=["The office for {person}'s project is in {city}.","{person}'s project is based in {city}."]
ZH_REFS=["{person} 所在项目的办公地点是{city}。","{person} 的项目设在{city}。"]

def is_heldout(si,gi,ci): return (si*17+gi*13+ci*7)%5==0

def build_rows():
    base_train=[]; base_test=[]
    for si,gi,ci in itertools.product(range(8),repeat=3):
        r={"triple":[si,gi,ci],"person":PEOPLE[si],"project":PROJECTS[gi],
           "city_en":CITIES_EN[ci],"city_zh":CITIES_ZH[ci]}
        (base_test if is_heldout(si,gi,ci) else base_train).append(r)
    seen_pp={(r["person"],r["project"]) for r in base_train}
    seen_pc={(r["project"],r["city_en"]) for r in base_train}
    assert all((r["person"],r["project"]) in seen_pp and (r["project"],r["city_en"]) in seen_pc for r in base_test)
    def expand(rows,split):
        out=[]
        for r in rows:
            si,gi,ci=r["triple"]
            for lang,templates,refs,city in (("en",EN_TEMPLATES,EN_REFS,r["city_en"]),("zh",ZH_TEMPLATES,ZH_REFS,r["city_zh"])):
                for ti,tpl in enumerate(templates):
                    prompt=tpl.format(person=r["person"],project=r["project"],city=city)
                    ref=refs[(si+gi+ci+ti)%2].format(person=r["person"],project=r["project"],city=city)
                    out.append({"id":f"{lang}-{si}-{gi}-{ci}-{ti}","tree_id":f"composition-{lang}-{si}-{gi}-{ci}-{ti}",
                      "language":lang,"person":r["person"],"project":r["project"],"city":city,
                      "city_en":r["city_en"],"city_zh":r["city_zh"],"triple":r["triple"],"split":split,
                      "turns":[{"role":"user","content":prompt},{"role":"assistant","content":ref}],
                      "references":[x.format(person=r["person"],project=r["project"],city=city) for x in refs]})
        return out
    train=expand(base_train,"train"); test=expand(base_test,"heldout")
    assert len(base_train)+len(base_test)==512
    assert len({r["id"] for r in train})==len(train) and len({r["id"] for r in test})==len(test)
    train_text=" ".join(t["content"] for r in train for t in r["turns"])
    assert all(x in train_text for x in PEOPLE+PROJECTS+CITIES_EN+CITIES_ZH)
    return train,test,base_train,base_test

def make_examples(rows):
    return [DialogueExample(r["id"],r["tree_id"],r["language"],tuple((t["role"],t["content"]) for t in r["turns"])) for r in rows]

def norm(s):
    return "".join(c.casefold() for c in s if not c.isspace() and not unicodedata.category(c).startswith("P"))

def city_in(text,lang):
    hits=[x for x in (CITIES_EN if lang=="en" else CITIES_ZH) if x.casefold() in text.casefold()]
    return hits[0] if len(hits)==1 else None

def grams(s):
    s=norm(s); return {s[i:i+3] for i in range(max(0,len(s)-2))}

def nearest(prompt,lang,train):
    q=grams(prompt); best=None; score=-1
    for r in train:
        if r["language"]!=lang: continue
        g=grams(r["turns"][0]["content"]); v=len(q&g)/max(1,len(q|g))
        if v>score: best,score=r,v
    return best["turns"][1]["content"],score

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",default="build/compositional-dialogue")
    p.add_argument("--seed",type=int,default=23); p.add_argument("--epochs",type=int,default=18)
    p.add_argument("--batch-size",type=int,default=32); a=p.parse_args()
    torch.set_num_threads(2); random.seed(a.seed); torch.manual_seed(a.seed)
    root=Path(a.output_dir); root.mkdir(parents=True,exist_ok=True)
    train,test,base_train,base_test=build_rows()
    def dump(name,rows):
        (root/name).write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rows),encoding="utf-8")
    dump("train.jsonl",train); dump("heldout.jsonl",test)
    tr_ex,te_ex=make_examples(train),make_examples(test)
    tok=ByteBPETokenizer.train([s for ex in tr_ex for _,s in ex.turns],vocab_size=2048)
    tr_ds=DialogueSFTDataset(tr_ex,tokenizer=tok,max_seq_len=160)
    te_ds=DialogueSFTDataset(te_ex,tokenizer=tok,max_seq_len=160)
    tr_loader=DataLoader(tr_ds,batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(a.seed),collate_fn=collate_dialogue_sft)
    te_loader=DataLoader(te_ds,batch_size=a.batch_size,shuffle=False,collate_fn=collate_dialogue_sft)
    cfg=NativeTransformerConfig(vocab_size=tok.vocab_size,d_model=192,n_layers=4,n_heads=6,n_kv_heads=3,d_ff=264,max_seq_len=160)
    model=build_model(cfg); ckpt=root/"compositional-dialogue.pt"
    meta={**tok.to_metadata(),"objective":"two_hop_fact_composition","initialization":"random_from_scratch","seed":a.seed}
    history=train_native_transformer(model,tr_loader,config=NativeTrainingConfig(epochs=a.epochs,learning_rate=2e-4,seed=a.seed),
      validation_batches=te_loader,checkpoint_path=ckpt,tokenizer_metadata=meta,device="cpu")
    restored=build_model(cfg); state=load_native_checkpoint(ckpt,restored,map_location="cpu")
    tok=ByteBPETokenizer.from_metadata(state["tokenizer_metadata"]); restored.eval()
    preds=[]; cfs=[]; lang=Counter(); exact=slot=nn=0
    with torch.no_grad():
      for r in test:
        prompt=r["turns"][0]["content"]
        ids=torch.tensor([tok.encode(render_prompt([("user",prompt)]),add_bos=True)])
        out=restored.generate(ids,max_new_tokens=40,eos_token_id=tok.EOS)
        gen=tok.decode(out[0,ids.shape[1]:].tolist()).strip()
        pc=city_in(gen,r["language"]); ok=pc==r["city"]
        exact_ok=norm(gen) in {norm(x) for x in r["references"]}
        nn_text,nn_sim=nearest(prompt,r["language"],train); nn_city=city_in(nn_text,r["language"])
        slot+=int(ok); exact+=int(exact_ok); nn+=int(nn_city==r["city"])
        lang[r["language"]+"_n"]+=1; lang[r["language"]+"_ok"]+=int(ok)
        preds.append({"id":r["id"],"language":r["language"],"person":r["person"],"project":r["project"],
          "expected_city":r["city"],"prompt":prompt,"generated":gen,"predicted_city":pc,"slot_correct":ok,
          "accepted_reference_exact":exact_ok,"nearest_neighbor_city":nn_city,"nearest_neighbor_correct":nn_city==r["city"],
          "nearest_neighbor_similarity":nn_sim,"references":r["references"]})
        cities=CITIES_EN if r["language"]=="en" else CITIES_ZH
        swapped=cities[(cities.index(r["city"])+1)%len(cities)]
        swapped_prompt=prompt.replace(r["city"],swapped)
        ids2=torch.tensor([tok.encode(render_prompt([("user",swapped_prompt)]),add_bos=True)])
        out2=restored.generate(ids2,max_new_tokens=40,eos_token_id=tok.EOS)
        gen2=tok.decode(out2[0,ids2.shape[1]:].tolist()).strip(); pc2=city_in(gen2,r["language"])
        cfs.append({"id":r["id"],"original_city":r["city"],"swapped_city":swapped,
          "original_prediction":pc,"counterfactual_generated":gen2,"counterfactual_prediction":pc2,
          "followed_intervention":pc2==swapped})
    dump("heldout-predictions.jsonl",preds); dump("counterfactual-predictions.jsonl",cfs)
    report={"schema":"adgi-two-hop-composition-probe-v1",
      "scope":"synthetic grounded two-hop relation composition; not open-domain dialogue qualification",
      "initialization":"random_from_scratch","seed":a.seed,
      "base_triples":{"train":len(base_train),"heldout":len(base_test)},
      "examples":{"train":len(train),"heldout":len(test)},
      "split_contract":{"unit":"full person-project-city triple","heldout_atomic_edges_seen_in_train":True,
        "heldout_entity_values_seen_in_train":True,"heldout_triple_overlap":0},
      "train_windows":len(tr_ds),"heldout_windows":len(te_ds),
      "train_target_tokens":tr_ds.target_token_count,"heldout_target_tokens":te_ds.target_token_count,
      "tokenizer_vocab_size":tok.vocab_size,"parameter_count":sum(x.numel() for x in model.parameters()),
      "model_config":cfg.to_dict(),"epochs":a.epochs,"global_step":history["global_step"],
      "history":history["history"],"checkpoint_sha256":hashlib.sha256(ckpt.read_bytes()).hexdigest(),
      "checkpoint_restore_status":"restored","heldout_slot_accuracy":slot/len(test),
      "heldout_exact_reference_rate":exact/len(test),"nearest_neighbor_slot_accuracy":nn/len(test),
      "rule_oracle_slot_accuracy":1.0,
      "by_language":{"en":{"n":lang["en_n"],"slot_accuracy":lang["en_ok"]/lang["en_n"]},
        "zh":{"n":lang["zh_n"],"slot_accuracy":lang["zh_ok"]/lang["zh_n"]}},
      "counterfactual_count":len(cfs),
      "counterfactual_follow_rate":sum(x["followed_intervention"] for x in cfs)/len(cfs),
      "semantic_quality_status":"NOT_EVALUATED"}
    (root/"probe-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("parameter_count","global_step","train_target_tokens","heldout_target_tokens",
      "heldout_slot_accuracy","heldout_exact_reference_rate","nearest_neighbor_slot_accuracy","rule_oracle_slot_accuracy",
      "by_language","counterfactual_follow_rate")},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
