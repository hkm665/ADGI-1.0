#!/usr/bin/env python3
"""Deterministic 8-intent, bilingual held-out dialogue probe from random init."""
import argparse, hashlib, itertools, json, random, unicodedata
from collections import defaultdict
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from adgi.dialogue_prompt import render_prompt
from adgi.native_dialogue_sft_data import DialogueExample, DialogueSFTDataset, collate_dialogue_sft
from adgi.native_training import NativeTrainingConfig, load_native_checkpoint, train_native_transformer
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer

# Six heads x five tails = 30 distinct phrasings per intent and language.
SPECS = {
"greeting": (["你好","嗨","哈喽","早上好","晚上好","嘿"],["","呀","！","，很高兴见到你","，在吗"],
             ["Hello","Hi","Hey","Good morning","Good evening","Greetings"],[""," there","!"," friend",", are you there?"],
             "你好！我在这里，随时可以帮你。","Hello! I'm here and ready to help."),
"name": (["你叫什么名字","你的名字是什么","我该怎么称呼你","可以告诉我你的名字吗","你是谁","请介绍一下你的名字"],["？","呢？","呀？","，请告诉我","，我想认识你"],
         ["What is your name","What's your name","How should I address you","Who are you","Tell me your name","Could you introduce yourself"],["?"," please."," exactly?"," if you don't mind."," — I'm curious."],
         "我叫 ADGI，是这个实验里的对话助手。","I'm ADGI, an AI assistant in this experiment."),
"capability": (["你能做什么","你会哪些事情","你有什么能力","你可以提供什么帮助","你擅长什么","你能帮我完成哪些任务"],["？","呢？","呀？","，简单介绍一下","，请举些例子"],
               ["What can you do","What are your abilities","How can you help me","What tasks can you handle","What are you good at","Describe your capabilities"],["?"," exactly?"," for me?"," in a few words."," with some examples."],
               "我可以回答问题、解释概念、翻译文本，并协助写作和编程。","I can answer questions, explain ideas, translate text, and help with writing and code."),
"thanks": (["谢谢","非常感谢你","多谢你的帮助","我很感激","太感谢了","谢谢你帮我"],["","！","，真的帮大忙了","，你真好","，辛苦了"],
           ["Thank you","Thanks a lot","I appreciate it","Many thanks","That was helpful, thanks","I'm grateful"],["","!"," so much."," for your help."," — I mean it."],
           "不客气，很高兴能帮到你。","You're welcome. I'm glad I could help."),
"goodbye": (["再见","我要走了","先聊到这里","回头见","我得下线了","今天就到这里吧"],["","！","，下次再聊","，拜拜","，祝你顺利"],
            ["Goodbye","I have to go","Let's stop here","See you later","I'm signing off","That's all for now"],["","!"," for now."," — talk later."," and take care."],
            "再见！祝你一切顺利，欢迎随时回来。","Goodbye! Take care, and feel free to return anytime."),
"status": (["你好吗","你今天怎么样","你现在状态如何","一切正常吗","你运行得怎么样","最近还好吗"],["？","呢？","呀？","，告诉我实情","，状态正常吗"],
           ["How are you","How are you today","Are you doing well","How is your status","Are you running normally","How are things"],["?"," these days?"," right now?"," — everything okay?"," at the moment?"],
           "我运行正常，随时可以开始帮助你。","I'm running normally and ready to help."),
"help": (["我需要帮助","你能帮帮我吗","我遇到一个问题","可以协助我吗","我不知道该怎么办","请帮我解决问题"],["","。","，可以吗","，我需要建议","，谢谢你"],
         ["I need some help","Can you help me","I have a problem","Could you assist me","I don't know what to do","Please help me solve this"],["","."," if you can."," — I need some advice."," please."],
         "当然可以。告诉我你需要什么帮助，我会尽力协助你。","Of course. Tell me what you need help with, and I'll do my best."),
"consciousness": (["你有意识吗","你有自己的感受吗","你会体验情绪吗","你真的理解自己吗","你有主观体验吗","你会感到开心或难过吗"],["？","呢？","吗？","，请诚实回答","，说说你的情况"],
                 ["Are you conscious","Do you have feelings","Can you experience emotions","Are you self-aware","Do you have subjective experiences","Can you feel happy or sad"],["?"," really?"," at all?"," — please be honest."," in any way?"],
                 "我没有意识或真实感受；我是一个根据输入生成文本的人工智能系统。","I don't have consciousness or feelings; I'm an AI system that generates text."),
}

def build_rows():
    train, val = [], []
    for intent, (zh_h,zh_t,en_h,en_t,zh_r,en_r) in SPECS.items():
        for lang, heads, tails, reply in (("zh",zh_h,zh_t,zh_r),("en",en_h,en_t,en_r)):
            variants=[h+t for h,t in itertools.product(heads,tails)]
            if len(variants)!=30 or len(set(variants))!=30: raise AssertionError((intent,lang,"expected 30 unique variants"))
            for i,prompt in enumerate(variants):
                row={"id":f"{intent}-{lang}-{i:02d}","tree_id":f"controlled-{intent}-{lang}-{i:02d}",
                     "language":lang,"intent":intent,"turns":[{"role":"user","content":prompt},{"role":"assistant","content":reply}]}
                (train if i<22 else val).append(row)
    train.sort(key=lambda x:x["id"]); val.sort(key=lambda x:x["id"])
    assert (len(train),len(val))==(352,128)
    assert not ({x["turns"][0]["content"] for x in train}&{x["turns"][0]["content"] for x in val})
    assert all(sum(x["language"]==l for x in train)==176 for l in ("zh","en"))
    assert all(sum(x["language"]==l for x in val)==64 for l in ("zh","en"))
    return train,val

def norm(s):
    return "".join(c.casefold() for c in s if not c.isspace() and not unicodedata.category(c).startswith("P"))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--output-dir",default="build/controlled-dialogue")
    p.add_argument("--seed",type=int,default=17); p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--batch-size",type=int,default=16); a=p.parse_args()
    torch.set_num_threads(2); random.seed(a.seed); torch.manual_seed(a.seed)
    root=Path(a.output_dir); root.mkdir(parents=True,exist_ok=True)
    train_rows,val_rows=build_rows()
    def dump(name,rows): (root/name).write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rows),encoding="utf-8")
    dump("train.jsonl",train_rows); dump("validation.jsonl",val_rows)
    def examples(rows):
        return [DialogueExample(x["id"],x["tree_id"],x["language"],(("user",x["turns"][0]["content"]),("assistant",x["turns"][1]["content"]))) for x in rows]
    train_ex,val_ex=examples(train_rows),examples(val_rows)
    tok=ByteBPETokenizer.train([t for ex in train_ex for _,t in ex.turns],vocab_size=4096)
    train_ds=DialogueSFTDataset(train_ex,tokenizer=tok,max_seq_len=128)
    val_ds=DialogueSFTDataset(val_ex,tokenizer=tok,max_seq_len=128)
    loader=DataLoader(train_ds,batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(a.seed),collate_fn=collate_dialogue_sft)
    val_loader=DataLoader(val_ds,batch_size=a.batch_size,shuffle=False,collate_fn=collate_dialogue_sft)
    cfg=NativeTransformerConfig(vocab_size=tok.vocab_size,d_model=192,n_layers=4,n_heads=6,n_kv_heads=3,d_ff=264,max_seq_len=128)
    model=build_model(cfg); ckpt=root/"controlled-dialogue.pt"
    meta={**tok.to_metadata(),"objective":"controlled-eight-intent-dialogue-probe","initialization":"random_from_scratch","seed":a.seed}
    training=train_native_transformer(model,loader,config=NativeTrainingConfig(epochs=a.epochs,learning_rate=1e-4,seed=a.seed),
        validation_batches=val_loader,checkpoint_path=ckpt,tokenizer_metadata=meta,device="cpu")
    restored=build_model(cfg); restore=load_native_checkpoint(ckpt,restored,map_location="cpu")
    tok=ByteBPETokenizer.from_metadata(restore["tokenizer_metadata"]); restored.eval()
    counts=defaultdict(lambda:{"n":0,"exact":0,"prefix":0}); lang_counts=defaultdict(lambda:{"n":0,"exact":0,"prefix":0})
    predictions=[]; exact=prefix=0
    with torch.no_grad():
        for row in val_rows:
            prompt=render_prompt([("user",row["turns"][0]["content"])])
            ids=torch.tensor([tok.encode(prompt,add_bos=True)],dtype=torch.long)
            out=restored.generate(ids,max_new_tokens=64,eos_token_id=tok.EOS)
            generated=tok.decode(out[0,ids.shape[1]:].tolist()).strip()
            expected=row["turns"][1]["content"]; gn,en=norm(generated),norm(expected)
            em=gn==en; pm=bool(gn) and (gn.startswith(en) or en.startswith(gn))
            exact+=int(em); prefix+=int(pm)
            for table,key in ((counts,row["intent"]),(lang_counts,row["language"])):
                table[key]["n"]+=1; table[key]["exact"]+=int(em); table[key]["prefix"]+=int(pm)
            predictions.append({"id":row["id"],"language":row["language"],"intent":row["intent"],
                                "prompt":row["turns"][0]["content"],"reference":expected,"generated":generated,
                                "exact_match":em,"prefix_match":pm})
    def finish(table):
        return {k:{**v,"exact_match_rate":v["exact"]/v["n"],"prefix_match_rate":v["prefix"]/v["n"]} for k,v in sorted(table.items())}
    dump("heldout-predictions.jsonl",predictions)
    report={"schema":"adgi-controlled-dialogue-probe-v1","scope":"narrow eight-intent closed-set probe; not open-domain qualification",
        "initialization":"random_from_scratch","seed":a.seed,"train_examples":len(train_rows),"validation_examples":len(val_rows),
        "train_windows":len(train_ds),"validation_windows":len(val_ds),"train_target_tokens":train_ds.target_token_count,
        "validation_target_tokens":val_ds.target_token_count,"parameter_count":sum(x.numel() for x in model.parameters()),
        "model_config":cfg.to_dict(),"tokenizer_vocab_size":tok.vocab_size,"epochs":a.epochs,"global_step":training["global_step"],
        "history":training["history"],"checkpoint_sha256":hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "checkpoint_restore_status":"restored","sample_count":len(val_rows),"exact_match_count":exact,
        "exact_match_rate":exact/len(val_rows),"prefix_match_count":prefix,"prefix_match_rate":prefix/len(val_rows),
        "by_intent":finish(counts),"by_language":finish(lang_counts)}
    (root/"probe-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("parameter_count","global_step","exact_match_count","exact_match_rate","prefix_match_rate","by_intent","by_language")},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
