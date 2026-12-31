#!/usr/bin/env python3
"""Validate ADGI technical-foundation seed corpus structure and split hygiene."""
import json, hashlib, argparse
from pathlib import Path
DEFAULT=Path(__file__).resolve().parents[1]/"knowledge/foundation/technical_foundations_seed_v1.json"
REQ={"id","domain","topic","title","concept","example","practice","source","split"}
def validate(path):
    d=json.loads(path.read_text(encoding="utf-8")); errors=[]
    lessons=d.get("lessons",[])
    if d.get("lesson_count")!=len(lessons): errors.append("lesson_count mismatch")
    ids=set(); fingerprints=set(); counts={"train":0,"validation":0,"holdout":0}
    for x in lessons:
        if REQ-set(x): errors.append(f"{x.get('id')}: missing required fields"); continue
        if x["id"] in ids: errors.append(f"duplicate id {x['id']}")
        ids.add(x["id"])
        if x["split"] not in counts: errors.append(f"invalid split {x['split']}")
        else: counts[x["split"]]+=1
        p=x["practice"]
        if not p.get("question") or not p.get("expected_answer"): errors.append(f"{x['id']}: missing practice target")
        if not x["source"].get("license"): errors.append(f"{x['id']}: missing license")
        fp=hashlib.sha256((x["domain"]+x["topic"]+x["example"]+p["question"]).encode()).hexdigest()
        if fp in fingerprints: errors.append(f"{x['id']}: duplicate sample")
        fingerprints.add(fp)
    if not counts["train"] or not counts["validation"] or not counts["holdout"]: errors.append("train/validation/holdout all required")
    if len(set(x["domain"] for x in lessons))<15: errors.append("domain coverage too narrow")
    return {"status":"passed" if not errors else "failed","lessons":len(lessons),"domains":len(set(x["domain"] for x in lessons)),"split_counts":counts,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"errors":errors,"scope":"Corpus structure only; not model training or competency evidence."}
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--corpus",type=Path,default=DEFAULT); a=p.parse_args()
    result=validate(a.corpus); print(json.dumps(result,ensure_ascii=False,indent=2)); raise SystemExit(result["status"]!="passed")
