"""Pooled, batch-stratified audit of two frozen delayed-rollback replications."""
from __future__ import annotations
import argparse, hashlib, json, math, random
from pathlib import Path

BATCHES = {"batch_1": set(range(20261281, 20261297)), "batch_2": set(range(20261297, 20261313))}

def canonical_sha(payload):
    raw=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()

def load_batch(root, expected, label):
    matches=[]
    for path in root.rglob("*.json"):
        try: payload=json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError,json.JSONDecodeError): continue
        records=payload.get("seeds")
        if isinstance(records,list) and {int(x["seed"]) for x in records}==expected:
            matches.append((path,payload))
    if len(matches)!=1: raise ValueError(f"{label}: expected exactly one raw JSON for {sorted(expected)}, found {len(matches)}")
    raw_path,payload=matches[0]
    by_seed={}
    for item in payload["seeds"]:
        sid=int(item["seed"])
        observed=float(item["delayed_rollback"]["observed_update_255_validation_loss_delta"])
        loss=float(item["final_loss_delta_rollback_minus_keep"])
        acc=float(item["final_accuracy_delta_rollback_minus_keep"])
        if sid in by_seed or not all(math.isfinite(v) for v in (observed,loss,acc)): raise ValueError(f"{label}: duplicate/non-finite seed {sid}")
        trigger=observed>0.0
        by_seed[sid]={"seed":sid,"triggered":trigger,"loss":loss if trigger else 0.0,"accuracy":acc if trigger else 0.0,"always_loss":loss,"always_accuracy":acc}
    audits=[]
    for path in root.rglob("*.json"):
        if path==raw_path: continue
        try: item=json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError,json.JSONDecodeError): continue
        if item.get("audit")=="independent_seed_level_paired_bootstrap": audits.append(item)
    if len(audits)!=1 or audits[0].get("input_sha256_canonical_json")!=canonical_sha(payload):
        raise ValueError(f"{label}: missing, duplicate, or mismatched independent audit digest")
    return [by_seed[s] for s in sorted(expected)], {
        "raw_file":raw_path.name,"raw_sha256_canonical_json":canonical_sha(payload),
        "independent_audit_digest_match":True,"seed_count":len(by_seed),
        "triggered_seed_count":sum(x["triggered"] for x in by_seed.values()),
        "rollback_exact_all":payload.get("rollback_exact_all"),
        "same_update_256_batch_all":payload.get("same_update_256_batch_all")}

def mean(rows,key): return sum(x[key] for x in rows)/len(rows)

def summarize(rows,draws,rng):
    n=len(rows); bl=[]; ba=[]
    for _ in range(draws):
        sample=[rows[rng.randrange(n)] for _ in range(n)]
        bl.append(mean(sample,"loss")); ba.append(mean(sample,"accuracy"))
    bl.sort(); ba.sort(); lo=int(.025*(draws-1)); hi=int(.975*(draws-1))
    return {"seed_count":n,"triggered_seed_count":sum(x["triggered"] for x in rows),
      "mean_selective_minus_keep_loss":mean(rows,"loss"),"mean_selective_minus_keep_accuracy":mean(rows,"accuracy"),
      "loss_delta_bootstrap_95_ci":[bl[lo],bl[hi]],"accuracy_delta_bootstrap_95_ci":[ba[lo],ba[hi]],
      "probability_selective_improves_loss":sum(x<0 for x in bl)/draws,
      "probability_selective_improves_accuracy":sum(x>0 for x in ba)/draws,
      "mean_always_rollback_minus_keep_loss":mean(rows,"always_loss"),
      "mean_always_rollback_minus_keep_accuracy":mean(rows,"always_accuracy")}

def analyze(batch1,batch2,draws=10000):
    rng=random.Random(20261222)
    s1=summarize(batch1,draws,rng); s2=summarize(batch2,draws,rng)
    pl=[]; pa=[]
    for _ in range(draws):
        a=[batch1[rng.randrange(len(batch1))] for _ in range(len(batch1))]
        b=[batch2[rng.randrange(len(batch2))] for _ in range(len(batch2))]
        pl.append((mean(a,"loss")+mean(b,"loss"))/2)
        pa.append((mean(a,"accuracy")+mean(b,"accuracy"))/2)
    pl.sort(); pa.sort(); lo=int(.025*(draws-1)); hi=int(.975*(draws-1))
    return {"analysis":"two_batch_stratified_seed_bootstrap","threshold":0.0,"bootstrap_resamples":draws,
      "seed_ids_exact":sorted(x["seed"] for x in batch1+batch2)==sorted(BATCHES["batch_1"]|BATCHES["batch_2"]),
      "total_seed_count":len(batch1)+len(batch2),"batch_1":s1,"batch_2":s2,
      "pooled_equal_batch_weight":{"mean_selective_minus_keep_loss":(mean(batch1,"loss")+mean(batch2,"loss"))/2,
       "mean_selective_minus_keep_accuracy":(mean(batch1,"accuracy")+mean(batch2,"accuracy"))/2,
       "loss_delta_bootstrap_95_ci":[pl[lo],pl[hi]],"accuracy_delta_bootstrap_95_ci":[pa[lo],pa[hi]],
       "probability_selective_improves_loss":sum(x<0 for x in pl)/draws,
       "probability_selective_improves_accuracy":sum(x>0 for x in pa)/draws},
      "claim_boundary":"Two fixed independent 16-seed batches on a synthetic arithmetic task; not a general language-model or production rollback policy."}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--batch-1-dir",required=True); p.add_argument("--batch-2-dir",required=True); p.add_argument("--output",required=True); p.add_argument("--resamples",type=int,default=10000); a=p.parse_args()
    if a.resamples<1000: raise ValueError("at least 1000 bootstrap resamples are required")
    r1,m1=load_batch(Path(a.batch_1_dir),BATCHES["batch_1"],"batch_1")
    r2,m2=load_batch(Path(a.batch_2_dir),BATCHES["batch_2"],"batch_2")
    out=analyze(r1,r2,a.resamples); out["batch_inputs"]={"batch_1":m1,"batch_2":m2}
    path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(out,indent=2,sort_keys=True))
if __name__=="__main__": main()
