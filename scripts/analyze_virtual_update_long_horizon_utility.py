"""Audit long-horizon skip-vs-apply utility using shared-prefix counterfactuals."""
from __future__ import annotations
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np

UPDATES=(254,255,256)

def collect_rows(payload, selected):
    rows=[]
    for item in payload["seeds"]:
        seed=int(item["seed"])
        if seed not in selected: continue
        if not item.get("within_run_no_skip_repeat_exact"): raise AssertionError(f"no-skip repeat mismatch: {seed}")
        if not item.get("candidate_prefix_pairs_match"): raise AssertionError(f"candidate prefix mismatch: {seed}")
        baseline=next((b for b in item["branches"] if "skipped_update" not in b),None)
        if baseline is None: raise ValueError(f"missing no-skip branch: {seed}")
        base=baseline["final_validation"]
        skips={int(b["skipped_update"]):b for b in item["branches"] if "skipped_update" in b}
        if set(skips)!=set(UPDATES): raise ValueError(f"seed {seed} must have exactly one skip branch per candidate update")
        steps=item["baseline_reference"]["steps"]
        if [int(s["update"]) for s in steps]!=list(UPDATES): raise ValueError(f"candidate update sequence mismatch: {seed}")
        for step in steps:
            u=int(step["update"])
            if step.get("skipped"): raise AssertionError(f"baseline unexpectedly skipped update {u}: {seed}")
            err=float(step["virtual_optimizer_step_max_abs_error"])
            if err>1e-7: raise AssertionError(f"virtual/live optimizer mismatch: {seed}/{u}: {err}")
            final=skips[u]["final_validation"]
            rows.append({"seed":seed,"update":u,"projection":float(step["virtual_first_order_predicted_validation_loss_delta"]),
                         "loss_effect":float(final["loss"])-float(base["loss"]),
                         "accuracy_effect":float(final["accuracy"])-float(base["accuracy"])})
    if len(rows)!=3*len(selected): raise ValueError("each selected seed must contain exactly three candidate updates")
    return rows

def design(rows):
    return np.asarray([[1.,r["projection"],float(r["update"]==255),float(r["update"]==256)] for r in rows],dtype=float)

def fit(rows,target):
    X=design(rows); y=np.asarray([r[target] for r in rows],dtype=float)
    coef,_,rank,_=np.linalg.lstsq(X,y,rcond=None)
    if rank!=4: raise ValueError("calibration design is rank deficient")
    means={str(u):float(np.mean([r[target] for r in rows if r["update"]==u])) for u in UPDATES}
    return coef,means

def metrics(actual,pred):
    residual=pred-actual
    return {"mae":float(np.mean(np.abs(residual))),"rmse":float(np.sqrt(np.mean(residual**2))),
            "sign_accuracy":float(np.mean((pred>0)==(actual>0))),
            "positive_predictions":int(np.sum(pred>0)),"positive_actuals":int(np.sum(actual>0))}

def evaluate(cal,hold,target):
    coef,means=fit(cal,target); y=np.asarray([r[target] for r in hold],dtype=float)
    pm=design(hold)@coef; pb=np.asarray([means[str(r["update"])] for r in hold])
    mm,mb=metrics(y,pm),metrics(y,pb); per={}
    for seed in sorted({int(r["seed"]) for r in hold}):
        ix=[i for i,r in enumerate(hold) if int(r["seed"])==seed]
        per[str(seed)]={"model":metrics(y[ix],pm[ix]),"position_baseline":metrics(y[ix],pb[ix])}
    return {"coefficients":[float(x) for x in coef],"update_position_means":means,"model":mm,"position_baseline":mb,
            "mae_gain_baseline_minus_model":mb["mae"]-mm["mae"],"rmse_gain_baseline_minus_model":mb["rmse"]-mm["rmse"],
            "per_seed":per,"seeds_model_better_mae":sum(v["model"]["mae"]<v["position_baseline"]["mae"] for v in per.values()),
            "seeds_model_better_rmse":sum(v["model"]["rmse"]<v["position_baseline"]["rmse"] for v in per.values())}

def blocks(rows):
    out=defaultdict(list)
    for r in rows: out[int(r["seed"])].append(r)
    return dict(out)

def resample(grouped,rng):
    ids=sorted(grouped); chosen=rng.choice(ids,size=len(ids),replace=True)
    return [dict(r) for sid in chosen for r in grouped[int(sid)]]

def bootstrap(cal,hold,n,seed):
    if n<1000: raise ValueError("use at least 1000 bootstrap resamples")
    cb,hb=blocks(cal),blocks(hold); rng=np.random.default_rng(seed)
    values={t:[] for t in ("loss_effect","accuracy_effect")}; invalid=0
    for _ in range(n):
        c=resample(cb,rng); h=resample(hb,rng)
        try:
            for t in values:
                result=evaluate(c,h,t)
                values[t].append((result["mae_gain_baseline_minus_model"],result["rmse_gain_baseline_minus_model"]))
        except ValueError as exc:
            if "rank deficient" not in str(exc): raise
            invalid+=1
    if n-invalid<.95*n: raise ValueError("more than 5% of bootstrap calibration samples were rank deficient")
    summary={}
    for target,pairs in values.items():
        a=np.asarray(pairs); summary[target]={}
        for name,col in (("mae_gain",0),("rmse_gain",1)):
            lo,med,hi=np.quantile(a[:,col],[.025,.5,.975])
            summary[target][name]={"ci95_percentile":[float(lo),float(hi)],"median_gain":float(med),
                                   "bootstrap_probability_gain_positive":float(np.mean(a[:,col]>0))}
    return {"method":"hierarchical paired bootstrap; resample calibration and holdout seeds as intact three-update blocks and refit each draw",
            "requested_resamples":n,"valid_resamples":n-invalid,"invalid_rank_resamples":invalid,"random_seed":seed,"metrics":summary}

def analyze(payload,calibration_seeds,holdout_seeds,n_resamples=10000,random_seed=20261226):
    cs,hs=set(calibration_seeds),set(holdout_seeds)
    if not cs or not hs or cs&hs: raise ValueError("calibration and holdout seeds must be nonempty and disjoint")
    present={int(x["seed"]) for x in payload["seeds"]}
    if not (cs|hs)<=present: raise ValueError("requested seed missing from artifact")
    cal,hold=collect_rows(payload,cs),collect_rows(payload,hs)
    return {"experiment":"virtual AdamW long-horizon skip-vs-apply utility audit","calibration_seeds":sorted(cs),
            "holdout_seeds":sorted(hs),"calibration_rows":len(cal),"holdout_rows":len(hold),
            "final_loss_skip_effect":evaluate(cal,hold,"loss_effect"),
            "final_accuracy_skip_effect":evaluate(cal,hold,"accuracy_effect"),
            "hierarchical_cluster_bootstrap":bootstrap(cal,hold,n_resamples,random_seed),
            "claim_boundary":f"Synthetic arithmetic task only. {len(cs)} calibration and {len(hs)} holdout seed clusters. One-update skip counterfactuals are followed by continued training; this does not validate a combined multi-update policy."}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--input",required=True); p.add_argument("--output",required=True)
    p.add_argument("--calibration-seeds",type=int,nargs="+",required=True); p.add_argument("--holdout-seeds",type=int,nargs="+",required=True)
    p.add_argument("--bootstrap-resamples",type=int,default=10000); p.add_argument("--bootstrap-seed",type=int,default=20261226)
    a=p.parse_args(argv); payload=json.loads(Path(a.input).read_text(encoding="utf-8"))
    result=analyze(payload,a.calibration_seeds,a.holdout_seeds,a.bootstrap_resamples,a.bootstrap_seed)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2,sort_keys=True)); return 0
if __name__=="__main__": raise SystemExit(main())
