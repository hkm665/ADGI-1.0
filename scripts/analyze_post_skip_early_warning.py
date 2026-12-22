"""Test whether post-skip validation response predicts the final skip effect."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

def extract_rows(payload, selected):
    rows=[]
    for item in payload["seeds"]:
        seed=int(item["seed"])
        if seed not in selected: continue
        if not item.get("within_run_no_skip_repeat_exact"):
            raise AssertionError(f"no-skip repeat mismatch: {seed}")
        if not item.get("candidate_prefix_pairs_match"):
            raise AssertionError(f"candidate prefix mismatch: {seed}")
        baseline=next((b for b in item["branches"] if "skipped_update" not in b),None)
        skipped=next((b for b in item["branches"] if int(b.get("skipped_update",-1))==254),None)
        if baseline is None or skipped is None:
            raise ValueError(f"missing no-skip or skip-254 branch: {seed}")
        base_step=next((x for x in baseline["steps"] if int(x["update"])==255),None)
        skip_step=next((x for x in skipped["steps"] if int(x["update"])==255),None)
        if base_step is None or skip_step is None:
            raise ValueError(f"missing update-255 observation: {seed}")
        if base_step.get("skipped") or skip_step.get("skipped"):
            raise AssertionError(f"update 255 must be applied in both branches: {seed}")
        early=float(skip_step["validation_after"]["loss"])-float(base_step["validation_after"]["loss"])
        final=float(skipped["final_validation"]["loss"])-float(baseline["final_validation"]["loss"])
        accuracy=float(skipped["final_validation"]["accuracy"])-float(baseline["final_validation"]["accuracy"])
        rows.append({"seed":seed,"early_validation_loss_delta_after_255":early,
                     "final_validation_loss_delta":final,"final_validation_accuracy_delta":accuracy})
    if len(rows)!=len(selected):
        raise ValueError("each selected seed must contribute exactly one row")
    return rows

def metrics(actual,pred):
    residual=np.asarray(pred)-np.asarray(actual)
    return {"mae":float(np.mean(np.abs(residual))),
            "rmse":float(np.sqrt(np.mean(residual**2))),
            "sign_accuracy":float(np.mean((np.asarray(pred)>0)==(np.asarray(actual)>0)))}

def fit_predict(train,test):
    x=np.asarray([r["early_validation_loss_delta_after_255"] for r in train],dtype=float)
    y=np.asarray([r["final_validation_loss_delta"] for r in train],dtype=float)
    if len(x)<3 or float(np.std(x))<1e-12:
        raise ValueError("rank-deficient early-warning calibration sample")
    xm=float(x.mean()); xs=float(x.std())
    z=(x-xm)/xs
    X=np.column_stack([np.ones(len(z)),z])
    beta=np.linalg.lstsq(X,y,rcond=None)[0]
    xt=(np.asarray([r["early_validation_loss_delta_after_255"] for r in test])-xm)/xs
    return np.column_stack([np.ones(len(xt)),xt])@beta, float(beta[0]), float(beta[1]/xs)

def evaluate(cal,hold):
    pred,intercept,slope=fit_predict(cal,hold)
    actual=np.asarray([r["final_validation_loss_delta"] for r in hold],dtype=float)
    baseline=np.full(len(hold),np.mean([r["final_validation_loss_delta"] for r in cal]))
    per_seed={}
    for i,r in enumerate(hold):
        per_seed[str(r["seed"])]={"model_absolute_error":float(abs(pred[i]-actual[i])),
                                  "baseline_absolute_error":float(abs(baseline[i]-actual[i])),
                                  "model_squared_error":float((pred[i]-actual[i])**2),
                                  "baseline_squared_error":float((baseline[i]-actual[i])**2)}
    return {"intercept":intercept,"slope":slope,"model":metrics(actual,pred),
            "calibration_mean_baseline":metrics(actual,baseline),
            "mae_gain_baseline_minus_model":float(np.mean(np.abs(actual-baseline))-np.mean(np.abs(actual-pred))),
            "rmse_gain_baseline_minus_model":float(np.sqrt(np.mean((actual-baseline)**2))-np.sqrt(np.mean((actual-pred)**2))),
            "holdout_seeds_model_better_mae":sum(v["model_absolute_error"]<v["baseline_absolute_error"] for v in per_seed.values()),
            "holdout_seeds_model_better_rmse":sum(v["model_squared_error"]<v["baseline_squared_error"] for v in per_seed.values()),
            "per_seed":per_seed}

def resample(rows,rng):
    indices=rng.integers(0,len(rows),size=len(rows))
    return [dict(rows[int(i)]) for i in indices]

def bootstrap(cal,hold,n,seed):
    if n<1000: raise ValueError("use at least 1000 bootstrap resamples")
    rng=np.random.default_rng(seed); gains=[]; invalid=0
    for _ in range(n):
        c=resample(cal,rng); h=resample(hold,rng)
        try:
            result=evaluate(c,h)
            gains.append((result["mae_gain_baseline_minus_model"],result["rmse_gain_baseline_minus_model"]))
        except ValueError as exc:
            if "rank-deficient" not in str(exc): raise
            invalid+=1
    if n-invalid<.95*n:
        raise ValueError("more than 5% of bootstrap calibration samples were rank deficient")
    a=np.asarray(gains,dtype=float); summary={}
    for name,col in (("mae_gain",0),("rmse_gain",1)):
        lo,med,hi=np.quantile(a[:,col],[.025,.5,.975])
        summary[name]={"median_gain":float(med),"ci95_percentile":[float(lo),float(hi)],
                       "bootstrap_probability_gain_positive":float(np.mean(a[:,col]>0))}
    return {"method":"paired hierarchical bootstrap over independent calibration and holdout seed clusters",
            "requested_resamples":n,"valid_resamples":n-invalid,"invalid_rank_resamples":invalid,
            "random_seed":seed,"metrics":summary}

def analyze(payload,calibration_seeds,holdout_seeds,n_resamples=10000,random_seed=20261227):
    cs,hs=set(calibration_seeds),set(holdout_seeds)
    if not cs or not hs or cs&hs:
        raise ValueError("calibration and holdout seed sets must be nonempty and disjoint")
    present={int(x["seed"]) for x in payload["seeds"]}
    if not (cs|hs)<=present:
        raise ValueError("requested seed missing from artifact")
    cal=extract_rows(payload,cs); hold=extract_rows(payload,hs)
    return {"experiment":"post-skip one-step validation early-warning audit",
            "calibration_seeds":sorted(cs),"holdout_seeds":sorted(hs),
            "calibration_rows":len(cal),"holdout_rows":len(hold),
            "prediction_target":"final validation loss change after skipping update 254 and continuing through update 256",
            "predictor":"validation loss difference between skip-254 and no-skip branches after update 255",
            "holdout":evaluate(cal,hold),
            "hierarchical_cluster_bootstrap":bootstrap(cal,hold,n_resamples,random_seed),
            "mean_final_accuracy_effect":float(np.mean([r["final_validation_accuracy_delta"] for r in hold])),
            "claim_boundary":"Synthetic arithmetic task only. This is a one-step-delayed post-intervention signal, not a pre-update decision feature. It does not test actual rollback or a combined multi-update policy."}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--input",required=True); p.add_argument("--output",required=True)
    p.add_argument("--calibration-seeds",type=int,nargs="+",required=True); p.add_argument("--holdout-seeds",type=int,nargs="+",required=True)
    p.add_argument("--bootstrap-resamples",type=int,default=10000); p.add_argument("--bootstrap-seed",type=int,default=20261227)
    a=p.parse_args(argv); payload=json.loads(Path(a.input).read_text(encoding="utf-8"))
    result=analyze(payload,a.calibration_seeds,a.holdout_seeds,a.bootstrap_resamples,a.bootstrap_seed)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\\n",encoding="utf-8")
    print(json.dumps(result,indent=2,sort_keys=True)); return 0
if __name__=="__main__": raise SystemExit(main())
