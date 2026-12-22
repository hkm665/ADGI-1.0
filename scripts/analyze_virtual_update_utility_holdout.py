"""Independent-seed confirmation for virtual AdamW update-utility estimates."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

def rankdata(values):
    values=np.asarray(values,dtype=float); order=np.argsort(values,kind="mergesort")
    ranks=np.empty(len(values),dtype=float); i=0
    while i<len(order):
        j=i+1
        while j<len(order) and values[order[j]]==values[order[i]]: j+=1
        ranks[order[i:j]]=(i+1+j)/2.0; i=j
    return ranks

def correlation(x,y,rank=False):
    a=np.asarray(x,dtype=float); b=np.asarray(y,dtype=float)
    if rank: a,b=rankdata(a),rankdata(b)
    if len(a)<2 or np.std(a)==0 or np.std(b)==0: return None
    return float(np.corrcoef(a,b)[0,1])

def collect_rows(payload, selected):
    rows=[]
    for item in payload["seeds"]:
        seed=int(item["seed"])
        if seed not in selected: continue
        if not item["within_run_no_skip_repeat_exact"]: raise AssertionError(f"no-skip repeat mismatch: {seed}")
        if not item["candidate_prefix_pairs_match"]: raise AssertionError(f"prefix mismatch: {seed}")
        for step in item["baseline_reference"]["steps"]:
            if step["skipped"]: raise AssertionError("baseline unexpectedly skipped")
            err=float(step["virtual_optimizer_step_max_abs_error"])
            if err>1e-7: raise AssertionError(f"virtual/live optimizer mismatch: {err}")
            rows.append({"seed":seed,"update":int(step["update"]),
                "virtual_projection":float(step["virtual_first_order_predicted_validation_loss_delta"]),
                "actual_loss_delta":float(step["validation_after"]["loss"])-float(step["validation_before"]["loss"])})
    return rows

def design_matrix(rows):
    # Update fixed effects ensure the virtual signal is not merely update-position identity.
    return np.asarray([[1.0,r["virtual_projection"],float(r["update"]==255),float(r["update"]==256)] for r in rows])

def fit_calibrator(rows):
    if not rows: raise ValueError("empty calibration set")
    x=design_matrix(rows); y=np.asarray([r["actual_loss_delta"] for r in rows])
    coef,_,rank,singular=np.linalg.lstsq(x,y,rcond=None)
    means={str(u):float(np.mean([r["actual_loss_delta"] for r in rows if r["update"]==u])) for u in (254,255,256)}
    if set(means)!={"254","255","256"}: raise ValueError("calibration must include all update positions")
    return {"coefficients":[float(v) for v in coef],"update_means":means,"design_rank":int(rank),
            "singular_values":[float(v) for v in singular]}

def predict(rows,model):
    coef=np.asarray(model["coefficients"])
    return design_matrix(rows)@coef, np.asarray([model["update_means"][str(r["update"])] for r in rows])

def error_metrics(actual,predicted):
    residual=predicted-actual
    return {"mae":float(np.mean(np.abs(residual))),"rmse":float(np.sqrt(np.mean(residual**2))),
            "mean_error":float(np.mean(residual))}

def analyze(payload,calibration_seeds,holdout_seeds):
    cal,hold=set(calibration_seeds),set(holdout_seeds)
    if not cal or not hold or cal&hold: raise ValueError("calibration and holdout seeds must be nonempty and disjoint")
    present={int(x["seed"]) for x in payload["seeds"]}
    if not (cal|hold)<=present: raise ValueError("requested seed missing from artifact")
    cr,hr=collect_rows(payload,cal),collect_rows(payload,hold)
    if len(cr)!=3*len(cal) or len(hr)!=3*len(hold): raise ValueError("expected three candidate updates per seed")
    model=fit_calibrator(cr); mp,bp=predict(hr,model)
    actual=np.asarray([r["actual_loss_delta"] for r in hr])
    mm,bm=error_metrics(actual,mp),error_metrics(actual,bp)
    by_update={}
    for u in (254,255,256):
        group=[r for r in hr if r["update"]==u]
        xx=[r["virtual_projection"] for r in group]; yy=[r["actual_loss_delta"] for r in group]
        by_update[str(u)]={"n_independent_seeds":len(group),
            "spearman":correlation(xx,yy,True),"pearson":correlation(xx,yy),
            "mean_virtual_projection":float(np.mean(xx)),"mean_actual_loss_delta":float(np.mean(yy)),
            "actual_loss_improvements":int(sum(v<0 for v in yy))}
    relevant=[x for x in payload["seeds"] if int(x["seed"]) in cal|hold]
    maxerr=max(float(st["virtual_optimizer_step_max_abs_error"]) for x in relevant for st in x["baseline_reference"]["steps"])
    return {"experiment":"virtual AdamW update utility independent-seed holdout confirmation",
        "calibration_seeds":sorted(cal),"holdout_seeds":sorted(hold),"calibration_rows":len(cr),"holdout_rows":len(hr),
        "calibrator":model,"holdout":{"virtual_projection_calibrator":mm,"update_position_mean_baseline":bm,
        "mae_improvement_over_baseline":bm["mae"]-mm["mae"],"rmse_improvement_over_baseline":bm["rmse"]-mm["rmse"],
        "beats_baseline_on_both_metrics":mm["mae"]<bm["mae"] and mm["rmse"]<bm["rmse"],
        "pooled_virtual_projection_spearman":correlation([r["virtual_projection"] for r in hr],actual,True),
        "by_update":by_update},
        "reproducibility":{"all_no_skip_repeats_exact":all(x["within_run_no_skip_repeat_exact"] for x in relevant),
        "all_candidate_prefix_pairs_match":all(x["candidate_prefix_pairs_match"] for x in relevant),
        "max_virtual_optimizer_step_abs_error":maxerr},
        "claim_boundary":"Synthetic arithmetic task only. Calibration seeds 20261241-48; disjoint holdout seeds 20261249-56. This is not an automatic update-selection policy."}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--input",required=True); p.add_argument("--output",required=True)
    p.add_argument("--calibration-seeds",type=int,nargs="+",required=True); p.add_argument("--holdout-seeds",type=int,nargs="+",required=True)
    a=p.parse_args(argv); payload=json.loads(Path(a.input).read_text(encoding="utf-8"))
    result=analyze(payload,a.calibration_seeds,a.holdout_seeds); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8"); print(json.dumps(result,indent=2,sort_keys=True))
    return 0
if __name__=="__main__": raise SystemExit(main())
