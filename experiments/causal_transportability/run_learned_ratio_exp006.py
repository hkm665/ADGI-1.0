"""ADGI-CT-EXP-006: learned density-ratio error and full-pipeline uncertainty."""
from __future__ import annotations
import argparse, hashlib, json, math, platform, sys
from pathlib import Path
import numpy as np

FOLDS=5
BOOTSTRAPS=40
SCENARIOS={
 "moderate_shift":{"source_beta":[2,2],"target_beta":[4,2],"n_source":1800,"n_target":1800},
 "severe_shift":{"source_beta":[2,5],"target_beta":[5,2],"n_source":1800,"n_target":1800},
 "severe_shift_small_source":{"source_beta":[2,5],"target_beta":[5,2],"n_source":600,"n_target":2200},
}

def _features(x, degree):
    x=np.asarray(x,dtype=float).reshape(-1)
    return np.column_stack([x**k for k in range(degree+1)])

def _ratio_features(x, model):
    x=np.clip(np.asarray(x,dtype=float).reshape(-1),1e-8,1-1e-8)
    if model=="exact_beta":
        # The log density ratio between two Beta densities is linear in log(x), log(1-x).
        return np.column_stack([np.ones(len(x)),np.log(x),np.log1p(-x)])
    if model=="misspecified_linear":
        return np.column_stack([np.ones(len(x)),x])
    raise ValueError("unknown ratio model")

def _logistic_fit(z,y):
    beta=np.zeros(z.shape[1])
    penalty=np.eye(z.shape[1])*1e-4; penalty[0,0]=0
    for _ in range(60):
        eta=np.clip(z@beta,-25,25); p=1/(1+np.exp(-eta))
        w=np.maximum(p*(1-p),1e-8)
        h=z.T@(w[:,None]*z)+penalty
        g=z.T@(y-p)-penalty@beta
        step=np.linalg.solve(h,g)
        beta=beta+step
        if np.max(np.abs(step))<1e-8: break
    return beta

def _group_fold_assignments(n,rng,groups=None):
    if groups is None:
        groups=np.arange(n)
    _,inverse=np.unique(np.asarray(groups),return_inverse=True)
    unique_count=int(inverse.max())+1
    order=rng.permutation(unique_count)
    group_fold=np.empty(unique_count,dtype=int)
    group_fold[order]=np.arange(unique_count)%FOLDS
    return group_fold[inverse]

def _ratio_fit(xs,xt,model,crossfit,rng,source_groups=None,target_groups=None):
    ns,nt=len(xs),len(xt)
    x=np.concatenate([xs,xt]); domain=np.concatenate([np.zeros(ns),np.ones(nt)])
    z=_ratio_features(x,model)
    if not crossfit:
        p=1/(1+np.exp(-np.clip(z@_logistic_fit(z,domain),-25,25)))
    else:
        fold=np.concatenate([
            _group_fold_assignments(ns,rng,source_groups),
            _group_fold_assignments(nt,rng,target_groups)
        ])
        p=np.empty(len(x))
        for f in range(FOLDS):
            tr=fold!=f; te=~tr
            b=_logistic_fit(z[tr],domain[tr])
            p[te]=1/(1+np.exp(-np.clip(z[te]@b,-25,25)))
    p=np.clip(p,1e-5,1-1e-5)
    # P(domain=target | X) odds, corrected for sample-prior ratio.
    w=(p[:ns]/(1-p[:ns]))*(ns/nt)
    return w

def _outcome_fit(x,a,y,degree):
    z=_features(x,degree); out=[]
    for arm in (0,1):
        m=a==arm
        out.append(np.linalg.solve(z[m].T@z[m]+np.eye(z.shape[1])*1e-5,z[m].T@y[m]))
    return out

def _estimate(xs,a,y,xt,ratio_model,ratio_crossfit,rng,source_groups=None,target_groups=None):
    w=_ratio_fit(xs,xt,ratio_model,ratio_crossfit,rng,source_groups,target_groups)
    b0,b1=_outcome_fit(xs,a,y,4)
    m0s=_features(xs,4)@b0; m1s=_features(xs,4)@b1
    m0t=_features(xt,4)@b0; m1t=_features(xt,4)@b1
    resid=w*(a*(y-m1s)/.5-(1-a)*(y-m0s)/.5)
    est=float(np.mean(m1t-m0t)+np.mean(resid))
    ess=float(w.sum()**2/np.sum(w*w))
    return est,ess,w

def _truth(ta,tb):
    x=np.linspace(1e-5,1-1e-5,30001)
    logn=math.lgamma(ta+tb)-math.lgamma(ta)-math.lgamma(tb)
    d=np.exp(logn+(ta-1)*np.log(x)+(tb-1)*np.log1p(-x))
    tau=.15+.35*x*x+.10*np.sin(2*np.pi*x)
    return float(np.trapezoid(tau*d,x)/np.trapezoid(d,x))

def _draw(seed,cfg):
    rng=np.random.default_rng(seed)
    sa,sb=cfg["source_beta"]; ta,tb=cfg["target_beta"]
    xs=rng.beta(sa,sb,cfg["n_source"]); xt=rng.beta(ta,tb,cfg["n_target"])
    a=rng.binomial(1,.5,len(xs))
    tau=.15+.35*xs*xs+.10*np.sin(2*np.pi*xs)
    y=1+.8*xs+.5*xs*xs+a*tau+rng.normal(0,1,len(xs))
    return rng,xs,a,y,xt,_truth(ta,tb)

def _one(seed,cfg,ratio_model,crossfit,bootstraps):
    rng,xs,a,y,xt,truth=_draw(seed,cfg)
    est,ess,w=_estimate(xs,a,y,xt,ratio_model,crossfit,rng)
    brng=np.random.default_rng(seed+77123); vals=[]
    for _ in range(bootstraps):
        si=brng.integers(0,len(xs),len(xs)); ti=brng.integers(0,len(xt),len(xt))
        try:
            v,_,_=_estimate(xs[si],a[si],y[si],xt[ti],ratio_model,crossfit,brng,si,ti)
            if np.isfinite(v): vals.append(v)
        except np.linalg.LinAlgError:
            continue
    ci=np.quantile(vals,[.025,.975]) if len(vals)>=max(20,bootstraps//2) else [float("nan"),float("nan")]
    return {"truth":truth,"estimate":est,"raw_ess":ess,"bootstrap_ci":[float(ci[0]),float(ci[1])],
            "bootstrap_success":len(vals),"max_raw_weight":float(np.max(w))}

def run(replicates=60,seed=20261227,bootstraps=BOOTSTRAPS):
    if replicates<30 or bootstraps<30: raise ValueError("formal run requires >=30 replicates and bootstrap resamples")
    summary={}; records={}
    variants=[("exact_beta_in_sample","exact_beta",False),("exact_beta_crossfit","exact_beta",True),
              ("misspecified_linear_in_sample","misspecified_linear",False),("misspecified_linear_crossfit","misspecified_linear",True)]
    for sn,cfg in SCENARIOS.items():
        rows={}; truth=_truth(*cfg["target_beta"])
        for name,ratio_model,cf in variants:
            model_offset=0 if ratio_model=="exact_beta" else 5000
            rr=[_one(seed+i+1009*len(sn)+model_offset+(1 if cf else 0),cfg,ratio_model,cf,bootstraps) for i in range(replicates)]
            vals=np.array([r["estimate"] for r in rr]); lo=np.array([r["bootstrap_ci"][0] for r in rr]); hi=np.array([r["bootstrap_ci"][1] for r in rr])
            ess=np.array([r["raw_ess"] for r in rr])
            rows[name]={"bias":float(np.mean(vals-truth)),"rmse":float(np.sqrt(np.mean((vals-truth)**2))),
              "bootstrap_coverage95":float(np.mean((lo<=truth)&(truth<=hi))),
              "bootstrap_mean_ci_width":float(np.nanmean(hi-lo)),
              "median_raw_ess":float(np.median(ess)),"raw_ess_lt_100_rate":float(np.mean(ess<100)),
              "median_max_raw_weight":float(np.median([r["max_raw_weight"] for r in rr])),
              "bootstrap_success_rate":float(np.mean([r["bootstrap_success"]/bootstraps for r in rr]))}
            records.setdefault(sn,{})[name]=rr
        summary[sn]={"truth":truth,"n_source":cfg["n_source"],"n_target":cfg["n_target"],"variants":rows}
    src=Path(__file__).resolve()
    return {"experiment":"ADGI-CT-EXP-006","title":"Learned density-ratio misspecification and uncertainty propagation",
      "seed":seed,"replicates_per_variant_scenario":replicates,"bootstrap_resamples":bootstraps,"folds":FOLDS,
      "runtime":{"python":sys.version.split()[0],"numpy":np.__version__,"platform":platform.platform()},
      "runner":{"path":str(src),"sha256":hashlib.sha256(src.read_bytes()).hexdigest()},
      "design":{"ratio_model":"Logistic domain classifier; exact_beta uses [1, log(X), log(1-X)] and is correctly specified for the Beta-to-Beta log density ratio; misspecified_linear uses [1, X].",
       "crossfit":"Five-fold domain-stratified out-of-fold domain probabilities; ratio estimated only from held-out source rows.",
       "estimator":"Augmented inverse-odds weighted target ATE; source treatment randomized P(A=1)=0.5; outcome regressions degree-4 polynomial.",
       "bootstrap":"Stratified source/target resampling and complete refit of ratio and outcome models; each bootstrap refit preserves the same in-sample or cross-fit ratio-estimation procedure as its point estimator.",
       "raw_ess":"Computed from learned, untruncated source weights before any clipping; ESS<100 is a benchmark abstention diagnostic, not a universal threshold."},
      "summaries":summary,"replicate_records":records,
      "limitations":["Synthetic one-dimensional Beta covariate shift and randomized source treatment only.",
       "No treatment confounding, high-dimensional covariates, concept shift, or real-world data.",
       "The exact_beta classifier feature family is correctly specified for this Beta-to-Beta density-ratio DGP; the linear classifier is deliberately misspecified.",
       "Bootstrap percentile coverage is descriptive at the chosen replicate/resample count.",
       "ESS threshold 100 is benchmark-specific; raw ESS gate remains independent of interval coverage.",
       "No clipping is applied; any future clipping must not replace raw-weight overlap diagnostics."]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--replicates",type=int,default=60); p.add_argument("--seed",type=int,default=20261227)
    p.add_argument("--bootstraps",type=int,default=BOOTSTRAPS)
    p.add_argument("--output",type=Path,default=Path("artifacts/causal_transportability/ct_exp_006_summary.json"))
    a=p.parse_args(); result=run(a.replicates,a.seed,a.bootstraps)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(result["summaries"],indent=2))
if __name__=="__main__": main()
