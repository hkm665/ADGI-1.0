"""ADGI-CT-EXP-005: cross-fitting and uncertainty calibration under transport weight tails."""
from __future__ import annotations
import argparse, hashlib, json, math, platform, sys
from pathlib import Path
import numpy as np

DEGREE=6
FOLDS=5
BOOTSTRAPS=60
SCENARIOS={
 "moderate_shift":{"source_beta":[2,2],"target_beta":[4,2],"n_source":2500,"n_target":2500},
 "severe_shift":{"source_beta":[2,5],"target_beta":[5,2],"n_source":2500,"n_target":2500},
 "severe_shift_small_source":{"source_beta":[2,5],"target_beta":[5,2],"n_source":800,"n_target":3000},
}

def _beta_pdf(x,a,b):
    x=np.clip(np.asarray(x),1e-12,1-1e-12)
    log_norm=math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)
    return np.exp(log_norm+(a-1)*np.log(x)+(b-1)*np.log1p(-x))

def _ratio(x,sa,sb,ta,tb):
    return _beta_pdf(x,ta,tb)/_beta_pdf(x,sa,sb)

def _features(x):
    x=np.asarray(x)
    return np.column_stack([x**k for k in range(DEGREE+1)])

def _fit_arm(x,y,mask):
    z=_features(x[mask]); yy=y[mask]
    # Small ridge penalty stabilizes high-order polynomial nuisance fits.
    penalty=np.eye(z.shape[1])*1e-5; penalty[0,0]=0
    return np.linalg.solve(z.T@z+penalty,z.T@yy)

def _predict_pair(x_train,a,y,x_eval):
    m0=_fit_arm(x_train,y,a==0)
    m1=_fit_arm(x_train,y,a==1)
    z=_features(x_eval)
    return z@m0,z@m1

def _fold_assignments(n,rng,groups=None):
    if groups is None:
        order=rng.permutation(n); fold_id=np.empty(n,dtype=int)
        fold_id[order]=np.arange(n)%FOLDS
        return fold_id
    # Bootstrap copies of one original sampling unit must stay in the same fold.
    unique,inverse=np.unique(np.asarray(groups),return_inverse=True)
    order=rng.permutation(len(unique)); unique_fold=np.empty(len(unique),dtype=int)
    unique_fold[order]=np.arange(len(unique))%FOLDS
    return unique_fold[inverse]

def _nuisance_predictions(x,a,y,xt,crossfit,rng,groups=None):
    if not crossfit:
        return _predict_pair(x,a,y,x),_predict_pair(x,a,y,xt)
    n=len(x); fold_id=_fold_assignments(n,rng,groups)
    p0=np.empty(n); p1=np.empty(n); t0=[]; t1=[]
    for fold in range(FOLDS):
        train=fold_id!=fold; held=~train
        q0,q1=_predict_pair(x[train],a[train],y[train],x[held])
        p0[held]=q0; p1[held]=q1
        u0,u1=_predict_pair(x[train],a[train],y[train],xt)
        t0.append(u0); t1.append(u1)
    return (p0,p1),(np.mean(t0,axis=0),np.mean(t1,axis=0))

def _estimate(x,a,y,xt,wt,truth,crossfit,rng,groups=None):
    (m0s,m1s),(m0t,m1t)=_nuisance_predictions(x,a,y,xt,crossfit,rng,groups)
    tau_t=m1t-m0t
    e=.5
    residual=wt*(a*(y-m1s)/e-(1-a)*(y-m0s)/(1-e))
    estimate=float(np.mean(tau_t)+np.mean(residual))
    psi_s=residual-np.mean(residual)
    psi_t=tau_t-np.mean(tau_t)
    variance=float(np.var(psi_s,ddof=1)/len(x)+np.var(psi_t,ddof=1)/len(xt))
    return estimate,variance

def _truth(ta,tb):
    grid=np.linspace(1e-6,1-1e-6,20001)
    tau=.15+.35*grid**2+.10*np.sin(2*np.pi*grid)
    density=_beta_pdf(grid,ta,tb)
    return float(np.trapezoid(tau*density,grid)/np.trapezoid(density,grid))

def _draw(seed,cfg):
    rng=np.random.default_rng(seed)
    sa,sb=cfg["source_beta"]; ta,tb=cfg["target_beta"]
    x=rng.beta(sa,sb,cfg["n_source"]); xt=rng.beta(ta,tb,cfg["n_target"])
    a=rng.binomial(1,.5,len(x))
    tau=.15+.35*x*x+.10*np.sin(2*np.pi*x)
    baseline=1+.8*x+.5*x*x
    y=baseline+a*tau+rng.normal(0,1,len(x))
    w=_ratio(x,sa,sb,ta,tb)
    truth=_truth(ta,tb)
    raw_ess=float(w.sum()**2/np.sum(w*w))
    return rng,x,a,y,xt,w,truth,raw_ess

def _bootstrap_ci(seed,x,a,y,xt,sa,sb,ta,tb,draws=BOOTSTRAPS):
    rng=np.random.default_rng(seed); n=len(x); nt=len(xt); vals=[]
    for _ in range(draws):
        si=rng.integers(0,n,n); ti=rng.integers(0,nt,nt)
        xb,ab,yb=x[si],a[si],y[si]; xtb=xt[ti]
        wb=_ratio(xb,sa,sb,ta,tb)
        est,_=_estimate(xb,ab,yb,xtb,wb,0,True,rng,groups=si)
        vals.append(est)
    return [float(v) for v in np.quantile(vals,[.025,.975])]

def _one(seed,cfg):
    rng,x,a,y,xt,w,truth,raw_ess=_draw(seed,cfg)
    in_est,in_var=_estimate(x,a,y,xt,w,truth,False,rng)
    cf_est,cf_var=_estimate(x,a,y,xt,w,truth,True,rng)
    boot_ci=_bootstrap_ci(seed+991,x,a,y,xt,*cfg["source_beta"],*cfg["target_beta"])
    z=1.959963984540054
    return {"truth":truth,"raw_weight_ess":raw_ess,
      "in_sample":{"estimate":in_est,"se":math.sqrt(max(in_var,0)),"ci":[in_est-z*math.sqrt(max(in_var,0)),in_est+z*math.sqrt(max(in_var,0))]},
      "crossfit":{"estimate":cf_est,"se":math.sqrt(max(cf_var,0)),"ci":[cf_est-z*math.sqrt(max(cf_var,0)),cf_est+z*math.sqrt(max(cf_var,0))],"bootstrap_percentile_ci":boot_ci}}

def run(replicates=100,seed=20261226,bootstraps=BOOTSTRAPS):
    global BOOTSTRAPS
    if replicates<20: raise ValueError("formal run requires at least 20 replicates")
    if bootstraps<30: raise ValueError("at least 30 bootstrap resamples are required")
    BOOTSTRAPS=bootstraps
    summary={}; records={}
    for name,cfg in SCENARIOS.items():
        rows=[_one(seed+i+100000*len(name),cfg) for i in range(replicates)]
        records[name]=rows; truth=rows[0]["truth"]
        out={"truth":truth,"replicates":replicates,"n_source":cfg["n_source"],"n_target":cfg["n_target"]}
        for method in ("in_sample","crossfit"):
            vals=np.array([r[method]["estimate"] for r in rows])
            ses=np.array([r[method]["se"] for r in rows])
            lo=vals-1.959963984540054*ses; hi=vals+1.959963984540054*ses
            out[method]={"bias":float(np.mean(vals-truth)),"rmse":float(np.sqrt(np.mean((vals-truth)**2))),
              "empirical_sd":float(np.std(vals,ddof=1)),"mean_se":float(np.mean(ses)),
              "normal_if_coverage95":float(np.mean((lo<=truth)&(truth<=hi))),
              "mean_ci_width":float(np.mean(hi-lo))}
        blo=np.array([r["crossfit"]["bootstrap_percentile_ci"][0] for r in rows])
        bhi=np.array([r["crossfit"]["bootstrap_percentile_ci"][1] for r in rows])
        out["crossfit"]["bootstrap_percentile_coverage95"]=float(np.mean((blo<=truth)&(truth<=bhi)))
        out["crossfit"]["bootstrap_mean_ci_width"]=float(np.mean(bhi-blo))
        out["median_raw_weight_ess"]=float(np.median([r["raw_weight_ess"] for r in rows]))
        out["raw_ess_lt_100_rate"]=float(np.mean([r["raw_weight_ess"]<100 for r in rows]))
        summary[name]=out
    source=Path(__file__).resolve()
    return {"experiment":"ADGI-CT-EXP-005","title":"Cross-fitting and uncertainty calibration under transport weight tails",
      "seed":seed,"replicates_per_scenario":replicates,"bootstrap_resamples_per_replicate":bootstraps,
      "folds":FOLDS,"outcome_polynomial_degree":DEGREE,
      "runtime":{"python":sys.version.split()[0],"numpy":np.__version__,"platform":platform.platform()},
      "runner":{"path":str(source),"sha256":hashlib.sha256(source.read_bytes()).hexdigest()},
      "design":{"treatment":"Source randomized, P(A=1)=0.5","source_target_sample_sizes":{k:{"source":v["n_source"],"target":v["n_target"]} for k,v in SCENARIOS.items()},
        "source_target_modifier_distributions":{k:{"source":v["source_beta"],"target":v["target_beta"]} for k,v in SCENARIOS.items()},
        "outcome":"Y=1+0.8X+0.5X^2+A(0.15+0.35X^2+0.10 sin(2 pi X))+Normal(0,1)",
        "target_ate":"Integral of treatment effect over target Beta density; numerical quadrature with 20,001 grid points",
        "weighting":"Oracle density ratio f_target(X)/f_source(X), intentionally isolates nuisance fitting and interval behavior from domain-classifier estimation."},
      "summaries":summary,"replicate_records":records,
      "limitations":["Synthetic randomized source trial; no treatment confounding.",
        "Oracle density ratios isolate cross-fitting/inference; learned selection-model uncertainty is not tested.",
        "One-dimensional Beta covariate shift only.",
        "Polynomial outcome nuisance degree six; no adaptive model selection.",
        "Bootstrap is stratified by source/target samples; repeated copies of an original source unit are kept in the same cross-fitting fold to prevent train/holdout leakage. 60 resamples is a computational benchmark, not a universal recommendation.",
        "Normal influence-function interval omits uncertainty in an estimated density ratio because the ratio is oracle-known.",
        "No external validity or production readiness claim."]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--replicates",type=int,default=100)
    p.add_argument("--seed",type=int,default=20261226)
    p.add_argument("--bootstraps",type=int,default=BOOTSTRAPS)
    p.add_argument("--output",type=Path,default=Path("artifacts/causal_transportability/ct_exp_005_summary.json"))
    a=p.parse_args(); result=run(a.replicates,a.seed,a.bootstraps)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(result["summaries"],indent=2))
if __name__=="__main__": main()
