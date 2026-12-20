"""ADGI-CT-EXP-007: multivariate correlated covariate transportability."""
from __future__ import annotations
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np

FOLDS=5
SCENARIOS={
 "moderate_correlated_shift":{"mu_s":[0,0,0,0],"mu_t":[0.35,0.25,0,0],"rho":0.55,"n_source":2400,"n_target":2400},
 "severe_correlated_shift":{"mu_s":[0,0,0,0],"mu_t":[1.15,0.9,0.35,0],"rho":0.55,"n_source":2400,"n_target":2400},
 "severe_small_source":{"mu_s":[0,0,0,0],"mu_t":[1.15,0.9,0.35,0],"rho":0.55,"n_source":700,"n_target":2400},
}
def _cov(rho):
 c=np.full((4,4),rho); np.fill_diagonal(c,1.0); return c
def _phi(x):
 x=np.asarray(x); a,b,c,d=x.T
 return np.column_stack([np.ones(len(x)),a,b,c,d,a*a,b*b,c*c,d*d,a*b,a*c,a*d,b*c,b*d,c*d])
def _ratio_phi(x,model):
 x=np.asarray(x)
 if model=="linear": return np.column_stack([np.ones(len(x)),x])
 if model=="quadratic": return _phi(x)
 raise ValueError(model)
def _logit_fit(z,y):
 b=np.zeros(z.shape[1]); pen=np.eye(z.shape[1])*1e-3; pen[0,0]=0
 for _ in range(80):
  p=1/(1+np.exp(-np.clip(z@b,-30,30))); w=np.maximum(p*(1-p),1e-8)
  h=z.T@(w[:,None]*z)+pen; g=z.T@(y-p)-pen@b
  step=np.linalg.solve(h,g); b+=step
  if np.max(np.abs(step))<1e-8: break
 return b
def _folds(n,rng,groups=None):
 groups=np.arange(n) if groups is None else np.asarray(groups)
 _,inv=np.unique(groups,return_inverse=True); k=int(inv.max())+1
 order=rng.permutation(k); gf=np.empty(k,dtype=int); gf[order]=np.arange(k)%FOLDS
 return gf[inv]
def _weights(xs,xt,model,crossfit,rng,sg=None,tg=None):
 ns,nt=len(xs),len(xt); x=np.vstack([xs,xt]); z=_ratio_phi(x,model)
 y=np.r_[np.zeros(ns),np.ones(nt)]
 if not crossfit:
  p=1/(1+np.exp(-np.clip(z@_logit_fit(z,y),-30,30)))
 else:
  f=np.r_[_folds(ns,rng,sg),_folds(nt,rng,tg)]; p=np.empty(len(y))
  for k in range(FOLDS):
   tr=f!=k; te=~tr; b=_logit_fit(z[tr],y[tr]); p[te]=1/(1+np.exp(-np.clip(z[te]@b,-30,30)))
 p=np.clip(p,1e-6,1-1e-6)
 return (p[:ns]/(1-p[:ns]))*(ns/nt)
def _outcomes(x,a,y):
 z=_phi(x); bs=[]
 for arm in (0,1):
  m=a==arm
  bs.append(np.linalg.solve(z[m].T@z[m]+np.eye(z.shape[1])*1e-3,z[m].T@y[m]))
 return bs
def _estimate(xs,a,y,xt,model,cf,rng,sg=None,tg=None):
 w=_weights(xs,xt,model,cf,rng,sg,tg); b0,b1=_outcomes(xs,a,y)
 z_s=_phi(xs); z_t=_phi(xt)
 m0=z_s@b0; m1=z_s@b1
 est=float(np.mean(z_t@(b1-b0))+np.mean(w*(a*(y-m1)/.5-(1-a)*(y-m0)/.5)))
 return est,float(w.sum()**2/np.sum(w*w)),float(np.max(w))
def _tau(x):
 a,b,c,d=x.T
 return .18+.12*a*a+.10*b*b+.14*a*b+.08*c
def _draw(seed,cfg):
 r=np.random.default_rng(seed); cov=_cov(cfg["rho"])
 xs=r.multivariate_normal(cfg["mu_s"],cov,cfg["n_source"])
 xt=r.multivariate_normal(cfg["mu_t"],cov,cfg["n_target"])
 a=r.binomial(1,.5,len(xs)); y=1+.2*xs[:,0]-.1*xs[:,1]+.3*xs[:,2]+a*_tau(xs)+r.normal(0,1,len(xs))
 # Analytic target truth is estimated to high precision using a fixed independent QMC-like Monte Carlo sample.
 rt=np.random.default_rng(900000+seed%997); oracle=rt.multivariate_normal(cfg["mu_t"],cov,180000)
 truth=float(np.mean(_tau(oracle)))
 return r,xs,a,y,xt,truth
def _one(seed,cfg,model,cf,B):
 r,xs,a,y,xt,truth=_draw(seed,cfg); est,ess,mw=_estimate(xs,a,y,xt,model,cf,r)
 br=np.random.default_rng(seed+88191); vals=[]
 for _ in range(B):
  si=br.integers(0,len(xs),len(xs)); ti=br.integers(0,len(xt),len(xt))
  try:
   v,_,_=_estimate(xs[si],a[si],y[si],xt[ti],model,cf,br,si,ti)
   if np.isfinite(v): vals.append(v)
  except np.linalg.LinAlgError: pass
 ci=np.quantile(vals,[.025,.975]) if len(vals)>=max(20,B//2) else [np.nan,np.nan]
 return {"truth":truth,"estimate":est,"raw_ess":ess,"max_raw_weight":mw,"ci":np.asarray(ci,dtype=float).tolist(),"bootstrap_success":len(vals)}
def run(reps=50,bootstraps=30,seed=20261228):
 if reps<30 or bootstraps<30: raise ValueError("formal run requires >=30 outer and bootstrap replicates")
 variants=[("linear_in_sample","linear",False),("linear_crossfit","linear",True),("quadratic_in_sample","quadratic",False),("quadratic_crossfit","quadratic",True)]
 summaries={}; records={}
 for sn,cfg in SCENARIOS.items():
  rows={}; records[sn]={}
  for name,model,cf in variants:
   rr=[_one(seed+i+len(sn)*101+(5000 if model=="quadratic" else 0)+(1 if cf else 0),cfg,model,cf,bootstraps) for i in range(reps)]
   truth=float(np.mean([z["truth"] for z in rr])); est=np.array([z["estimate"] for z in rr])
   lo=np.array([z["ci"][0] for z in rr]); hi=np.array([z["ci"][1] for z in rr]); ess=np.array([z["raw_ess"] for z in rr])
   rows[name]={"bias":float(np.mean(est-truth)),"rmse":float(np.sqrt(np.mean((est-truth)**2))),
    "bootstrap_coverage95":float(np.mean((lo<=truth)&(truth<=hi))),"mean_ci_width":float(np.nanmean(hi-lo)),
    "median_raw_ess":float(np.median(ess)),"raw_ess_lt_100_rate":float(np.mean(ess<100)),
    "bootstrap_success_rate":float(np.mean([z["bootstrap_success"]/bootstraps for z in rr]))}
   records[sn][name]=rr
  summaries[sn]={"n_source":cfg["n_source"],"n_target":cfg["n_target"],"variants":rows}
 p=Path(__file__).resolve()
 return {"experiment":"ADGI-CT-EXP-007","seed":seed,"outer_replicates":reps,"bootstrap_resamples":bootstraps,"folds":FOLDS,
  "runtime":{"python":sys.version.split()[0],"numpy":np.__version__,"platform":platform.platform()},
  "runner":{"path":str(p),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()},
  "design":{"covariates":"Four-dimensional multivariate normal with equicorrelation 0.55; source and target share covariance but differ in mean.",
   "ratio_models":"Linear logistic domain classifier [1,X1..X4] is correctly specified for common-covariance Gaussian mean shift; quadratic model [1,X, squares, pairwise interactions] is a richer alternative.",
   "effect":"Nonlinear heterogeneous treatment effect with quadratic and interaction terms; source treatment randomized at 0.5.",
   "estimator":"Augmented inverse-odds weighted target ATE; arm-specific quadratic outcome regression.",
   "bootstrap":"Full refit of domain classifier and outcome regressions; duplicate copies of each original sampling unit remain in one cross-fit fold.",
   "truth":"Independent large Monte Carlo target-distribution oracle used only for scoring, never supplied to estimator.",
   "raw_ess":"Untruncated learned weights; ESS<100 is benchmark-only diagnostic."},
  "summaries":summaries,"replicate_records":records,
  "limitations":["Synthetic four-dimensional Gaussian covariate shift only; common covariance makes linear log density ratio correctly specified.",
   "Treatment randomized in source; no unmeasured confounding, concept shift, missingness, or real-world data.",
   "Target truth uses finite independent Monte Carlo approximation; its Monte Carlo error is small but nonzero.",
   "50 outer replicates and 30 bootstrap resamples provide descriptive, coarse coverage estimates only.",
   "ESS threshold 100 is benchmark-specific, not a production constant.","No clipping; bootstrap intervals cannot clear raw-overlap abstention."]}
def main():
 p=argparse.ArgumentParser(); p.add_argument("--replicates",type=int,default=50); p.add_argument("--bootstraps",type=int,default=30); p.add_argument("--seed",type=int,default=20261228)
 p.add_argument("--output",type=Path,default=Path("artifacts/causal_transportability/ct_exp_007_summary.json"))
 a=p.parse_args(); out=run(a.replicates,a.bootstraps,a.seed); a.output.parent.mkdir(parents=True,exist_ok=True)
 a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
 print(json.dumps(out["summaries"],indent=2))
if __name__=="__main__": main()
