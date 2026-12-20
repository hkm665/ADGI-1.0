"""ADGI-CT-EXP-008: covariance-shift transportability in correlated Gaussian domains."""
from __future__ import annotations
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np

FOLDS=5
SCENARIOS={
 "moderate_covariance_shift":{"source_cov":"base","target_cov":"moderate","n_source":2400,"n_target":2400},
 "severe_covariance_shift":{"source_cov":"base","target_cov":"severe","n_source":2400,"n_target":2400},
 "severe_covariance_small_source":{"source_cov":"base","target_cov":"severe","n_source":700,"n_target":2400},
}
def _cov(kind):
 if kind=="base":
  c=np.full((4,4),.35); np.fill_diagonal(c,1.0); return c
 if kind=="moderate":
  c=np.full((4,4),.45); np.fill_diagonal(c,[1.2,.9,1.1,.8]); return c
 if kind=="severe":
  c=np.full((4,4),.30); np.fill_diagonal(c,[1.8,.65,1.5,.7]); return c
 raise ValueError(kind)
def _phi(x):
 a,b,c,d=np.asarray(x).T
 return np.column_stack([np.ones(len(x)),a,b,c,d,a*a,b*b,c*c,d*d,a*b,a*c,a*d,b*c,b*d,c*d])
def _ratio_phi(x,model):
 x=np.asarray(x)
 if model=="linear": return np.column_stack([np.ones(len(x)),x])
 if model=="quadratic": return _phi(x)
 raise ValueError(model)
def _logit_fit(z,y):
 b=np.zeros(z.shape[1]); pen=np.eye(z.shape[1])*1e-3; pen[0,0]=0
 for _ in range(100):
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
 ns,nt=len(xs),len(xt); z=_ratio_phi(np.vstack([xs,xt]),model); y=np.r_[np.zeros(ns),np.ones(nt)]
 if not crossfit: p=1/(1+np.exp(-np.clip(z@_logit_fit(z,y),-30,30)))
 else:
  f=np.r_[_folds(ns,rng,sg),_folds(nt,rng,tg)]; p=np.empty(len(y))
  for k in range(FOLDS):
   tr=f!=k; te=~tr; b=_logit_fit(z[tr],y[tr]); p[te]=1/(1+np.exp(-np.clip(z[te]@b,-30,30)))
 p=np.clip(p,1e-6,1-1e-6)
 return (p[:ns]/(1-p[:ns]))*(ns/nt)
def _outcomes(x,a,y):
 z=_phi(x); bs=[]
 for arm in (0,1):
  m=a==arm; bs.append(np.linalg.solve(z[m].T@z[m]+np.eye(z.shape[1])*1e-3,z[m].T@y[m]))
 return bs
def _estimate(xs,a,y,xt,model,cf,rng,sg=None,tg=None):
 w=_weights(xs,xt,model,cf,rng,sg,tg); b0,b1=_outcomes(xs,a,y)
 zs=_phi(xs); zt=_phi(xt); m0=zs@b0; m1=zs@b1
 est=float(np.mean(zt@(b1-b0))+np.mean(w*(a*(y-m1)/.5-(1-a)*(y-m0)/.5)))
 return est,float(w.sum()**2/np.sum(w*w)),float(np.max(w))
def _tau(x):
 a,b,c,d=np.asarray(x).T
 return .18+.12*a*a+.10*b*b+.14*a*b+.08*c
def _draw(seed,cfg):
 r=np.random.default_rng(seed); cs=_cov(cfg["source_cov"]); ct=_cov(cfg["target_cov"])
 xs=r.multivariate_normal(np.zeros(4),cs,cfg["n_source"]); xt=r.multivariate_normal(np.zeros(4),ct,cfg["n_target"])
 a=r.binomial(1,.5,len(xs)); y=1+.2*xs[:,0]-.1*xs[:,1]+.3*xs[:,2]+a*_tau(xs)+r.normal(0,1,len(xs))
 rt=np.random.default_rng(700000+seed%997); oracle=rt.multivariate_normal(np.zeros(4),ct,250000)
 return r,xs,a,y,xt,float(np.mean(_tau(oracle)))
def _one(seed,cfg,model,cf,B):
 r,xs,a,y,xt,truth=_draw(seed,cfg); est,ess,mw=_estimate(xs,a,y,xt,model,cf,r)
 br=np.random.default_rng(seed+78191); vals=[]
 for _ in range(B):
  si=br.integers(0,len(xs),len(xs)); ti=br.integers(0,len(xt),len(xt))
  try:
   v,_,_=_estimate(xs[si],a[si],y[si],xt[ti],model,cf,br,si,ti)
   if np.isfinite(v): vals.append(v)
  except np.linalg.LinAlgError: pass
 ci=np.quantile(vals,[.025,.975]) if len(vals)>=max(20,B//2) else [np.nan,np.nan]
 return {"truth":truth,"estimate":est,"raw_ess":ess,"max_raw_weight":mw,"ci":np.asarray(ci,dtype=float).tolist(),"bootstrap_success":len(vals)}
def run(reps=50,bootstraps=30,seed=20261229):
 if reps<30 or bootstraps<30: raise ValueError("formal run requires >=30 outer and bootstrap replicates")
 variants=[("linear_in_sample","linear",False),("linear_crossfit","linear",True),("quadratic_in_sample","quadratic",False),("quadratic_crossfit","quadratic",True)]
 summaries={}
 for sn,cfg in SCENARIOS.items():
  rows={}
  for name,model,cf in variants:
   rr=[_one(seed+i+len(sn)*113+(5000 if model=="quadratic" else 0)+(1 if cf else 0),cfg,model,cf,bootstraps) for i in range(reps)]
   truth=float(np.mean([z["truth"] for z in rr])); est=np.array([z["estimate"] for z in rr]); lo=np.array([z["ci"][0] for z in rr]); hi=np.array([z["ci"][1] for z in rr]); ess=np.array([z["raw_ess"] for z in rr])
   rows[name]={"bias":float(np.mean(est-truth)),"rmse":float(np.sqrt(np.mean((est-truth)**2))),"coverage95":float(np.mean((lo<=truth)&(truth<=hi))),"mean_ci_width":float(np.nanmean(hi-lo)),"median_raw_ess":float(np.median(ess)),"ess_lt_100_rate":float(np.mean(ess<100)),"bootstrap_success_rate":float(np.mean([z["bootstrap_success"]/bootstraps for z in rr]))}
  summaries[sn]={"n_source":cfg["n_source"],"n_target":cfg["n_target"],"variants":rows}
 return {"experiment":"ADGI-CT-EXP-008","seed":seed,"outer_replicates":reps,"bootstrap_resamples":bootstraps,"folds":FOLDS,"runtime":{"python":sys.version.split()[0],"numpy":np.__version__,"platform":platform.platform()},"runner":{"path":str(Path(__file__).resolve()),"sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},"design":{"source_covariance":"Equicorrelation 0.35, unit marginal variances.","target_covariance":"Moderate and severe covariance/variance shifts; both Gaussian domains have full support.","ratio_models":"Linear logistic domain classifier is misspecified under covariance shift; quadratic basis contains the exact Gaussian log-density-ratio functional form.","estimator":"Augmented inverse-odds weighted target ATE; arm-specific quadratic outcome regression.","bootstrap":"Full refit of domain classifier and outcome regressions; duplicate copies of each original sampling unit remain in one cross-fit fold.","truth":"Independent large Monte Carlo target-distribution oracle used only for scoring.","raw_ess":"Untruncated learned weights; ESS<100 is benchmark-only diagnostic."},"scenarios":summaries,"limitations":["Synthetic Gaussian covariance shift only; no confounding, concept shift, missingness, or real-world data.","Gaussian domains have common full support; finite-sample overlap can still be poor.","Target truth uses finite independent Monte Carlo approximation.","50 outer replicates and 30 bootstrap resamples provide coarse descriptive coverage estimates only.","ESS threshold 100 is benchmark-specific, not a production constant.","No clipping; bootstrap intervals cannot clear raw-overlap abstention."]}
def main():
 p=argparse.ArgumentParser(); p.add_argument("--replicates",type=int,default=50); p.add_argument("--bootstraps",type=int,default=30); p.add_argument("--seed",type=int,default=20261229); p.add_argument("--output",type=Path,default=Path("artifacts/causal_transportability/ct_exp_008_summary.json"))
 a=p.parse_args(); out=run(a.replicates,a.bootstraps,a.seed); a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8"); print(json.dumps(out["scenarios"],indent=2))
if __name__=="__main__": main()
