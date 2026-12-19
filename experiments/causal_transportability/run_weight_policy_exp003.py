"""ADGI-CT-EXP-003: weight truncation versus abstention under transport shift."""
from __future__ import annotations
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np


def fit_domain_score(z: np.ndarray, domain: np.ndarray) -> tuple[np.ndarray, bool]:
    z = np.clip(z, 1e-5, 1 - 1e-5)
    x = np.column_stack((np.ones(len(z)), np.log(z), np.log1p(-z)))
    beta = np.zeros(3); converged = False
    for _ in range(120):
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
        w = p * (1 - p)
        step = np.linalg.solve(x.T @ (w[:, None] * x) + 1e-7*np.eye(3), x.T @ (domain-p))
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            converged = True; break
    return beta, converged


def weighted_ate(y: np.ndarray, a: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    wt = w*a; wc = w*(1-a)
    mt = np.sum(wt*y)/np.sum(wt); mc = np.sum(wc*y)/np.sum(wc)
    influence = wt*(y-mt)/np.mean(wt) - wc*(y-mc)/np.mean(wc)
    return float(mt-mc), float(np.var(influence, ddof=1)/len(y))


def one(seed: int, n_source: int, n_target: int, sb: tuple[int,int], tb: tuple[int,int]) -> dict:
    rng=np.random.default_rng(seed)
    zs=rng.beta(*sb,n_source); zt=rng.beta(*tb,n_target)
    a=rng.binomial(1,.5,n_source)
    y=1+.8*zs+.5*zs**2+a*(.1+.3*zs**2)+rng.normal(0,1,n_source)
    aa,bb=tb; truth=.1+.3*aa*(aa+1)/((aa+bb)*(aa+bb+1))
    pooled=np.r_[zs,zt]; domain=np.r_[np.zeros(n_source),np.ones(n_target)]
    beta,ok=fit_domain_score(pooled,domain)
    q=np.clip(zs,1e-5,1-1e-5)
    x=np.column_stack((np.ones(n_source),np.log(q),np.log1p(-q)))
    pt=1/(1+np.exp(-np.clip(x@beta,-30,30)))
    raw=pt/np.clip(1-pt,1e-10,None)*n_source/n_target
    raw_ess=float(raw.sum()**2/np.sum(raw*raw))
    rows={}
    for policy,cap in (("none",None),("cap_10",10.),("cap_25",25.),("cap_50",50.)):
        w=raw.copy() if cap is None else np.minimum(raw,cap)
        est,var=weighted_ate(y,a,w)
        ess=float(w.sum()**2/np.sum(w*w))
        rows[policy]={"estimate":est,"variance":var,"ci95":[est-1.96*np.sqrt(var),est+1.96*np.sqrt(var)],"ess":ess,"raw_ess":raw_ess,"max_weight":float(w.max()),"mean_weight":float(w.mean())}
    return {"truth":truth,"selection_converged":ok,"policies":rows}

SCENARIOS={
 "moderate_shift":{"n_source":6000,"n_target":6000,"source_beta":[2,2],"target_beta":[4,2]},
 "severe_shift":{"n_source":6000,"n_target":6000,"source_beta":[2,5],"target_beta":[5,2]},
 "severe_shift_small_source":{"n_source":1000,"n_target":6000,"source_beta":[2,5],"target_beta":[5,2]},
}


def run(replicates=200,seed=20261224):
    if replicates<1: raise ValueError("replicates must be >=1")
    details={}; summary={}
    for name,cfg in SCENARIOS.items():
        rs=[one(seed+i,cfg['n_source'],cfg['n_target'],tuple(cfg['source_beta']),tuple(cfg['target_beta'])) for i in range(replicates)]
        details[name]=rs; truth=rs[0]['truth']; summary[name]={"truth":truth,"replicates":replicates}
        for policy in ("none","cap_10","cap_25","cap_50"):
            vals=np.array([r['policies'][policy]['estimate'] for r in rs]); vars_=np.array([r['policies'][policy]['variance'] for r in rs])
            lo=vals-1.96*np.sqrt(vars_); hi=vals+1.96*np.sqrt(vars_)
            esses=np.array([r['policies'][policy]['ess'] for r in rs]); maxw=np.array([r['policies'][policy]['max_weight'] for r in rs])
            summary[name][policy]={"bias":float(np.mean(vals-truth)),"rmse":float(np.sqrt(np.mean((vals-truth)**2)),),"coverage95":float(np.mean((lo<=truth)&(truth<=hi))),"mean_ci_width":float(np.mean(hi-lo)),"median_ess":float(np.median(esses)),"p10_ess":float(np.quantile(esses,.1)),"median_max_weight":float(np.median(maxw)),"abstain_rate_raw_ess_lt_100":float(np.mean([r["policies"][policy]["raw_ess"]<100 for r in rs]))}
    return {"experiment":"ADGI-CT-EXP-003","seed":seed,"replicates":replicates,"runtime":{"python":sys.version.split()[0],"numpy":np.__version__,"platform":platform.platform()},"scenario_design":SCENARIOS,"summaries":summary,"replicate_records":details,"policy":"Raw, untruncated source-weight ESS<100 abstains. Truncation-derived ESS is diagnostic only and cannot clear the gate.","limitations":["Synthetic randomized source trial; no treatment confounding.","Continuous modifier and specified Beta distribution shifts only.","Clipping changes the effective weighting target and can induce bias.","ESS threshold 100 is benchmark-specific, not a universal cutoff."]}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--replicates',type=int,default=200); p.add_argument('--seed',type=int,default=20261224); p.add_argument('--output',type=Path,default=Path('artifacts/causal_transportability/ct_exp_003_summary.json')); a=p.parse_args()
    r=run(a.replicates,a.seed); a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n'); print(json.dumps(r['summaries'],indent=2))
if __name__=='__main__': main()
