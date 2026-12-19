"""ADGI-CT-EXP-004: SIMEX and validation-calibrated correction for modifier measurement error."""
from __future__ import annotations
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np

LAMBDAS=np.array([0.0,0.5,1.0,1.5,2.0])
SCENARIOS={
 "measurement_sd_0_10":{"measurement_sd":0.10,"validation_n":[0,250,1000]},
 "measurement_sd_0_20":{"measurement_sd":0.20,"validation_n":[0,250,1000]},
 "measurement_sd_0_30":{"measurement_sd":0.30,"validation_n":[0,250,1000]},
}
N_SOURCE=6000
N_TARGET=6000
SIMEX_DRAWS=6

def _design(w,a):
    return np.column_stack([np.ones(len(w)),w,w*w,a,a*w,a*w*w])

def _fit(w,a,y):
    return np.linalg.lstsq(_design(w,a),y,rcond=None)[0]

def _target_ate(beta,w_target,sigma2_correction):
    ex=float(np.mean(w_target))
    ex2=float(np.mean(w_target*w_target)-sigma2_correction)
    return float(beta[3]+beta[4]*ex+beta[5]*ex2)

def _simex(w_source,a,y,w_target,sigma,rng):
    coefficient_paths=[]
    for lam in LAMBDAS:
        fits=[]
        for _ in range(SIMEX_DRAWS):
            augmented=w_source if lam==0 else w_source+rng.normal(0,np.sqrt(lam)*sigma,len(w_source))
            fits.append(_fit(augmented,a,y)[3:])
        coefficient_paths.append(np.mean(fits,axis=0))
    coefficient_paths=np.asarray(coefficient_paths)
    corrected=[]
    for j in range(3):
        curve=np.polyfit(LAMBDAS,coefficient_paths[:,j],2)
        corrected.append(np.polyval(curve,-1.0))
    return _target_ate(np.r_[np.zeros(3),np.asarray(corrected)],w_target,sigma*sigma)

def _one(seed,measurement_sd,validation_n):
    rng=np.random.default_rng(seed)
    xs=rng.beta(2,2,N_SOURCE); xt=rng.beta(4,2,N_TARGET)
    ws=xs+rng.normal(0,measurement_sd,N_SOURCE)
    wt=xt+rng.normal(0,measurement_sd,N_TARGET)
    a=rng.binomial(1,0.5,N_SOURCE)
    y=1+0.8*xs+0.5*xs**2+a*(0.1+0.3*xs**2)+rng.normal(0,1,N_SOURCE)
    truth=float(0.1+0.3*(4*5)/(6*7))
    beta_naive=_fit(ws,a,y)
    naive=_target_ate(beta_naive,wt,0.0)
    oracle_simex=_simex(ws,a,y,wt,measurement_sd,rng)
    sigma_hat=None; calibrated_simex=None
    if validation_n>0:
        all_x=np.r_[xs,xt]; all_w=np.r_[ws,wt]
        ids=rng.choice(len(all_x),size=validation_n,replace=False)
        sigma_hat=float(np.sqrt(np.mean((all_w[ids]-all_x[ids])**2)))
        calibrated_simex=_simex(ws,a,y,wt,sigma_hat,rng)
    return {"truth":truth,"naive":naive,"simex_oracle_sigma":oracle_simex,
        "simex_validation_sigma":calibrated_simex,"sigma_true":measurement_sd,
        "sigma_hat":sigma_hat,"validation_n":validation_n}

def run(replicates=100,seed=20261225):
    if replicates<20: raise ValueError("formal run requires at least 20 replicates")
    summaries={}; records={}
    for scenario,cfg in SCENARIOS.items():
        sd=cfg["measurement_sd"]
        for m in cfg["validation_n"]:
            key=f"{scenario}__validation_{m}"
            rows=[_one(seed+i+int(sd*10000)+m*17,sd,m) for i in range(replicates)]
            records[key]=rows
            methods={"naive":[r["naive"] for r in rows],
                     "simex_oracle_sigma":[r["simex_oracle_sigma"] for r in rows]}
            if m>0: methods["simex_validation_sigma"]=[r["simex_validation_sigma"] for r in rows]
            truth=rows[0]["truth"]; out={"truth":truth,"replicates":replicates,
                "measurement_sd":sd,"validation_n":m,
                "mean_sigma_hat":None if m==0 else float(np.mean([r["sigma_hat"] for r in rows]))}
            for method,values in methods.items():
                values=np.asarray(values,dtype=float)
                out[method]={"mean":float(np.mean(values)),
                    "bias":float(np.mean(values-truth)),
                    "rmse":float(np.sqrt(np.mean((values-truth)**2))),
                    "empirical_sd":float(np.std(values,ddof=1))}
            summaries[key]=out
    source=Path(__file__).resolve()
    return {"experiment":"ADGI-CT-EXP-004","title":"Measurement-error calibration and SIMEX transport correction",
      "seed":seed,"replicates_per_cell":replicates,"simex_draws_per_lambda":SIMEX_DRAWS,
      "lambda_grid":LAMBDAS.tolist(),"runtime":{"python":sys.version.split()[0],"numpy":np.__version__,"platform":platform.platform()},
      "runner":{"path":str(source),"sha256":hashlib.sha256(source.read_bytes()).hexdigest()},
      "design":{"source_n":N_SOURCE,"target_n":N_TARGET,"source_x":"Beta(2,2)","target_x":"Beta(4,2)",
        "outcome":"1 + 0.8X + 0.5X^2 + A(0.1 + 0.3X^2) + Normal(0,1)",
        "treatment":"Source randomized, P(A=1)=0.5","validation":"Paired true/observed modifier sample drawn across source and target; validation labels are used only to estimate measurement-error SD.",
        "target_ate":"0.1 + 0.3 E_target[X^2]"},
      "summaries":summaries,"replicate_records":records,
      "limitations":["Synthetic randomized source trial; no treatment confounding.",
        "Classical additive Gaussian measurement error is assumed for SIMEX.",
        "Validation sample represents the pooled source/target measurement process; domain-specific differential error is not tested.",
        "The SIMEX quadratic extrapolation and fixed lambda grid are design choices, not universally optimal.",
        "This experiment isolates measurement correction; cross-fitting and heavy-tail robust variance are deferred to a separate experiment.",
        "No confidence-interval coverage or real-world external validity claim is made."]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--replicates",type=int,default=100)
    p.add_argument("--seed",type=int,default=20261225)
    p.add_argument("--output",type=Path,default=Path("artifacts/causal_transportability/ct_exp_004_summary.json"))
    a=p.parse_args()
    result=run(a.replicates,a.seed)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(result["summaries"],indent=2))

if __name__=="__main__": main()
