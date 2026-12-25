"""PCSE regime-shift benchmark: static Bayes, fixed forgetting, BOCPD."""
from __future__ import annotations
from math import log
import random
from statistics import mean

REGIMES=("A","B")
OUTCOME={"A":0,"B":1}

def likelihood(regime, y, noise):
    return 1-noise if OUTCOME[regime]==y else noise

def normalize(p):
    z=sum(p.values())
    return {k:v/z for k,v in p.items()} if z else {r:.5 for r in REGIMES}

class StaticBayes:
    name="static_bayes"
    def __init__(self): self.p={"A":.5,"B":.5}
    def update(self,y,noise):
        self.p=normalize({r:self.p[r]*likelihood(r,y,noise) for r in REGIMES})
        return dict(self.p)

class FixedForgetting:
    name="fixed_forgetting"
    def __init__(self,discount=.90):
        if not 0<discount<=1: raise ValueError("discount must be in (0,1]")
        self.discount=discount; self.p={"A":.5,"B":.5}
    def update(self,y,noise):
        tempered=normalize({r:self.p[r]**self.discount for r in REGIMES})
        self.p=normalize({r:tempered[r]*likelihood(r,y,noise) for r in REGIMES})
        return dict(self.p)

class BOCPD:
    """Bayesian online change-point detection over run-length × regime."""
    name="bocpd"
    def __init__(self,hazard=.04):
        if not 0<hazard<1: raise ValueError("hazard must be in (0,1)")
        self.hazard=hazard; self.joint={(0,"A"):.5,(0,"B"):.5}
    def update(self,y,noise):
        nxt={}
        for (run,r),mass in self.joint.items():
            nxt[(run+1,r)]=nxt.get((run+1,r),0)+mass*(1-self.hazard)*likelihood(r,y,noise)
        cp_mass=sum(self.joint.values())*self.hazard
        for r in REGIMES:
            nxt[(0,r)]=nxt.get((0,r),0)+cp_mass*.5*likelihood(r,y,noise)
        z=sum(nxt.values()); self.joint={k:v/z for k,v in nxt.items()}
        p={r:0. for r in REGIMES}
        for (_,r),mass in self.joint.items(): p[r]+=mass
        return p

def make_schedule(length,changes):
    regime,next_regime="A","B"; out=[]; change_set=set(changes)
    for t in range(length):
        if t in change_set: regime,next_regime=next_regime,regime
        out.append(regime)
    return out

def run_trial(seed,noise,length,changes,discount=.90,hazard=.04):
    rng=random.Random(seed); truth=make_schedule(length,changes)
    # Paired design: all algorithms receive the identical noisy observations.
    observations=[OUTCOME[r] if rng.random()>=noise else 1-OUTCOME[r] for r in truth]
    records={}
    for alg in (StaticBayes(),FixedForgetting(discount),BOCPD(hazard)):
        correct=0; loss=0.; posterior=[]
        for regime,y in zip(truth,observations):
            p=alg.update(y,noise); posterior.append(p)
            correct+=int(max(p,key=p.get)==regime); loss-=log(max(1e-12,p[regime]))
        delays=[]
        for i,cp in enumerate(changes):
            new_regime=truth[cp]; end=changes[i+1] if i+1<len(changes) else length
            detected=next((t for t in range(cp,end) if posterior[t][new_regime]>=.8),None)
            delays.append(detected-cp if detected is not None else end-cp)
        stable=[t for t in range(length) if all(abs(t-c)>=3 for c in changes)]
        fa=sum(posterior[t][truth[t]]<.2 for t in stable)/max(1,len(stable))
        records[alg.name]={"accuracy":correct/length,"mean_log_loss":loss/length,
          "mean_detection_delay":mean(delays) if delays else 0.,"false_alarm_rate":fa}
    return records

def benchmark(seeds=40,noise_levels=(.05,.15,.25)):
    schedules={"single":(80,),"alternating":(60,120,180),"frequent":(40,80,120,160,200)}
    results={}
    for schedule,changes in schedules.items():
        by_noise={}
        for noise in noise_levels:
            rows={n:[] for n in ("static_bayes","fixed_forgetting","bocpd")}
            for seed in range(seeds):
                trial=run_trial(10000+seed,noise,240,changes)
                for name,metrics in trial.items(): rows[name].append(metrics)
            by_noise[str(noise)]={name:{k:mean(x[k] for x in values)
              for k in ("accuracy","mean_log_loss","mean_detection_delay","false_alarm_rate")}
              for name,values in rows.items()}
        results[schedule]={"change_points":list(changes),"results":by_noise}
    return {"benchmark":"PCSE synthetic regime-shift v1","seeds_per_condition":seeds,
      "length":240,"schedules":list(schedules),"noise_levels":list(noise_levels),
      "algorithms":["static_bayes","fixed_forgetting(discount=.90)","bocpd(hazard=.04)"],
      "results":results,"protocol":"Paired observations per seed/condition; online observations only; labels used only for scoring; no future leakage.",
      "limitations":["Two known discrete regimes","One informative binary probe","Synthetic symmetric noise","Fixed hyperparameters","No action-selection or partially observed state uncertainty"]}

if __name__=="__main__":
    import json
    print(json.dumps(benchmark(),indent=2,sort_keys=True))
