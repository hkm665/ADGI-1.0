"""Action-aware multi-state PCSE diagnostics (finite discrete research prototype)."""
from dataclasses import dataclass
from math import log

@dataclass(frozen=True)
class Transition:
    state: str
    action: str
    next_state: str

@dataclass(frozen=True)
class Mechanism:
    name: str
    transitions: dict
    def step(self,state,action):
        key=(state,action)
        if key not in self.transitions: raise KeyError(f"undefined transition {key}")
        return self.transitions[key]

class ActionAwarePCSE:
    def __init__(self,mechanisms,initial_state,prior=None):
        self.models={m.name:m for m in mechanisms}
        if len(self.models)<2: raise ValueError("at least two candidate mechanisms required")
        p=prior or {n:1. for n in self.models}
        if set(p)!=set(self.models) or any(v<0 for v in p.values()) or sum(p.values())<=0:
            raise ValueError("invalid prior")
        self.posterior=self._norm(p); self.state=initial_state; self.version=0
    @staticmethod
    def _norm(p):
        z=sum(p.values())
        if z<=0: raise ValueError("zero probability mass")
        return {k:v/z for k,v in p.items()}
    def predict(self,actions):
        result={}
        for action in actions:
            dist={}
            for name,mass in self.posterior.items():
                if mass <= 0:
                    continue
                nxt=self.models[name].step(self.state,action)
                dist[nxt]=dist.get(nxt,0.)+mass
            result[action]=dist
        return result
    def information_gain(self,action):
        dist=self.predict([action])[action]
        prior_entropy=-sum(p*log(p) for p in self.posterior.values() if p>0)
        expected=0.
        for outcome,p_out in dist.items():
            post={name:mass for name,mass in self.posterior.items()
                  if self.models[name].step(self.state,action)==outcome}
            post=self._norm(post)
            expected+=p_out*(-sum(p*log(p) for p in post.values() if p>0))
        return max(0.,prior_entropy-expected)
    def choose_probe(self,actions):
        scores={a:self.information_gain(a) for a in actions}
        return {"action":max(scores,key=scores.get),"information_gain":max(scores.values()),"scores":scores}
    def observe(self,action,observed_state,*,execution_confirmed=True,noise=0.):
        if not 0<=noise<1: raise ValueError("noise must be in [0,1)")
        predictions={n:m.step(self.state,action) for n,m in self.models.items()}
        supported=[n for n,s in predictions.items() if s==observed_state]
        if not execution_confirmed:
            self.state=observed_state; self.version+=1
            return {"diagnosis":"execution_unconfirmed","dynamics_updated":False,
                    "posterior":dict(self.posterior),"predictions":predictions}
        weights={}
        for n,p in self.posterior.items():
            likelihood=(1-noise) if predictions[n]==observed_state else noise
            weights[n]=p*likelihood
        if sum(weights.values())==0:
            self.state=observed_state; self.version+=1
            return {"diagnosis":"unexplained_observation","dynamics_updated":False,
                    "posterior":dict(self.posterior),"predictions":predictions}
        self.posterior=self._norm(weights); self.state=observed_state; self.version+=1
        diagnosis="mechanism_disagreement" if len(supported)<len(self.models) else "all_mechanisms_agree"
        return {"diagnosis":diagnosis,"dynamics_updated":True,"posterior":dict(self.posterior),
                "predictions":predictions,"supported_mechanisms":supported}

def demo_mechanisms():
    # Probe distinguishes A/B at state s; wait is uninformative; advance exposes a
    # state-dependent prediction whose mismatch can indicate a bad state estimate.
    a=Mechanism("A",{("s","probe"):"red",("s","wait"):"s",("s","advance"):"x",
                    ("x","probe"):"red",("x","wait"):"x",("x","advance"):"done"})
    b=Mechanism("B",{("s","probe"):"blue",("s","wait"):"s",("s","advance"):"y",
                    ("y","probe"):"blue",("y","wait"):"y",("y","advance"):"done"})
    return [a,b]
