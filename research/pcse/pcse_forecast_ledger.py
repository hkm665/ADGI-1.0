"""PCSE forecast ledger with immutable prediction snapshots and one-shot feedback."""
from dataclasses import dataclass
from math import log

@dataclass(frozen=True)
class Dynamics:
    name: str
    transitions: dict
    def predict(self,state,action): return self.transitions[(state,action)]

@dataclass(frozen=True)
class ForecastSnapshot:
    forecast_id: str
    action: object
    state_version: int
    state_belief: dict
    context_belief: dict
    distribution: dict

class StaleForecastError(RuntimeError): pass

class ForecastLedger:
    def __init__(self,dynamics,state_belief,context_prior=None):
        if not dynamics or len({d.name for d in dynamics})!=len(dynamics):
            raise ValueError("dynamics candidates must have unique names")
        self.models={d.name:d for d in dynamics}
        prior=dict(context_prior or {d.name:1. for d in dynamics})
        if set(prior)!=set(self.models) or any(v<0 for v in prior.values()) or sum(prior.values())<=0:
            raise ValueError("invalid context prior")
        self.context_belief=self._norm(prior); self.state_belief=self._norm(state_belief)
        self.version=0; self._next_id=1; self._snapshots={}; self.history=[]
    @staticmethod
    def _norm(values):
        z=float(sum(values.values()))
        if z<=0: raise ValueError("probability mass must be positive")
        return {k:float(v)/z for k,v in values.items()}
    @staticmethod
    def _likelihood(predicted,observed,noise):
        if not 0<=noise<1: raise ValueError("noise must be in [0,1)")
        return 1-noise if predicted==observed else noise
    def predict(self,action):
        distribution={}
        for name,mp in self.context_belief.items():
            for state,sp in self.state_belief.items():
                nxt=self.models[name].predict(state,action)
                distribution[nxt]=distribution.get(nxt,0.)+mp*sp
        fid=f"pcse-f{self._next_id:08d}"; self._next_id+=1
        snap=ForecastSnapshot(fid,action,self.version,dict(self.state_belief),
          dict(self.context_belief),self._norm(distribution))
        self._snapshots[fid]=snap; return snap
    def observe(self,forecast_id,observed_state,*,noise=0.,execution_confirmed=True):
        if forecast_id not in self._snapshots: raise KeyError("unknown or consumed forecast_id")
        snap=self._snapshots[forecast_id]
        if snap.state_version!=self.version:
            raise StaleForecastError(f"forecast version {snap.state_version} is stale; current={self.version}")
        probability=snap.distribution.get(observed_state,0.)
        surprise=None if probability<=0 else -log(probability)
        explained=False
        if execution_confirmed:
            weights={}
            for name,prior in snap.context_belief.items():
                model=self.models[name]; mass=0.
                for old,sp in snap.state_belief.items():
                    mass+=sp*self._likelihood(model.predict(old,snap.action),observed_state,noise)
                weights[name]=prior*mass
            if sum(weights.values())>0:
                self.context_belief=self._norm(weights); next_state={}
                for name,mp in self.context_belief.items():
                    model=self.models[name]
                    for old,sp in snap.state_belief.items():
                        nxt=model.predict(old,snap.action)
                        mass=mp*sp*self._likelihood(nxt,observed_state,noise)
                        next_state[nxt]=next_state.get(nxt,0.)+mass
                self.state_belief=self._norm(next_state); explained=True
            else: self.state_belief={observed_state:1.}
        else: self.state_belief={observed_state:1.}
        del self._snapshots[forecast_id]; self.version+=1
        result={"forecast_id":forecast_id,"predicted_probability":probability,"surprisal":surprise,
          "prediction_supported":probability>0,"execution_confirmed":execution_confirmed,
          "dynamics_updated":bool(execution_confirmed and explained),
          "unexplained_observation":bool(execution_confirmed and not explained),
          "state_belief":dict(self.state_belief),"context_belief":dict(self.context_belief),"version":self.version}
        self.history.append(result); return result
