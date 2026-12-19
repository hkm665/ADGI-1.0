"""Finite joint belief filter over candidate mechanism and hidden state."""
from dataclasses import dataclass
from math import log

@dataclass(frozen=True)
class Model:
    name: str
    transitions: dict
    emissions: dict

    def transition(self, state, action):
        return self.transitions[(state, action)]

    def emission(self, state, observation):
        return self.emissions.get(state, {}).get(observation, 0.0)

class JointBeliefFilter:
    def __init__(self, models, states, prior=None):
        self.models={m.name:m for m in models}
        if len(self.models)<2: raise ValueError("need at least two mechanisms")
        self.states=tuple(states)
        raw=prior or {(m,s):1.0 for m in self.models for s in self.states}
        if any(k[0] not in self.models or k[1] not in self.states for k in raw):
            raise ValueError("prior contains unknown mechanism/state")
        self.belief=self._normalize(raw)
        self.version=0

    @staticmethod
    def _normalize(weights):
        total=sum(weights.values())
        if total<=0: raise ValueError("zero probability mass")
        return {k:v/total for k,v in weights.items() if v>0}

    def mechanism_marginal(self):
        out={name:0.0 for name in self.models}
        for (name,_),p in self.belief.items(): out[name]+=p
        return out

    def state_marginal(self):
        out={state:0.0 for state in self.states}
        for (_,state),p in self.belief.items(): out[state]+=p
        return out

    def _outcome_distribution(self, action):
        out={}
        for (name,state),mass in self.belief.items():
            model=self.models[name]
            for nxt,tp in model.transition(state,action).items():
                for obs,op in model.emissions[nxt].items():
                    out[obs]=out.get(obs,0.0)+mass*tp*op
        return out

    def expected_information_gain(self, action):
        prior=self.mechanism_marginal()
        h0=-sum(p*log(p) for p in prior.values() if p>0)
        outcomes=self._outcome_distribution(action)
        expected=0.0
        for obs,p_obs in outcomes.items():
            posterior={}
            for (name,state),mass in self.belief.items():
                model=self.models[name]
                likelihood=sum(tp*model.emission(nxt,obs)
                               for nxt,tp in model.transition(state,action).items())
                posterior[name]=posterior.get(name,0.0)+mass*likelihood
            z=sum(posterior.values())
            if z:
                posterior={k:v/z for k,v in posterior.items() if v>0}
                expected+=p_obs*(-sum(p*log(p) for p in posterior.values() if p>0))
        return max(0.0,h0-expected)

    def choose_action(self, actions, *, costs=None, cost_weight=0.0):
        costs=costs or {}
        scores={a:self.expected_information_gain(a)-cost_weight*costs.get(a,0.0)
                for a in actions}
        if not scores: raise ValueError("at least one action required")
        best=max(scores,key=scores.get)
        return {"action":best,"scores":scores,"information_gain":self.expected_information_gain(best)}

    def update(self, action, observation, *, execution_confirmed):
        if not execution_confirmed:
            return {"diagnosis":"execution_unconfirmed","belief_updated":False,
                    "mechanism_posterior":self.mechanism_marginal(),
                    "state_posterior":self.state_marginal()}
        weights={}
        for (name,state),mass in self.belief.items():
            model=self.models[name]
            for nxt,tp in model.transition(state,action).items():
                likelihood=model.emission(nxt,observation)
                key=(name,nxt)
                weights[key]=weights.get(key,0.0)+mass*tp*likelihood
        if sum(weights.values())<=0:
            return {"diagnosis":"unexplained_observation","belief_updated":False,
                    "mechanism_posterior":self.mechanism_marginal(),
                    "state_posterior":self.state_marginal()}
        self.belief=self._normalize(weights); self.version+=1
        return {"diagnosis":"belief_updated","belief_updated":True,
                "mechanism_posterior":self.mechanism_marginal(),
                "state_posterior":self.state_marginal()}
