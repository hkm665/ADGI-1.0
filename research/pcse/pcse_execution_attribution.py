"""Execution-aware belief attribution and conservative unknown-response proposals.

The filter is deliberately finite and explicit: it compares candidate world
mechanisms and a one-step execution channel. It does not claim that telemetry
can always identify the cause; observationally equivalent causes remain
ambiguous. Unknown response signatures are proposals only, never auto-activated.
"""
from collections import defaultdict

class ExecutionAwareFilter:
    def __init__(self, models, states, execution_modes, mode_priors,
                 report_likelihoods, prior=None):
        self.models={m.name:m for m in models}
        self.states=tuple(states)
        self.execution_modes={k:dict(v) for k,v in execution_modes.items()}
        self.mode_priors=dict(mode_priors)
        self.report_likelihoods={k:dict(v) for k,v in report_likelihoods.items()}
        if len(self.models)<2 or not self.execution_modes:
            raise ValueError("need multiple mechanisms and execution modes")
        if set(self.execution_modes)!=set(self.mode_priors):
            raise ValueError("execution mode priors must cover all modes")
        if abs(sum(self.mode_priors.values())-1.0)>1e-9:
            raise ValueError("execution mode priors must sum to one")
        raw=prior if prior is not None else {
            (m,s,e):self.mode_priors[e]
            for m in self.models for s in self.states for e in self.execution_modes
        }
        self.belief=self._normalize(raw)
        self.version=0

    @staticmethod
    def _normalize(weights):
        total=sum(weights.values())
        if total<=0: raise ValueError("zero probability mass")
        return {k:v/total for k,v in weights.items() if v>0}

    def marginals(self):
        out={"mechanism":defaultdict(float),"state":defaultdict(float),
             "execution_mode":defaultdict(float)}
        for (m,s,e),p in self.belief.items():
            out["mechanism"][m]+=p
            out["state"][s]+=p
            out["execution_mode"][e]+=p
        return {k:dict(v) for k,v in out.items()}

    def update(self, commanded_action, observation, execution_report):
        prior_mode_mass=self.marginals()["execution_mode"]
        weights={}
        for (name,state,mode),mass in self.belief.items():
            model=self.models[name]
            actual=self.execution_modes[mode].get(commanded_action,commanded_action)
            report_p=self.report_likelihoods[mode].get(execution_report,0.0)
            if report_p<=0: continue
            for nxt,tp in model.transition(state,actual).items():
                likelihood=model.emission(nxt,observation)
                key=(name,nxt,mode)
                weights[key]=weights.get(key,0.0)+mass*report_p*tp*likelihood
        if sum(weights.values())<=0:
            # Preserve the world belief, but use execution telemetry alone to
            # determine whether the commanded action probably ran normally.
            telemetry={}
            for (name,state,mode),mass in self.belief.items():
                p_report=self.report_likelihoods[mode].get(execution_report,0.0)
                telemetry[mode]=telemetry.get(mode,0.0)+mass*p_report
            total=sum(telemetry.values())
            telemetry={k:v/total for k,v in telemetry.items()} if total else {}
            if telemetry:
                mode=max(telemetry,key=telemetry.get)
                confidence=telemetry[mode]
                prior_p=prior_mode_mass.get(mode,0.0)
                prior_odds=prior_p/max(1e-15,1.0-prior_p)
                post_odds=confidence/max(1e-15,1.0-confidence)
                bf=post_odds/max(1e-15,prior_odds)
            else:
                mode=None; confidence=0.0; bf=0.0
            if mode=="normal" and confidence>=0.8 and bf>=4.0:
                diagnosis="normal_execution_but_observation_unexplained"
            elif mode not in (None,"normal") and confidence>=0.8 and bf>=4.0:
                diagnosis="execution_fault_evidence_but_observation_unexplained"
            else:
                diagnosis="unexplained_or_sensor_conflict"
            return {"diagnosis":diagnosis,"belief_updated":False,
                    "posterior":self.marginals(),
                    "telemetry_only_execution_posterior":telemetry,
                    "execution_mode_bayes_factor":bf,
                    "reason":"No candidate mechanism × execution mode explains the observation; execution telemetry is evaluated separately and the world belief is preserved."}
        self.belief=self._normalize(weights); self.version+=1
        posterior=self.marginals()
        mode=max(posterior["execution_mode"],key=posterior["execution_mode"].get)
        confidence=posterior["execution_mode"][mode]
        prior_p=prior_mode_mass.get(mode,0.0)
        prior_odds=prior_p/max(1e-15,1.0-prior_p)
        posterior_odds=confidence/max(1e-15,1.0-confidence)
        bayes_factor=posterior_odds/max(1e-15,prior_odds)
        # High posterior inherited from a strong prior is not event evidence.
        if mode!="normal" and confidence>=0.8 and bayes_factor>=4.0:
            diagnosis="execution_fault_likely"
        elif mode=="normal" and confidence>=0.8 and bayes_factor>=4.0:
            diagnosis="execution_consistent"
        else:
            diagnosis="cause_ambiguous"
        return {"diagnosis":diagnosis,"belief_updated":True,
                "execution_mode":mode,"execution_mode_confidence":confidence,
                "execution_mode_bayes_factor":bayes_factor,
                "posterior":posterior,"state_version":self.version}

class UnknownResponseProposer:
    """Collect confirmed residuals and propose a held-out-validated signature."""
    def __init__(self, min_records=4, min_contexts=2):
        if min_records<2 or min_contexts<1: raise ValueError("invalid proposal thresholds")
        self.min_records=min_records
        self.min_contexts=min_contexts
        self.records=[]
        self.trial_ids=set()

    def add(self, *, trial_id, state, action, observation,
            execution_status, feedback_confirmed):
        if trial_id in self.trial_ids: raise ValueError("duplicate trial_id")
        self.trial_ids.add(trial_id)
        if execution_status!="executed" or not feedback_confirmed:
            return {"accepted":False,"reason":"requires confirmed executed action"}
        self.records.append((state,action,observation))
        return {"accepted":True,"record_count":len(self.records)}

    def propose(self):
        groups=defaultdict(list)
        for state,action,obs in self.records:
            groups[(state,action)].append(obs)
        if len(self.records)<self.min_records or len(groups)<self.min_contexts:
            return {"status":"insufficient_evidence","candidate":None,
                    "record_count":len(self.records),"context_count":len(groups)}
        signature={}
        validation=[]
        for context,observations in sorted(groups.items()):
            if len(observations)<2:
                return {"status":"insufficient_per_context_replication","candidate":None,
                        "context":context}
            train=observations[::2]
            heldout=observations[1::2]
            if len(heldout)==0 or len(set(train))!=1 or any(x!=train[0] for x in heldout):
                return {"status":"heldout_validation_failed","candidate":None,
                        "context":context}
            signature[f"{context[0]}::{context[1]}"]=train[0]
            validation.append({"context":context,"heldout_count":len(heldout),
                               "passed":True})
        return {"status":"candidate_proposed_not_activated",
                "candidate":{"kind":"empirical_state_action_response_signature",
                             "signature":signature,"training_contexts":len(signature)},
                "heldout_validation":validation,
                "activation_requires_independent_review":True}
