"""Online Bayesian transition learning from execution-confirmed state evidence.

This module learns finite transition distributions with Dirichlet-multinomial
updates. Soft state posteriors contribute fractional expected counts; low
confidence and unconfirmed execution are quarantined. Event IDs are immutable
and replay makes delayed arrival deterministic. It is not a full POMDP learner.
"""
from collections import defaultdict


class OnlineTransitionLearner:
    def __init__(self, states, actions, contexts=("default",), prior_alpha=1.0,
                 min_confidence=0.8):
        if not states or not actions or not contexts:
            raise ValueError("states, actions, and contexts must be non-empty")
        if prior_alpha <= 0 or not 0 < min_confidence <= 1:
            raise ValueError("invalid prior or confidence threshold")
        self.states = tuple(states)
        self.actions = tuple(actions)
        self.contexts = tuple(contexts)
        self.prior_alpha = float(prior_alpha)
        self.min_confidence = float(min_confidence)
        self.events = {}
        self.counts = {}
        self._rebuild()

    @staticmethod
    def _validate_posterior(posterior, support, label):
        if set(posterior) != set(support):
            raise ValueError(f"{label} support mismatch")
        if any(v < 0 for v in posterior.values()):
            raise ValueError(f"{label} has negative mass")
        total = sum(posterior.values())
        if abs(total - 1.0) > 1e-8:
            raise ValueError(f"{label} must sum to one")

    def add_transition(self, *, event_id, event_time, context, action,
                       previous_state_posterior, next_state_posterior,
                       state_confidence, execution_status):
        if event_id in self.events:
            raise ValueError(f"duplicate event_id: {event_id}")
        if context not in self.contexts or action not in self.actions:
            raise ValueError("unknown context or action")
        if not isinstance(event_time, (int, float)):
            raise ValueError("event_time must be numeric")
        self._validate_posterior(previous_state_posterior, self.states, "previous state")
        self._validate_posterior(next_state_posterior, self.states, "next state")
        if not 0 <= state_confidence <= 1:
            raise ValueError("state_confidence must be in [0,1]")
        if execution_status not in ("confirmed", "unconfirmed", "failed"):
            raise ValueError("invalid execution_status")
        self.events[event_id] = {
            "event_id": event_id, "event_time": event_time, "context": context,
            "action": action, "previous": dict(previous_state_posterior),
            "next": dict(next_state_posterior), "confidence": float(state_confidence),
            "execution_status": execution_status
        }
        self._rebuild()
        return self.event_diagnostics(event_id)

    def _rebuild(self):
        counts = defaultdict(lambda: defaultdict(float))
        accepted = set()
        quarantined = set()
        for event in sorted(self.events.values(), key=lambda e: (e["event_time"], e["event_id"])):
            if event["execution_status"] != "confirmed" or event["confidence"] < self.min_confidence:
                quarantined.add(event["event_id"])
                continue
            key = (event["context"], event["action"])
            weight = event["confidence"]
            for s0, p0 in event["previous"].items():
                for s1, p1 in event["next"].items():
                    counts[key][(s0, s1)] += weight * p0 * p1
            accepted.add(event["event_id"])
        self.counts = {key: dict(value) for key, value in counts.items()}
        self.accepted_event_ids = accepted
        self.quarantined_event_ids = quarantined

    def predictive_distribution(self, previous_state, action, context="default"):
        if previous_state not in self.states or action not in self.actions or context not in self.contexts:
            raise ValueError("unknown state, action, or context")
        key = (context, action)
        row_counts = self.counts.get(key, {})
        weights = {s1: self.prior_alpha + row_counts.get((previous_state, s1), 0.0)
                   for s1 in self.states}
        total = sum(weights.values())
        return {s: w / total for s, w in weights.items()}

    def event_diagnostics(self, event_id):
        if event_id not in self.events:
            raise KeyError(event_id)
        event = self.events[event_id]
        accepted = event_id in self.accepted_event_ids
        return {"event_id": event_id, "accepted_for_learning": accepted,
                "quarantined": event_id in self.quarantined_event_ids,
                "reason": None if accepted else (
                    "execution_not_confirmed" if event["execution_status"] != "confirmed"
                    else "state_confidence_below_threshold"),
                "accepted_event_count": len(self.accepted_event_ids),
                "quarantined_event_count": len(self.quarantined_event_ids)}

    def diagnostics(self):
        return {"event_count": len(self.events),
                "accepted_event_ids": sorted(self.accepted_event_ids),
                "quarantined_event_ids": sorted(self.quarantined_event_ids),
                "transition_counts": {
                    f"{context}|{action}": {
                        f"{s0}->{s1}": value
                        for (s0, s1), value in counts.items()
                    }
                    for (context, action), counts in self.counts.items()
                },
                "update_semantics": "Dirichlet expected counts from soft state posteriors; replay by event time"}
