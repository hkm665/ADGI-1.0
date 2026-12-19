"""Sequential evidence regime discovery (research prototype).

Candidate regimes are proposed from a bounded event-time window of residual
observations. After training, every subsequent observation contributes a
log-likelihood ratio against the best accepted regime. A one-sided CUSUM
accumulator supports intermittent noise while allowing contradictory evidence
to reset accumulated support. Accepted prototypes remain frozen for recurrence.
"""
from collections import defaultdict
import math


class SequentialRegimeDiscovery:
    def __init__(self, states, actions, *, prior_alpha=1.0, warmup_events=30,
                 candidate_train_events=12, candidate_window_events=30,
                 anomaly_probability_threshold=0.15,
                 evidence_threshold=math.log(100.0)):
        if not states or not actions:
            raise ValueError("states and actions must be non-empty")
        if prior_alpha <= 0 or warmup_events < 2 or candidate_train_events < 2:
            raise ValueError("invalid prior, warmup, or candidate training size")
        if candidate_window_events < candidate_train_events:
            raise ValueError("candidate window must fit training block")
        if not 0 < anomaly_probability_threshold < 1 or evidence_threshold <= 0:
            raise ValueError("invalid probability or evidence threshold")
        self.states, self.actions = tuple(states), tuple(actions)
        self.alpha = float(prior_alpha)
        self.warmup_n = int(warmup_events)
        self.train_n = int(candidate_train_events)
        self.window_n = int(candidate_window_events)
        self.anomaly_threshold = float(anomaly_probability_threshold)
        self.evidence_threshold = float(evidence_threshold)
        self.events = {}
        self._rebuild()

    def add_observation(self, *, event_id, event_time, state, action, next_state):
        return self.add_observations([{"event_id": event_id, "event_time": event_time,
                                       "state": state, "action": action,
                                       "next_state": next_state}])

    def add_observations(self, observations):
        """Atomically ingest a batch and replay once; event-time order is canonical."""
        batch = list(observations)
        seen = set(self.events)
        normalized = []
        for item in batch:
            event_id = item["event_id"]
            if event_id in seen:
                raise ValueError(f"duplicate event_id: {event_id}")
            seen.add(event_id)
            state, action, next_state = item["state"], item["action"], item["next_state"]
            event_time = item["event_time"]
            if state not in self.states or next_state not in self.states or action not in self.actions:
                raise ValueError("unknown state or action")
            if not isinstance(event_time, (int, float)):
                raise ValueError("event_time must be numeric")
            normalized.append({"event_id": event_id, "event_time": event_time,
                               "state": state, "action": action, "next_state": next_state})
        self.events.update({item["event_id"]: item for item in normalized})
        self._rebuild()
        return self.diagnostics()

    def _prob(self, counts, outcome):
        total = sum(counts.values()) + self.alpha * len(self.states)
        return (self.alpha + counts.get(outcome, 0.0)) / total

    def _rebuild(self):
        ordered = sorted(self.events.values(), key=lambda e: (e["event_time"], e["event_id"]))
        warm, regimes, pending, active = defaultdict(list), defaultdict(list), defaultdict(list), {}
        status, assignments, evidence_trace = {}, {}, {}
        for e in ordered:
            key = (e["state"], e["action"])
            outcome = e["next_state"]
            if len(warm[key]) < self.warmup_n:
                warm[key].append(e)
                status[e["event_id"]] = "baseline_warmup"
                if len(warm[key]) == self.warmup_n:
                    counts = defaultdict(float)
                    for item in warm[key]:
                        counts[item["next_state"]] += 1.0
                    regimes[key].append({"counts": dict(counts), "origin": "baseline",
                                         "accepted_at": warm[key][-1]["event_id"]})
                continue
            if not regimes[key]:
                counts = defaultdict(float)
                for item in warm[key]:
                    counts[item["next_state"]] += 1.0
                regimes[key].append({"counts": dict(counts), "origin": "baseline",
                                     "accepted_at": warm[key][-1]["event_id"]})

            known = regimes[key]
            known_prob = max(self._prob(r["counts"], outcome) for r in known)
            candidate = active.get(key)
            if candidate is not None:
                candidate_prob = self._prob(candidate["counts"], outcome)
                increment = math.log(max(candidate_prob, 1e-15)) - math.log(max(known_prob, 1e-15))
                candidate["evidence"] = max(0.0, candidate["evidence"] + increment)
                candidate["validation_events"].append(e)
                evidence_trace[e["event_id"]] = candidate["evidence"]
                status[e["event_id"]] = "candidate_validating"
                if candidate["evidence"] >= self.evidence_threshold:
                    index = len(known)
                    known.append({"counts": dict(candidate["counts"]), "origin": "discovered",
                                  "accepted_at": e["event_id"]})
                    for item in candidate["training_events"] + candidate["validation_events"]:
                        status[item["event_id"]] = "discovered_regime"
                        assignments[item["event_id"]] = index
                    active.pop(key, None)
                    pending[key] = []
                continue

            if known_prob >= self.anomaly_threshold:
                status[e["event_id"]] = "known_regime"
                best = max(range(len(known)),
                           key=lambda i: self._prob(known[i]["counts"], outcome))
                assignments[e["event_id"]] = best
                continue

            pending[key] = [x for x in pending[key]
                            if e["event_time"] - x["event_time"] < self.window_n]
            pending[key].append(e)
            status[e["event_id"]] = "candidate_pending"
            if len(pending[key]) >= self.train_n:
                training = pending[key][-self.train_n:]
                counts = defaultdict(float)
                for item in training:
                    counts[item["next_state"]] += 1.0
                active[key] = {"counts": dict(counts), "training_events": list(training),
                               "validation_events": [], "evidence": 0.0,
                               "started_at": e["event_id"]}
                for item in training:
                    status[item["event_id"]] = "candidate_training"
                pending[key] = []

        self.regimes = {k: list(v) for k, v in regimes.items()}
        self.pending = {k: list(v) for k, v in pending.items()}
        self.active = active
        self.event_status, self.assignments = status, assignments
        self.evidence_trace = evidence_trace
        self.warm_counts = {k: len(v) for k, v in warm.items()}

    def diagnostics(self):
        models = []
        for key, entries in self.regimes.items():
            for i, regime in enumerate(entries):
                models.append({"state": key[0], "action": key[1], "regime_index": i,
                               "origin": regime["origin"],
                               "transition_counts": dict(regime["counts"]),
                               "accepted_at_event": regime["accepted_at"]})
        active = []
        for key, candidate in self.active.items():
            active.append({"state": key[0], "action": key[1],
                           "evidence": candidate["evidence"],
                           "evidence_threshold": self.evidence_threshold,
                           "training_count": len(candidate["training_events"]),
                           "validation_count": len(candidate["validation_events"])})
        return {"event_count": len(self.events), "regimes": models,
                "active_candidates": active,
                "pending_counts": {f"{s}|{a}": len(v) for (s, a), v in self.pending.items()},
                "event_status": dict(self.event_status),
                "assignments": dict(self.assignments),
                "evidence_trace": dict(self.evidence_trace),
                "scientific_boundary": "finite categorical transitions; frozen candidate prototypes; one-sided CUSUM evidence; synthetic research prototype"}
