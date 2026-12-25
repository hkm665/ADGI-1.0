"""Window-proposed, sequentially validated categorical regime discovery.

Unlike the anomaly-only v1 detector, proposals are generated from rolling
observation windows regardless of whether individual outcomes are rare. A
training block proposes a categorical transition model; a later proposal-check
block must show an initial predictive gain; only subsequent observations
contribute to the final sequential log-likelihood evidence. Accepted prototypes
are frozen and can be reused on regime recurrence.
"""
from collections import defaultdict
import math


class WindowedSequentialRegimeDiscovery:
    def __init__(self, states, actions, *, prior_alpha=1.0, warmup_events=30,
                 candidate_train_events=8, proposal_check_events=4,
                 proposal_window_events=12, min_proposal_gain=0.08,
                 min_js_distance=0.08, evidence_threshold=math.log(100.0),
                 validation_horizon=30):
        if not states or not actions:
            raise ValueError("states and actions must be non-empty")
        if prior_alpha <= 0 or warmup_events < 2:
            raise ValueError("invalid prior or warmup")
        if candidate_train_events < 2 or proposal_check_events < 2:
            raise ValueError("candidate train and proposal check require >=2 events")
        if proposal_window_events < candidate_train_events + proposal_check_events:
            raise ValueError("proposal window must fit train and check blocks")
        if min_proposal_gain < 0 or min_js_distance < 0 or evidence_threshold <= 0:
            raise ValueError("invalid proposal or evidence threshold")
        if validation_horizon < 2:
            raise ValueError("validation horizon must be >=2")
        self.states, self.actions = tuple(states), tuple(actions)
        self.alpha = float(prior_alpha)
        self.warmup_n = int(warmup_events)
        self.train_n, self.check_n = int(candidate_train_events), int(proposal_check_events)
        self.window_n = int(proposal_window_events)
        self.min_gain, self.min_js = float(min_proposal_gain), float(min_js_distance)
        self.evidence_threshold = float(evidence_threshold)
        self.validation_horizon = int(validation_horizon)
        self.events = {}
        self._rebuild()

    def add_observation(self, *, event_id, event_time, state, action, next_state):
        return self.add_observations([{"event_id": event_id, "event_time": event_time,
                                       "state": state, "action": action,
                                       "next_state": next_state}])

    def add_observations(self, observations):
        batch, seen, normalized = list(observations), set(self.events), []
        for item in batch:
            event_id = item["event_id"]
            if event_id in seen:
                raise ValueError(f"duplicate event_id: {event_id}")
            seen.add(event_id)
            state, action, next_state, event_time = (
                item["state"], item["action"], item["next_state"], item["event_time"])
            if state not in self.states or next_state not in self.states or action not in self.actions:
                raise ValueError("unknown state or action")
            if not isinstance(event_time, (int, float)):
                raise ValueError("event_time must be numeric")
            normalized.append({"event_id": event_id, "event_time": event_time,
                               "state": state, "action": action, "next_state": next_state})
        self.events.update({x["event_id"]: x for x in normalized})
        self._rebuild()
        return self.diagnostics()

    def _prob(self, counts, outcome):
        total = sum(counts.values()) + self.alpha * len(self.states)
        return (self.alpha + counts.get(outcome, 0.0)) / total

    def _distribution(self, counts):
        total = sum(counts.values()) + self.alpha * len(self.states)
        return {s: (self.alpha + counts.get(s, 0.0)) / total for s in self.states}

    def _js(self, left, right):
        p, q = self._distribution(left), self._distribution(right)
        m = {s: (p[s] + q[s]) / 2 for s in self.states}
        def kl(x):
            return sum(x[s] * math.log(max(x[s], 1e-15) / max(m[s], 1e-15))
                       for s in self.states)
        return (kl(p) + kl(q)) / 2

    def _rebuild(self):
        ordered = sorted(self.events.values(), key=lambda e: (e["event_time"], e["event_id"]))
        warm, history, regimes, active = defaultdict(list), defaultdict(list), defaultdict(list), {}
        status, assignments, evidence_trace, rejected = {}, {}, {}, defaultdict(int)
        for e in ordered:
            key, outcome = (e["state"], e["action"]), e["next_state"]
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
            history[key].append(e)
            candidate = active.get(key)
            if candidate is not None:
                incumbent_prob = max(self._prob(r["counts"], outcome) for r in known)
                candidate_prob = self._prob(candidate["counts"], outcome)
                candidate["evidence"] += (
                    math.log(max(candidate_prob, 1e-15))
                    - math.log(max(incumbent_prob, 1e-15)))
                candidate["validation_events"].append(e)
                evidence_trace[e["event_id"]] = candidate["evidence"]
                status[e["event_id"]] = "candidate_validating"
                if candidate["evidence"] >= self.evidence_threshold:
                    index = len(known)
                    known.append({"counts": dict(candidate["counts"]), "origin": "discovered",
                                  "accepted_at": e["event_id"]})
                    for item in candidate["training_events"] + candidate["proposal_events"] + candidate["validation_events"]:
                        status[item["event_id"]] = "discovered_regime"
                        assignments[item["event_id"]] = index
                    active.pop(key, None)
                elif len(candidate["validation_events"]) >= self.validation_horizon:
                    rejected[key] += 1
                    active.pop(key, None)
                continue

            window = history[key][-self.window_n:]
            if len(window) >= self.train_n + self.check_n:
                training = window[:self.train_n]
                check = window[self.train_n:self.train_n + self.check_n]
                counts = defaultdict(float)
                for item in training:
                    counts[item["next_state"]] += 1.0
                incumbent_loss = -sum(
                    math.log(max(max(self._prob(r["counts"], x["next_state"]) for r in known), 1e-15))
                    for x in check) / len(check)
                candidate_loss = -sum(
                    math.log(max(self._prob(counts, x["next_state"]), 1e-15))
                    for x in check) / len(check)
                gain = incumbent_loss - candidate_loss
                nearest_js = min(self._js(counts, r["counts"]) for r in known)
                if gain >= self.min_gain and nearest_js >= self.min_js:
                    active[key] = {"counts": dict(counts), "training_events": list(training),
                                   "proposal_events": list(check), "validation_events": [],
                                   "evidence": 0.0, "proposal_gain": gain,
                                   "proposal_js": nearest_js}
                    status[e["event_id"]] = "candidate_proposed"
                    continue

            best = max(range(len(known)),
                       key=lambda i: self._prob(known[i]["counts"], outcome))
            assignments[e["event_id"]] = best
            status[e["event_id"]] = "known_regime"

        self.regimes = {k: list(v) for k, v in regimes.items()}
        self.active = active
        self.event_status, self.assignments = status, assignments
        self.evidence_trace, self.rejected = evidence_trace, dict(rejected)

    def diagnostics(self):
        models = []
        for key, entries in self.regimes.items():
            for i, regime in enumerate(entries):
                models.append({"state": key[0], "action": key[1], "regime_index": i,
                               "origin": regime["origin"],
                               "transition_counts": dict(regime["counts"]),
                               "accepted_at_event": regime["accepted_at"]})
        candidates = []
        for key, c in self.active.items():
            candidates.append({"state": key[0], "action": key[1],
                               "evidence": c["evidence"],
                               "evidence_threshold": self.evidence_threshold,
                               "proposal_gain": c["proposal_gain"],
                               "proposal_js": c["proposal_js"],
                               "validation_count": len(c["validation_events"])})
        return {"event_count": len(self.events), "regimes": models,
                "active_candidates": candidates,
                "rejected_candidates": {f"{s}|{a}": n for (s, a), n in self.rejected.items()},
                "event_status": dict(self.event_status),
                "assignments": dict(self.assignments),
                "evidence_trace": dict(self.evidence_trace),
                "scientific_boundary": "finite categorical transitions; rolling-window proposal, independent sequential validation; frozen prototypes"}
