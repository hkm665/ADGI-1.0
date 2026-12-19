"""Multi-regime residual discovery with frozen prototypes and sequential validation.

Research baseline: finite categorical transitions, one independent model per
(state, action) signature. Known regimes are frozen after acceptance, allowing
A->B->A recurrence without overwriting the original regime. Candidate proposals
require a train block and a later validation block.
"""
from collections import defaultdict
import math


class MultiRegimeDiscovery:
    def __init__(self, states, actions, *, prior_alpha=1.0, warmup_events=20,
                 candidate_train_events=12, candidate_validation_events=8,
                 anomaly_probability_threshold=0.15, min_log_loss_gain=0.25,
                 duplicate_js_threshold=0.03, candidate_gap_tolerance=2):
        if not states or not actions:
            raise ValueError("states and actions must be non-empty")
        if prior_alpha <= 0 or warmup_events < 2:
            raise ValueError("invalid prior or warmup")
        if candidate_train_events < 2 or candidate_validation_events < 2:
            raise ValueError("candidate train and validation blocks require >=2 events")
        if not 0 < anomaly_probability_threshold < 1 or min_log_loss_gain < 0:
            raise ValueError("invalid discovery thresholds")
        self.states, self.actions = tuple(states), tuple(actions)
        self.alpha = float(prior_alpha)
        self.warmup_n = int(warmup_events)
        self.train_n, self.valid_n = int(candidate_train_events), int(candidate_validation_events)
        self.anomaly_threshold = float(anomaly_probability_threshold)
        self.min_gain = float(min_log_loss_gain)
        self.duplicate_js_threshold = float(duplicate_js_threshold)
        if candidate_gap_tolerance < 0:
            raise ValueError("candidate gap tolerance must be non-negative")
        self.candidate_gap_tolerance = int(candidate_gap_tolerance)
        self.events = {}
        self._rebuild()

    def add_observation(self, *, event_id, event_time, state, action, next_state):
        if event_id in self.events:
            raise ValueError(f"duplicate event_id: {event_id}")
        if state not in self.states or next_state not in self.states or action not in self.actions:
            raise ValueError("unknown state or action")
        if not isinstance(event_time, (int, float)):
            raise ValueError("event_time must be numeric")
        self.events[event_id] = {"event_id": event_id, "event_time": event_time,
                                 "state": state, "action": action, "next_state": next_state}
        self._rebuild()
        return self.diagnostics()

    def _prob(self, counts, outcome):
        total = sum(counts.values()) + self.alpha * len(self.states)
        return (self.alpha + counts.get(outcome, 0.0)) / total

    def _distribution(self, counts):
        total = sum(counts.values()) + self.alpha * len(self.states)
        return {s: (self.alpha + counts.get(s, 0.0)) / total for s in self.states}

    def _js_distance(self, left, right):
        p, q = self._distribution(left), self._distribution(right)
        m = {s: (p[s] + q[s]) / 2 for s in self.states}
        def kl(x):
            return sum(x[s] * math.log(max(x[s], 1e-15) / max(m[s], 1e-15)) for s in self.states)
        return (kl(p) + kl(q)) / 2

    def _rebuild(self):
        ordered = sorted(self.events.values(), key=lambda e: (e["event_time"], e["event_id"]))
        warm = defaultdict(list)
        regimes = defaultdict(list)
        pending = defaultdict(list)
        pending_gaps = defaultdict(int)
        status, assignments, accepted_at, rejected = {}, {}, {}, defaultdict(int)
        for e in ordered:
            key = (e["state"], e["action"])
            outcome = e["next_state"]
            if len(warm[key]) < self.warmup_n:
                warm[key].append(e)
                status[e["event_id"]] = "baseline_warmup"
                if len(warm[key]) == self.warmup_n:
                    base = defaultdict(float)
                    for item in warm[key]:
                        base[item["next_state"]] += 1.0
                    regimes[key].append({"counts": dict(base), "origin": "baseline",
                                         "accepted_at": warm[key][-1]["event_id"]})
                continue
            if not regimes[key]:
                base = defaultdict(float)
                for x in warm[key]:
                    base[x["next_state"]] += 1.0
                regimes[key].append({"counts": dict(base), "origin": "baseline",
                                     "accepted_at": warm[key][-1]["event_id"]})
            known = regimes[key]
            probs = [self._prob(r["counts"], outcome) for r in known]
            best = max(range(len(probs)), key=probs.__getitem__)
            if probs[best] >= self.anomaly_threshold:
                status[e["event_id"]] = "known_regime"
                assignments[e["event_id"]] = best
                # Keep a short bounded gap for noisy regime shifts, but never
                # concatenate anomalies across arbitrarily long normal periods.
                if pending[key]:
                    pending_gaps[key] += 1
                    if pending_gaps[key] > self.candidate_gap_tolerance:
                        pending[key] = []
                        pending_gaps[key] = 0
                continue
            status[e["event_id"]] = "candidate_pending"
            pending_gaps[key] = 0
            pending[key].append(e)
            pool = pending[key]
            if len(pool) < self.train_n + self.valid_n:
                continue
            train, valid = pool[:self.train_n], pool[self.train_n:self.train_n+self.valid_n]
            candidate = defaultdict(float)
            for x in train:
                candidate[x["next_state"]] += 1.0
            incumbent_loss = -sum(math.log(max(max(self._prob(r["counts"], x["next_state"]) for r in known), 1e-12))
                                  for x in valid) / len(valid)
            candidate_loss = -sum(math.log(max(self._prob(candidate, x["next_state"]), 1e-12))
                                  for x in valid) / len(valid)
            gain = incumbent_loss - candidate_loss
            duplicate = any(self._js_distance(candidate, r["counts"]) < self.duplicate_js_threshold
                            for r in known)
            if gain >= self.min_gain and not duplicate:
                index = len(known)
                known.append({"counts": dict(candidate), "origin": "discovered",
                              "accepted_at": valid[-1]["event_id"]})
                accepted_at[(key, index)] = valid[-1]["event_id"]
                for x in pool:
                    status[x["event_id"]] = "discovered_regime"
                    assignments[x["event_id"]] = index
                pending[key] = []
                pending_gaps[key] = 0
            else:
                rejected[key] += 1
                pending[key] = pool[-self.train_n:]
                pending_gaps[key] = 0
                for x in pool[:-self.train_n]:
                    status[x["event_id"]] = "candidate_rejected"
        self.regimes = {k: list(v) for k, v in regimes.items()}
        self.pending = {k: list(v) for k, v in pending.items()}
        self.event_status, self.assignments = status, assignments
        self.accepted_at, self.rejected = accepted_at, dict(rejected)
        self.warm_counts = {k: len(v) for k, v in warm.items()}

    def diagnostics(self):
        models = []
        for key, entries in self.regimes.items():
            for i, regime in enumerate(entries):
                models.append({"state": key[0], "action": key[1], "regime_index": i,
                               "origin": regime["origin"], "transition_counts": dict(regime["counts"]),
                               "accepted_at_event": regime["accepted_at"]})
        return {
            "event_count": len(self.events),
            "regimes": models,
            "pending_counts": {f"{s}|{a}": len(v) for (s, a), v in self.pending.items()},
            "rejected_candidate_blocks": {f"{s}|{a}": n for (s, a), n in self.rejected.items()},
            "event_status": dict(self.event_status),
            "assignments": dict(self.assignments),
            "scientific_boundary": "frozen categorical regime prototypes; per-signature models; sequential holdout; no shared latent mechanism"
        }
