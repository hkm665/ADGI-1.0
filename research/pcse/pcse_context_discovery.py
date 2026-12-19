"""Residual-driven candidate mechanism discovery without supplied context labels.

The detector learns an incumbent transition model during a warm-up period,
collects persistent low-likelihood outcomes, trains a candidate on one block,
and validates it on later untouched events before activation. A single anomaly
cannot create a mechanism. Finite discrete research baseline only.
"""
from collections import defaultdict
import math


class OnlineMechanismDiscovery:
    def __init__(self, states, actions, *, prior_alpha=1.0, warmup_events=20,
                 candidate_train_events=8, candidate_validation_events=4,
                 anomaly_probability_threshold=0.20, min_log_loss_gain=0.35):
        if not states or not actions:
            raise ValueError("states and actions must be non-empty")
        if prior_alpha <= 0 or warmup_events < 1 or candidate_train_events < 2:
            raise ValueError("invalid prior or sample thresholds")
        if candidate_validation_events < 2:
            raise ValueError("candidate validation requires at least two events")
        if not 0 < anomaly_probability_threshold < 1 or min_log_loss_gain < 0:
            raise ValueError("invalid discovery thresholds")
        self.states, self.actions = tuple(states), tuple(actions)
        self.prior_alpha = float(prior_alpha)
        self.warmup_events = int(warmup_events)
        self.train_n, self.validation_n = int(candidate_train_events), int(candidate_validation_events)
        self.anomaly_threshold = float(anomaly_probability_threshold)
        self.min_gain = float(min_log_loss_gain)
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

    def _distribution(self, counts, key, outcome):
        row = counts.get(key, {})
        total = sum(row.values()) + self.prior_alpha * len(self.states)
        return (self.prior_alpha + row.get(outcome, 0.0)) / total

    def _rebuild(self):
        ordered = sorted(self.events.values(), key=lambda e: (e["event_time"], e["event_id"]))
        baseline = defaultdict(lambda: defaultdict(float))
        warm = defaultdict(list)
        pending = defaultdict(list)
        candidates = {}
        accepted_at = {}
        statuses = {}
        for e in ordered:
            key = (e["state"], e["action"])
            outcome = e["next_state"]
            if len(warm[key]) < self.warmup_events:
                warm[key].append(e)
                baseline[key][outcome] += 1.0
                statuses[e["event_id"]] = "baseline_warmup"
                continue
            if key in candidates:
                prob = self._distribution(candidates[key], key, outcome)
                statuses[e["event_id"]] = "candidate_context" if prob >= self.anomaly_threshold else "incumbent_context"
                continue
            p_base = self._distribution(baseline, key, outcome)
            if p_base <= self.anomaly_threshold:
                pending[key].append(e)
                statuses[e["event_id"]] = "candidate_pending"
            else:
                baseline[key][outcome] += 1.0
                statuses[e["event_id"]] = "incumbent_context"
            pool = pending[key]
            if key not in candidates and len(pool) >= self.train_n + self.validation_n:
                train, valid = pool[:self.train_n], pool[self.train_n:self.train_n + self.validation_n]
                candidate = defaultdict(float)
                for item in train:
                    candidate[item["next_state"]] += 1.0
                base_loss = -sum(math.log(max(self._distribution(baseline, key, x["next_state"]), 1e-12))
                                for x in valid) / len(valid)
                candidate_loss = -sum(math.log(max(self._distribution({key: candidate}, key, x["next_state"]), 1e-12))
                                      for x in valid) / len(valid)
                gain = base_loss - candidate_loss
                if gain >= self.min_gain:
                    candidates[key] = candidate
                    accepted_at[key] = valid[-1]["event_id"]
                    for item in pool:
                        statuses[item["event_id"]] = "candidate_context"
                else:
                    # Reject this block and retain only the newest half, so a
                    # later persistent regime can still be tested independently.
                    pending[key] = pool[-self.train_n:]
                    for item in pool[:-self.train_n]:
                        statuses[item["event_id"]] = "candidate_rejected"
        self.baseline_counts = {k: dict(v) for k, v in baseline.items()}
        self.pending = {k: list(v) for k, v in pending.items()}
        self.candidate_counts = {k: dict(v) for k, v in candidates.items()}
        self.accepted_at = accepted_at
        self.event_status = statuses
        self.warmup_counts = {k: len(v) for k, v in warm.items()}

    def diagnostics(self):
        return {
            "event_count": len(self.events),
            "baseline_warmup_counts": {f"{s}|{a}": n for (s, a), n in self.warmup_counts.items()},
            "candidate_pending_counts": {f"{s}|{a}": len(v) for (s, a), v in self.pending.items()},
            "accepted_mechanisms": [
                {"state": key[0], "action": key[1],
                 "transition_counts": dict(counts), "accepted_at_event": self.accepted_at[key]}
                for key, counts in self.candidate_counts.items()
            ],
            "event_status": dict(self.event_status),
            "scientific_boundary": "unsupervised residual candidate proposal with sequential holdout; finite categorical transitions"
        }
