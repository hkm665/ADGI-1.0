"""Multi-regime residual discovery with recurrence and sequential holdout.

Research-only finite categorical transition detector. Existing regimes remain
available as competing explanations, so a return to a previously observed
regime is not mistaken for another novel mechanism.
"""
from collections import defaultdict
import math


class MultiRegimeMechanismDiscovery:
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
        self.train_n = int(candidate_train_events)
        self.validation_n = int(candidate_validation_events)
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
        self.events[event_id] = {
            "event_id": event_id, "event_time": event_time, "state": state,
            "action": action, "next_state": next_state,
        }
        self._rebuild()
        return self.diagnostics()

    def _probability(self, counts, outcome):
        total = sum(counts.values()) + self.prior_alpha * len(self.states)
        return (self.prior_alpha + counts.get(outcome, 0.0)) / total

    def _best_regime(self, regimes, outcome):
        if not regimes:
            return None, 0.0
        scored = [(self._probability(r["counts"], outcome), i)
                  for i, r in enumerate(regimes)]
        probability, index = max(scored, key=lambda item: (item[0], -item[1]))
        return index, probability

    def _rebuild(self):
        ordered = sorted(self.events.values(),
                         key=lambda e: (e["event_time"], e["event_id"]))
        warm = defaultdict(list)
        regimes = defaultdict(list)
        pending = defaultdict(list)
        accepted_at = defaultdict(list)
        statuses = {}

        for event in ordered:
            key = (event["state"], event["action"])
            outcome = event["next_state"]

            if len(warm[key]) < self.warmup_events:
                warm[key].append(event)
                if len(warm[key]) == self.warmup_events:
                    counts = defaultdict(float)
                    for item in warm[key]:
                        counts[item["next_state"]] += 1.0
                    regimes[key].append({
                        "kind": "incumbent", "counts": dict(counts),
                        "accepted_at": warm[key][-1]["event_id"],
                    })
                statuses[event["event_id"]] = "baseline_warmup"
                continue

            regime_index, best_probability = self._best_regime(regimes[key], outcome)
            if regime_index is not None and best_probability >= self.anomaly_threshold:
                statuses[event["event_id"]] = f"known_regime_{regime_index}"
                # A return to any known regime breaks a candidate anomaly run.
                # Otherwise sparse iid noise can accumulate across long periods
                # and eventually masquerade as one persistent new mechanism.
                pending[key] = []
                continue

            statuses[event["event_id"]] = "candidate_pending"
            pool = pending[key]
            pool.append(event)
            required = self.train_n + self.validation_n
            if len(pool) < required:
                continue

            train = pool[:self.train_n]
            valid = pool[self.train_n:required]
            candidate_counts = defaultdict(float)
            for item in train:
                candidate_counts[item["next_state"]] += 1.0

            incumbent_loss = -sum(
                math.log(max(self._best_regime(regimes[key], item["next_state"])[1], 1e-12))
                for item in valid
            ) / len(valid)
            candidate_loss = -sum(
                math.log(max(self._probability(candidate_counts, item["next_state"]), 1e-12))
                for item in valid
            ) / len(valid)
            gain = incumbent_loss - candidate_loss

            if gain >= self.min_gain:
                new_index = len(regimes[key])
                regimes[key].append({
                    "kind": "discovered", "counts": dict(candidate_counts),
                    "accepted_at": valid[-1]["event_id"],
                    "validation_log_loss_gain": gain,
                })
                accepted_at[key].append(valid[-1]["event_id"])
                for item in pool:
                    statuses[item["event_id"]] = f"known_regime_{new_index}"
                pending[key] = []
            else:
                # Keep a suffix to allow a later persistent regime to accumulate.
                pending[key] = pool[-self.train_n:]
                for item in pool[:-self.train_n]:
                    statuses[item["event_id"]] = "candidate_rejected"

        self.regimes = {key: list(value) for key, value in regimes.items()}
        self.pending = {key: list(value) for key, value in pending.items()}
        self.accepted_at = {key: list(value) for key, value in accepted_at.items()}
        self.event_status = statuses
        self.warmup_counts = {key: len(value) for key, value in warm.items()}

    def diagnostics(self):
        regime_rows = []
        for (state, action), regimes in sorted(self.regimes.items(), key=lambda item: repr(item[0])):
            for index, regime in enumerate(regimes):
                regime_rows.append({
                    "state": state, "action": action, "regime_index": index,
                    "kind": regime["kind"], "transition_counts": dict(regime["counts"]),
                    "accepted_at_event": regime["accepted_at"],
                    "validation_log_loss_gain": regime.get("validation_log_loss_gain"),
                })
        return {
            "event_count": len(self.events),
            "baseline_warmup_counts": {
                f"{state}|{action}": count
                for (state, action), count in self.warmup_counts.items()
            },
            "accepted_regimes": regime_rows,
            "candidate_pending_counts": {
                f"{state}|{action}": len(events)
                for (state, action), events in self.pending.items()
            },
            "event_status": dict(self.event_status),
            "scientific_boundary": (
                "finite categorical state-action signatures; residual candidate "
                "discovery with sequential holdout and recurrence among stored regimes"
            ),
        }
