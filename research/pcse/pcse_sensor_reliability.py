"""Online sensor reliability learning from trusted anchors.

The ledger estimates a categorical sensor confusion matrix with independent
Dirichlet rows. Only high-confidence anchors from explicitly trusted sources
update the posterior. Unanchored and rejected events remain in the immutable
event ledger but are quarantined from learning. Late anchors trigger a
deterministic event-time replay.

This module deliberately does not infer environment regimes. It estimates the
observation channel conditional on externally supplied trusted true-state
anchors; environment inference must consume its posterior predictive channel
separately.
"""
from collections import defaultdict


class OnlineSensorReliability:
    def __init__(self, sensor_id, true_symbols, observed_symbols, *,
                 prior_strength=1.0, trusted_sources=("independent_anchor",),
                 anchor_confidence=0.95):
        self.sensor_id = str(sensor_id)
        self.true_symbols = tuple(true_symbols)
        self.observed_symbols = tuple(observed_symbols)
        if not self.true_symbols or not self.observed_symbols:
            raise ValueError("symbol alphabets must be non-empty")
        if prior_strength <= 0:
            raise ValueError("prior_strength must be positive")
        if not 0 < anchor_confidence <= 1:
            raise ValueError("anchor_confidence must be in (0, 1]")
        self.prior_strength = float(prior_strength)
        self.trusted_sources = frozenset(trusted_sources)
        self.anchor_confidence = float(anchor_confidence)
        self.events = {}
        self.counts = self._empty_counts()
        self.replay_count = 0
        self.quarantined_event_ids = []

    def _empty_counts(self):
        return {t: {o: 0.0 for o in self.observed_symbols}
                for t in self.true_symbols}

    def add_event(self, *, event_id, event_time, observed,
                  anchor_true=None, anchor_confidence=0.0, anchor_source=None):
        if event_id in self.events:
            raise ValueError(f"duplicate event_id: {event_id}")
        if not isinstance(event_time, (int, float)):
            raise ValueError("event_time must be numeric")
        if observed not in self.observed_symbols:
            raise ValueError("unknown observed symbol")
        if anchor_true is not None and anchor_true not in self.true_symbols:
            raise ValueError("unknown anchor true symbol")
        self.events[event_id] = {
            "event_id": str(event_id), "event_time": float(event_time),
            "observed": observed, "anchor_true": anchor_true,
            "anchor_confidence": float(anchor_confidence),
            "anchor_source": anchor_source,
        }
        self._replay()
        return self.diagnostics()

    def _ordered_events(self):
        return sorted(self.events.values(),
                      key=lambda e: (e["event_time"], e["event_id"]))

    def _is_trusted(self, event):
        return (event["anchor_true"] is not None
                and event["anchor_confidence"] >= self.anchor_confidence
                and event["anchor_source"] in self.trusted_sources)

    def _replay(self):
        counts = self._empty_counts()
        quarantined = []
        for event in self._ordered_events():
            if self._is_trusted(event):
                counts[event["anchor_true"]][event["observed"]] += 1.0
            else:
                quarantined.append(event["event_id"])
        self.counts = counts
        self.quarantined_event_ids = quarantined
        self.replay_count += 1

    def posterior_predictive(self, true_symbol):
        if true_symbol not in self.true_symbols:
            raise ValueError("unknown true symbol")
        row = self.counts[true_symbol]
        total = sum(row.values())
        denom = total + self.prior_strength * len(self.observed_symbols)
        return {o: (row[o] + self.prior_strength) / denom
                for o in self.observed_symbols}

    def observation_likelihood(self, true_symbol, observed_symbol):
        if observed_symbol not in self.observed_symbols:
            return 0.0
        return self.posterior_predictive(true_symbol)[observed_symbol]

    def confusion_matrix(self):
        return {t: self.posterior_predictive(t) for t in self.true_symbols}

    def reliability(self):
        matrix = self.confusion_matrix()
        return sum(matrix[t].get(t, 0.0) for t in self.true_symbols) / len(self.true_symbols)

    def diagnostics(self):
        totals = {t: sum(row.values()) for t, row in self.counts.items()}
        return {
            "sensor_id": self.sensor_id,
            "event_count": len(self.events),
            "trusted_anchor_count": int(sum(totals.values())),
            "quarantined_event_ids": list(self.quarantined_event_ids),
            "anchor_counts_by_true_symbol": totals,
            "posterior_confusion_matrix": self.confusion_matrix(),
            "mean_diagonal_reliability": self.reliability(),
            "replay_count": self.replay_count,
            "event_order": [e["event_id"] for e in self._ordered_events()],
            "learning_policy": "trusted anchors only; no self-labeling from sensor predictions",
        }
