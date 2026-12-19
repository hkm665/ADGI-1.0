"""Time-varying categorical sensor reliability with event-time replay.

Research-only. Trusted anchors are external labels; this module does not infer
their validity and never trains from sensor/model predictions. The benchmark
passes its frozen window and CUSUM settings explicitly; constructor defaults
are convenience defaults, not the benchmark protocol.
"""
from collections import deque


class TimeVaryingSensorReliability:
    def __init__(self, sensor_id, true_symbols, observed_symbols, *,
                 window_size=40, prior_strength=1.0,
                 trusted_sources=("independent_anchor",),
                 anchor_confidence=0.95, expected_error_rate=0.05,
                 cusum_drift=0.25, cusum_threshold=8.0):
        self.sensor_id = str(sensor_id)
        self.true_symbols = tuple(true_symbols)
        self.observed_symbols = tuple(observed_symbols)
        if not self.true_symbols or not self.observed_symbols:
            raise ValueError("symbol alphabets must be non-empty")
        if window_size < 2 or prior_strength <= 0:
            raise ValueError("window_size must be >=2 and prior_strength positive")
        if not 0 < anchor_confidence <= 1:
            raise ValueError("anchor_confidence must be in (0,1]")
        if not 0 <= expected_error_rate < 1 or cusum_drift < 0 or cusum_threshold <= 0:
            raise ValueError("invalid change detector configuration")
        self.window_size = int(window_size)
        self.prior_strength = float(prior_strength)
        self.trusted_sources = frozenset(trusted_sources)
        self.anchor_confidence = float(anchor_confidence)
        self.expected_error_rate = float(expected_error_rate)
        self.cusum_drift = float(cusum_drift)
        self.cusum_threshold = float(cusum_threshold)
        self.events = {}
        self.counts = self._empty_counts()
        self.cusum = 0.0
        self.change_points = []
        self.quarantined_event_ids = []
        self.trusted_event_ids = []
        self.replay_count = 0

    def _empty_counts(self):
        return {t: {o: 0.0 for o in self.observed_symbols}
                for t in self.true_symbols}

    def _trusted(self, event):
        return (event["anchor_true"] is not None
                and event["anchor_confidence"] >= self.anchor_confidence
                and event["anchor_source"] in self.trusted_sources)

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

    def _ordered(self):
        return sorted(self.events.values(),
                      key=lambda e: (e["event_time"], e["event_id"]))

    def _replay(self):
        trusted = [e for e in self._ordered() if self._trusted(e)]
        window = trusted[-self.window_size:]
        counts = self._empty_counts()
        for e in window:
            counts[e["anchor_true"]][e["observed"]] += 1.0
        self.counts = counts
        self.trusted_event_ids = [e["event_id"] for e in trusted]
        self.quarantined_event_ids = [
            e["event_id"] for e in self._ordered() if not self._trusted(e)]
        # Recompute CUSUM over the full trusted event-time sequence so late
        # anchors produce exactly the same result as chronological arrival.
        self.cusum = 0.0
        self.change_points = []
        for e in trusted:
            error = float(e["observed"] != e["anchor_true"])
            self.cusum = max(0.0, self.cusum + error
                             - self.expected_error_rate - self.cusum_drift)
            if self.cusum >= self.cusum_threshold:
                self.change_points.append({
                    "event_id": e["event_id"], "event_time": e["event_time"],
                    "cusum": self.cusum,
                })
                self.cusum = 0.0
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

    def temporal_filter_sensor_channels(self, sensor_mode="estimated"):
        """Snapshot adapter in TemporalAttributionFilter.sensor_channels format."""
        return {sensor_mode: {
            truth: self.posterior_predictive(truth) for truth in self.true_symbols
        }}

    def diagnostics(self):
        return {
            "sensor_id": self.sensor_id,
            "event_count": len(self.events),
            "trusted_anchor_count": len(self.trusted_event_ids),
            "window_size": self.window_size,
            "window_event_ids": self.trusted_event_ids[-self.window_size:],
            "quarantined_event_ids": list(self.quarantined_event_ids),
            "window_confusion_counts": self.counts,
            "posterior_confusion_matrix": {
                t: self.posterior_predictive(t) for t in self.true_symbols},
            "cusum": self.cusum,
            "change_points": list(self.change_points),
            "replay_count": self.replay_count,
            "learning_policy": "trusted external anchors only; event-time replay",
        }
