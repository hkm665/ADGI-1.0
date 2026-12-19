"""Event-time replay and multi-step attribution under latent execution/sensor faults.

Each feedback is an immutable event keyed by event_id and ordered by event_time.
A late event triggers deterministic replay from the initial prior. The posterior
jointly tracks mechanism, hidden state, execution mode, and sensor mode.
This is a finite discrete research baseline, not a production event store.
"""
from collections import defaultdict


class TemporalAttributionFilter:
    def __init__(self, models, states, execution_modes, sensor_modes,
                 execution_prior, sensor_prior, mechanism_prior=None,
                 mechanism_switch=None, execution_switch=None,
                 sensor_switch=None, telemetry=None, sensor_channels=None,
                 initial_state_prior=None):
        self.models = {m["name"]: m for m in models}
        self.states = tuple(states)
        self.execution_modes = {k: dict(v) for k, v in execution_modes.items()}
        self.sensor_modes = tuple(sensor_modes)
        self.execution_prior = dict(execution_prior)
        self.sensor_prior = dict(sensor_prior)
        self.mechanism_switch = mechanism_switch or self._identity(self.models)
        self.execution_switch = execution_switch or self._identity(self.execution_modes)
        self.sensor_switch = sensor_switch or self._identity(self.sensor_modes)
        self.telemetry = telemetry or {}
        self.sensor_channels = sensor_channels or {}
        self.initial_state_prior = initial_state_prior or {s: 1 / len(self.states) for s in self.states}
        self.initial_mechanism_prior = mechanism_prior or {m: 1 / len(self.models) for m in self.models}
        self._validate()
        self.initial_belief = {
            (m, s, e, q): self.initial_mechanism_prior[m] * self.initial_state_prior[s]
                         * self.execution_prior[e] * self.sensor_prior[q]
            for m in self.models for s in self.states
            for e in self.execution_modes for q in self.sensor_modes
        }
        self.events = {}
        self.belief = self._normalize(self.initial_belief)
        self.replay_count = 0

    @staticmethod
    def _identity(keys):
        names = tuple(keys)
        return {k: {j: float(k == j) for j in names} for k in names}

    @staticmethod
    def _normalize(weights):
        z = sum(weights.values())
        if z <= 0:
            raise ValueError("zero probability mass")
        return {k: v / z for k, v in weights.items() if v > 0}

    @staticmethod
    def _check_distribution(d, label):
        if not d or any(v < 0 for v in d.values()) or abs(sum(d.values()) - 1) > 1e-8:
            raise ValueError(f"{label} must be a probability distribution")

    def _validate(self):
        for label, d in (("execution_prior", self.execution_prior),
                         ("sensor_prior", self.sensor_prior),
                         ("mechanism_prior", self.initial_mechanism_prior),
                         ("initial_state_prior", self.initial_state_prior)):
            self._check_distribution(d, label)
        if set(self.execution_prior) != set(self.execution_modes):
            raise ValueError("execution prior/mode keys differ")
        if set(self.sensor_prior) != set(self.sensor_modes):
            raise ValueError("sensor prior/mode keys differ")
        for family, matrix, keys in (
            ("mechanism", self.mechanism_switch, self.models),
            ("execution", self.execution_switch, self.execution_modes),
            ("sensor", self.sensor_switch, self.sensor_modes)):
            if set(matrix) != set(keys):
                raise ValueError(f"{family} switch matrix rows incomplete")
            for row in matrix.values():
                if set(row) != set(keys):
                    raise ValueError(f"{family} switch matrix columns incomplete")
                self._check_distribution(row, f"{family} switch row")

    def _marginals(self, belief):
        out = {k: defaultdict(float) for k in ("mechanism", "state", "execution_mode", "sensor_mode")}
        for (m, s, e, q), p in belief.items():
            out["mechanism"][m] += p
            out["state"][s] += p
            out["execution_mode"][e] += p
            out["sensor_mode"][q] += p
        return {k: dict(v) for k, v in out.items()}

    def marginals(self):
        return self._marginals(self.belief)

    def add_feedback(self, *, event_id, event_time, commanded_action,
                     observation=None, execution_report=None, sensor_channels=None):
        if event_id in self.events:
            raise ValueError(f"duplicate event_id: {event_id}")
        if not isinstance(event_time, (int, float)):
            raise ValueError("event_time must be numeric")
        self.events[event_id] = {
            "event_id": event_id, "event_time": event_time,
            "commanded_action": commanded_action, "observation": observation,
            "execution_report": execution_report,
            "sensor_channels": sensor_channels
        }
        self._replay()
        return {"event_count": len(self.events), "replay_count": self.replay_count,
                "event_order": [e["event_id"] for e in self._ordered_events()],
                "posterior": self.marginals()}

    def _ordered_events(self):
        return sorted(self.events.values(), key=lambda e: (e["event_time"], e["event_id"]))

    def _replay(self):
        belief = dict(self.initial_belief)
        for event in self._ordered_events():
            weights = defaultdict(float)
            for (m0, s0, e0, q0), mass in belief.items():
                for m1, pm in self.mechanism_switch[m0].items():
                    if pm == 0:
                        continue
                    model = self.models[m1]
                    for e1, pe in self.execution_switch[e0].items():
                        if pe == 0:
                            continue
                        actual_action = self.execution_modes[e1].get(
                            event["commanded_action"], event["commanded_action"])
                        transitions = model["transitions"].get((s0, actual_action), {})
                        for s1, ps in transitions.items():
                            if ps == 0:
                                continue
                            emission = model["emissions"].get(s1, {})
                            for q1, pq in self.sensor_switch[q0].items():
                                if pq == 0:
                                    continue
                                likelihood = 1.0
                                obs = event["observation"]
                                if obs is not None:
                                    channels = event.get("sensor_channels")
                                    if channels is None:
                                        channels = self.sensor_channels
                                    channel = channels.get(q1, {})
                                    likelihood = sum(
                                        p_true * channel.get(true_obs, {}).get(obs, float(true_obs == obs))
                                        for true_obs, p_true in emission.items())
                                report = event["execution_report"]
                                report_likelihood = 1.0
                                if report is not None:
                                    report_likelihood = self.telemetry.get(e1, {}).get(report, 0.0)
                                weights[(m1, s1, e1, q1)] += (
                                    mass * pm * pe * ps * pq * likelihood * report_likelihood)
            if sum(weights.values()) <= 0:
                # A contradictory event is retained in the ledger but cannot
                # erase the last supported posterior.
                continue
            belief = self._normalize(weights)
        self.belief = belief
        self.replay_count += 1

    def diagnostics(self):
        return {"event_count": len(self.events), "replay_count": self.replay_count,
                "event_order": [e["event_id"] for e in self._ordered_events()],
                "posterior": self.marginals(),
                "semantics": "late feedback causes full event-time replay from initial prior"}
