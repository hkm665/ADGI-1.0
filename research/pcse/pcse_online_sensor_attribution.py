"""Prequential online coupling of trusted-anchor sensor learning and PCSE attribution.

For each event, attribution receives a sensor-channel snapshot estimated only
from earlier event-time anchors. The current event is then admitted to the
sensor learner. A late anchor causes a deterministic replay of both systems.
This avoids same-event calibration leakage and never treats model predictions
as sensor ground truth.
"""
from pcse_temporal_attribution import TemporalAttributionFilter
from pcse_time_varying_sensor_reliability import TimeVaryingSensorReliability


class OnlineSensorAwareAttribution:
    def __init__(self, *, filter_config, sensor_config,
                 sensor_mode="estimated"):
        self.filter_config = dict(filter_config)
        self.sensor_config = dict(sensor_config)
        self.sensor_mode = str(sensor_mode)
        sensor_modes = set(self.filter_config.get("sensor_modes", ()))
        if self.sensor_mode not in sensor_modes:
            raise ValueError("sensor_mode must exist in filter_config.sensor_modes")
        self.events = {}
        self.sensor_model = TimeVaryingSensorReliability(**self.sensor_config)
        self.attribution = TemporalAttributionFilter(**self.filter_config)
        self.replay_count = 0

    def add_event(self, *, event_id, event_time, commanded_action,
                  observation=None, execution_report=None, anchor_true=None,
                  anchor_confidence=0.0, anchor_source=None):
        if event_id in self.events:
            raise ValueError(f"duplicate event_id: {event_id}")
        if not isinstance(event_time, (int, float)):
            raise ValueError("event_time must be numeric")
        self.events[event_id] = {
            "event_id": event_id, "event_time": float(event_time),
            "commanded_action": commanded_action, "observation": observation,
            "execution_report": execution_report, "anchor_true": anchor_true,
            "anchor_confidence": float(anchor_confidence),
            "anchor_source": anchor_source,
        }
        self._replay()
        return self.diagnostics()

    def _ordered(self):
        return sorted(self.events.values(),
                      key=lambda e: (e["event_time"], str(e["event_id"])))

    def _replay(self):
        sensor = TimeVaryingSensorReliability(**self.sensor_config)
        attribution = TemporalAttributionFilter(**self.filter_config)
        for event in self._ordered():
            # Prequential ordering: infer this event with past-only sensor
            # calibration, then let its trusted anchor train future events.
            channels = sensor.temporal_filter_sensor_channels(self.sensor_mode)
            attribution.add_feedback(
                event_id=event["event_id"], event_time=event["event_time"],
                commanded_action=event["commanded_action"],
                observation=event["observation"],
                execution_report=event["execution_report"],
                sensor_channels=channels,
            )
            # Missing observations still contribute an attribution event with
            # neutral emission likelihood, but cannot calibrate a sensor channel.
            if event["observation"] is not None:
                sensor.add_event(
                    event_id=event["event_id"], event_time=event["event_time"],
                    observed=event["observation"],
                    anchor_true=event["anchor_true"],
                    anchor_confidence=event["anchor_confidence"],
                    anchor_source=event["anchor_source"],
                )
        self.sensor_model = sensor
        self.attribution = attribution
        self.replay_count += 1

    def diagnostics(self):
        return {
            "event_count": len(self.events),
            "event_order": [e["event_id"] for e in self._ordered()],
            "replay_count": self.replay_count,
            "sensor": self.sensor_model.diagnostics(),
            "attribution": self.attribution.diagnostics(),
            "coupling": "event-time prequential; current observation excluded from its own sensor-channel snapshot",
        }
