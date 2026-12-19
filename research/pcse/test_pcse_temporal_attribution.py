import unittest
from pcse_temporal_attribution import TemporalAttributionFilter


def build_filter():
    models = [
        {"name": "A",
         "transitions": {("s0", "probe"): {"s1": 1.0},
                         ("s1", "probe"): {"s2": 1.0},
                         ("s0", "idle"): {"s0": 1.0},
                         ("s1", "idle"): {"s1": 1.0},
                         ("s2", "idle"): {"s2": 1.0}},
         "emissions": {"s0": {"start": 1.0}, "s1": {"red": 1.0}, "s2": {"green": 1.0}}},
        {"name": "B",
         "transitions": {("s0", "probe"): {"s1": 1.0},
                         ("s1", "probe"): {"s2": 1.0},
                         ("s0", "idle"): {"s0": 1.0},
                         ("s1", "idle"): {"s1": 1.0},
                         ("s2", "idle"): {"s2": 1.0}},
         "emissions": {"s0": {"start": 1.0}, "s1": {"blue": 1.0}, "s2": {"yellow": 1.0}}}
    ]
    modes = {"normal": {"probe": "probe", "idle": "idle"},
             "failed_noop": {"probe": "idle", "idle": "idle"}}
    return TemporalAttributionFilter(
        models, ["s0", "s1", "s2"], modes, ["healthy", "stuck"],
        {"normal": 0.9, "failed_noop": 0.1},
        {"healthy": 0.9, "stuck": 0.1},
        mechanism_prior={"A": 0.5, "B": 0.5},
        telemetry={"normal": {"executed": 0.9999, "not_executed": 0.0001},
                   "failed_noop": {"executed": 0.0001, "not_executed": 0.9999}},
        sensor_channels={
            "healthy": {"start": {"start": 1.0}, "red": {"red": 1.0},
                        "blue": {"blue": 1.0}, "green": {"green": 1.0},
                        "yellow": {"yellow": 1.0}},
            "stuck": {"start": {"start": 1.0}, "red": {"start": 1.0},
                      "blue": {"start": 1.0}, "green": {"start": 1.0},
                      "yellow": {"start": 1.0}}
        },
        initial_state_prior={"s0": 1.0, "s1": 0.0, "s2": 0.0}
    )


class TemporalAttributionTests(unittest.TestCase):
    def test_delayed_feedback_replay_matches_chronological_arrival(self):
        chronological = build_filter()
        delayed = build_filter()
        events = [
            dict(event_id="e1", event_time=1, commanded_action="probe",
                 observation="red", execution_report="executed"),
            dict(event_id="e2", event_time=2, commanded_action="probe",
                 observation="green", execution_report="executed")
        ]
        for event in events:
            chronological.add_feedback(**event)
        delayed.add_feedback(**events[1])
        delayed.add_feedback(**events[0])
        self.assertEqual(chronological.marginals(), delayed.marginals())
        self.assertEqual(delayed.diagnostics()["event_order"], ["e1", "e2"])

    def test_duplicate_feedback_event_is_rejected(self):
        f = build_filter()
        event = dict(event_id="same", event_time=1, commanded_action="probe",
                     observation="red", execution_report="executed")
        f.add_feedback(**event)
        with self.assertRaises(ValueError):
            f.add_feedback(**event)

    def test_telemetry_and_unchanged_observation_support_failed_execution(self):
        f = build_filter()
        f.add_feedback(event_id="fail", event_time=1, commanded_action="probe",
                       observation="start", execution_report="not_executed")
        p = f.marginals()["execution_mode"]
        self.assertGreater(p["failed_noop"], 0.99)
        self.assertGreater(f.marginals()["state"]["s0"], 0.999)

    def test_stuck_sensor_is_separated_from_failed_execution(self):
        f = build_filter()
        f.add_feedback(event_id="sensor", event_time=1, commanded_action="probe",
                       observation="start", execution_report="executed")
        p = f.marginals()
        self.assertGreater(p["execution_mode"]["normal"], 0.999)
        self.assertGreater(p["sensor_mode"]["stuck"], 0.99)
        self.assertAlmostEqual(p["state"]["s1"], 1.0)

    def test_sequential_observations_move_hidden_state_forward(self):
        f = build_filter()
        f.add_feedback(event_id="e1", event_time=1, commanded_action="probe",
                       observation="red", execution_report="executed")
        f.add_feedback(event_id="e2", event_time=2, commanded_action="probe",
                       observation="green", execution_report="executed")
        p = f.marginals()
        self.assertAlmostEqual(p["state"]["s2"], 1.0)
        self.assertGreater(p["mechanism"]["A"], 0.99)

    def test_missing_sensor_observation_uses_execution_telemetry(self):
        f = build_filter()
        f.add_feedback(event_id="missing", event_time=1, commanded_action="probe",
                       observation=None, execution_report="not_executed")
        self.assertGreater(f.marginals()["execution_mode"]["failed_noop"], 0.999)


    def test_mechanism_can_switch_between_observation_events(self):
        f = build_filter()
        f.initial_mechanism_prior = {"A": 1.0, "B": 0.0}
        f.mechanism_switch = {"A": {"A": 0.9, "B": 0.1},
                              "B": {"A": 0.0, "B": 1.0}}
        f.initial_belief = {
            (m, s, e, q): f.initial_mechanism_prior[m] * f.initial_state_prior[s]
                         * f.execution_prior[e] * f.sensor_prior[q]
            for m in f.models for s in f.states
            for e in f.execution_modes for q in f.sensor_modes
        }
        f.belief = f._normalize(f.initial_belief)
        f.add_feedback(event_id="before-switch", event_time=1, commanded_action="probe",
                       observation="red", execution_report="executed")
        self.assertGreater(f.marginals()["mechanism"]["A"], 0.99)
        f.add_feedback(event_id="after-switch", event_time=2, commanded_action="probe",
                       observation="yellow", execution_report="executed")
        self.assertGreater(f.marginals()["mechanism"]["B"], 0.99)


if __name__ == "__main__":
    unittest.main()
