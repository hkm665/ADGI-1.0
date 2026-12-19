import unittest
from pcse_online_sensor_attribution import OnlineSensorAwareAttribution


def make():
    model = {
        "name": "world",
        "transitions": {
            ("red", "noop"): {"red": 1.0},
            ("green", "noop"): {"green": 1.0},
        },
        "emissions": {
            "red": {"red": 1.0},
            "green": {"green": 1.0},
        },
    }
    return OnlineSensorAwareAttribution(
        filter_config={
            "models": [model], "states": ["red", "green"],
            "execution_modes": {"normal": {"noop": "noop"}},
            "sensor_modes": ["estimated"],
            "execution_prior": {"normal": 1.0},
            "sensor_prior": {"estimated": 1.0},
            "mechanism_prior": {"world": 1.0},
            "initial_state_prior": {"red": 0.5, "green": 0.5},
        },
        sensor_config={
            "sensor_id": "cam", "true_symbols": ["red", "green"],
            "observed_symbols": ["red", "green", "blank"],
            "window_size": 20, "cusum_threshold": 5.0,
        },
    )


def add(system, eid, t, truth, obs, source="independent_anchor", confidence=.99):
    return system.add_event(
        event_id=eid, event_time=t, commanded_action="noop",
        observation=obs, anchor_true=truth, anchor_confidence=confidence,
        anchor_source=source,
    )


class OnlineSensorAttributionTests(unittest.TestCase):
    def test_current_anchor_does_not_leak_into_its_own_channel(self):
        system = make()
        add(system, "a", 1, "red", "red")
        add(system, "b", 2, "red", "red")
        first_channel = system.attribution.events["a"]["sensor_channels"]["estimated"]["red"]
        second_channel = system.attribution.events["b"]["sensor_channels"]["estimated"]["red"]
        self.assertAlmostEqual(first_channel["red"], 1 / 3)
        self.assertAlmostEqual(second_channel["red"], 0.5)
        self.assertGreater(second_channel["red"], first_channel["red"])

    def test_late_anchor_replays_both_models_deterministically(self):
        events = [
            ("a", 1, "red", "red"), ("b", 2, "green", "blank"),
            ("c", 3, "red", "red"),
        ]
        x, y = make(), make()
        for row in events:
            add(x, *row)
        for row in reversed(events):
            add(y, *row)
        self.assertEqual(x.sensor_model.diagnostics()["posterior_confusion_matrix"], y.sensor_model.diagnostics()["posterior_confusion_matrix"])
        self.assertEqual(x.attribution.marginals(), y.attribution.marginals())
        self.assertEqual(x.diagnostics()["event_order"], ["a", "b", "c"])

    def test_untrusted_anchor_never_trains_sensor_channel(self):
        system = make()
        add(system, "a", 1, "red", "blank", source="model_self_label")
        self.assertEqual(system.sensor_model.diagnostics()["trusted_anchor_count"], 0)
        self.assertEqual(system.sensor_model.diagnostics()["quarantined_event_ids"], ["a"])

    def test_environment_state_switch_with_healthy_sensor_is_not_sensor_fault(self):
        system = make()
        for i in range(60):
            truth = "red" if i < 30 else "green"
            add(system, str(i), i, truth, truth)
        self.assertEqual(system.sensor_model.diagnostics()["change_points"], [])
        self.assertGreater(system.sensor_model.posterior_predictive("green")["green"], .8)

    def test_missing_observation_is_attributed_but_not_used_for_sensor_learning(self):
        system = make()
        add(system, "missing", 1, "red", None)
        self.assertEqual(system.attribution.diagnostics()["event_count"], 1)
        self.assertEqual(system.attribution.diagnostics()["event_order"], ["missing"])
        self.assertEqual(system.sensor_model.diagnostics()["event_count"], 0)
        self.assertEqual(system.sensor_model.diagnostics()["trusted_anchor_count"], 0)

    def test_duplicate_event_rejected(self):
        system = make()
        add(system, "dup", 1, "red", "red")
        with self.assertRaises(ValueError):
            add(system, "dup", 2, "red", "red")


if __name__ == "__main__":
    unittest.main()
