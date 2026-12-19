import unittest
from pcse_time_varying_sensor_reliability import TimeVaryingSensorReliability


def make(**kw):
    return TimeVaryingSensorReliability(
        "cam", ["red", "green"], ["red", "green", "blank"],
        window_size=kw.pop("window_size", 20), cusum_threshold=5.0, **kw)


def add(m, eid, t, truth, observed, source="independent_anchor", confidence=.99):
    return m.add_event(event_id=eid, event_time=t, observed=observed,
                       anchor_true=truth, anchor_confidence=confidence,
                       anchor_source=source)


class TimeVaryingSensorTests(unittest.TestCase):
    def test_window_forgets_old_sensor_behavior(self):
        m = make()
        for i in range(30):
            add(m, f"a{i}", i, "red" if i % 2 == 0 else "green",
                "red" if i % 2 == 0 else "green")
        for i in range(30, 60):
            truth = "red" if i % 2 == 0 else "green"
            add(m, f"b{i}", i, truth, "blank")
        d = m.diagnostics()
        self.assertEqual(len(d["window_event_ids"]), 20)
        self.assertGreater(m.posterior_predictive("red")["blank"], .8)
        self.assertTrue(d["change_points"])

    def test_environment_switch_with_healthy_sensor_is_not_sensor_fault(self):
        # 40 trusted events leave 20 examples for each true symbol in-window;
        # this is enough for the unchanged >0.9 posterior-confidence assertion.
        m = make(window_size=40)
        for i in range(60):
            truth = "red" if i % 2 == 0 else "green"
            add(m, f"e{i}", i, truth, truth)
        self.assertEqual(m.diagnostics()["change_points"], [])
        self.assertGreater(m.posterior_predictive("red")["red"], .9)

    def test_simultaneous_environment_and_sensor_shift_is_detected(self):
        m = make()
        for i in range(20):
            truth = "red" if i % 2 == 0 else "green"
            add(m, f"pre{i}", i, truth, truth)
        for i in range(20, 50):
            truth = "green" if i % 2 == 0 else "red"
            add(m, f"post{i}", i, truth, "blank")
        self.assertTrue(m.diagnostics()["change_points"])
        self.assertGreater(m.posterior_predictive("green")["blank"], .8)

    def test_untrusted_and_missing_anchors_do_not_train_or_alarm(self):
        m = make()
        before = m.temporal_filter_sensor_channels()
        m.add_event(event_id="u", event_time=1, observed="blank",
                    anchor_true="red", anchor_confidence=.99,
                    anchor_source="model_self_label")
        m.add_event(event_id="n", event_time=2, observed="blank")
        self.assertEqual(before, m.temporal_filter_sensor_channels())
        self.assertEqual(m.diagnostics()["trusted_anchor_count"], 0)
        self.assertFalse(m.diagnostics()["change_points"])

    def test_late_anchor_replay_is_order_invariant(self):
        events = [
            ("a", 1, "red", "red"), ("b", 2, "green", "green"),
            ("c", 3, "red", "blank"), ("d", 4, "green", "blank"),
            ("e", 5, "red", "blank"),
        ]
        x, y = make(), make()
        for eid, t, truth, obs in events:
            add(x, eid, t, truth, obs)
        for eid, t, truth, obs in reversed(events):
            add(y, eid, t, truth, obs)
        self.assertEqual(x.diagnostics(), y.diagnostics())

    def test_duplicate_and_invalid_values_rejected(self):
        m = make()
        add(m, "x", 1, "red", "red")
        with self.assertRaises(ValueError):
            add(m, "x", 2, "red", "red")
        with self.assertRaises(ValueError):
            m.add_event(event_id="bad", event_time=2, observed="purple")

    def test_snapshot_adapter_matches_filter_contract(self):
        m = make()
        add(m, "x", 1, "red", "blank")
        channels = m.temporal_filter_sensor_channels("estimated")
        self.assertEqual(set(channels), {"estimated"})
        self.assertAlmostEqual(sum(channels["estimated"]["red"].values()), 1.0)


if __name__ == "__main__":
    unittest.main()
