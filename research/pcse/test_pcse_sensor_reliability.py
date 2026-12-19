import unittest
from pcse_sensor_reliability import OnlineSensorReliability


def make():
    return OnlineSensorReliability("cam-1", ["red", "green"],
                                   ["red", "green", "blank"],
                                   anchor_confidence=0.95)


class SensorReliabilityTests(unittest.TestCase):
    def test_trusted_anchor_updates_confusion_row(self):
        f = make()
        f.add_event(event_id="a", event_time=1, observed="red",
                    anchor_true="red", anchor_confidence=0.99,
                    anchor_source="independent_anchor")
        p = f.posterior_predictive("red")
        self.assertAlmostEqual(p["red"], 0.5)
        self.assertAlmostEqual(p["green"], 0.25)

    def test_untrusted_or_low_confidence_anchor_is_quarantined(self):
        f = make()
        f.add_event(event_id="x", event_time=1, observed="green",
                    anchor_true="red", anchor_confidence=0.99,
                    anchor_source="model_self_label")
        f.add_event(event_id="y", event_time=2, observed="green",
                    anchor_true="red", anchor_confidence=0.80,
                    anchor_source="independent_anchor")
        self.assertEqual(f.diagnostics()["trusted_anchor_count"], 0)
        self.assertEqual(f.diagnostics()["quarantined_event_ids"], ["x", "y"])

    def test_late_anchor_replay_matches_chronological_arrival(self):
        events = [
            dict(event_id="e1", event_time=1, observed="red", anchor_true="red",
                 anchor_confidence=0.99, anchor_source="independent_anchor"),
            dict(event_id="e2", event_time=2, observed="blank", anchor_true="green",
                 anchor_confidence=0.99, anchor_source="independent_anchor"),
        ]
        a, b = make(), make()
        for e in events:
            a.add_event(**e)
        for e in reversed(events):
            b.add_event(**e)
        self.assertEqual(a.confusion_matrix(), b.confusion_matrix())
        self.assertEqual(b.diagnostics()["event_order"], ["e1", "e2"])

    def test_duplicate_event_rejected(self):
        f = make()
        e = dict(event_id="dup", event_time=1, observed="red")
        f.add_event(**e)
        with self.assertRaises(ValueError):
            f.add_event(**e)

    def test_unknown_symbols_rejected(self):
        f = make()
        with self.assertRaises(ValueError):
            f.add_event(event_id="bad", event_time=1, observed="purple")

    def test_environment_observation_without_anchor_does_not_train_sensor(self):
        f = make()
        before = f.confusion_matrix()
        f.add_event(event_id="obs", event_time=1, observed="blank")
        self.assertEqual(before, f.confusion_matrix())
        self.assertEqual(f.diagnostics()["trusted_anchor_count"], 0)

    def test_reliability_falls_under_trusted_sensor_fault_anchors(self):
        f = make()
        for i in range(40):
            true = "red" if i % 2 == 0 else "green"
            f.add_event(event_id=str(i), event_time=i,
                        observed="blank", anchor_true=true,
                        anchor_confidence=0.999,
                        anchor_source="independent_anchor")
        self.assertLess(f.reliability(), 0.2)

    def test_stable_sensor_anchors_raise_reliability(self):
        f = make()
        for i in range(40):
            true = "red" if i % 2 == 0 else "green"
            f.add_event(event_id=str(i), event_time=i,
                        observed=true, anchor_true=true,
                        anchor_confidence=0.999,
                        anchor_source="independent_anchor")
        self.assertGreater(f.reliability(), 0.8)


if __name__ == "__main__":
    unittest.main()
