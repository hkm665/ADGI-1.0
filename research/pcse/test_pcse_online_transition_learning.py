import unittest
from pcse_online_transition_learning import OnlineTransitionLearner


def add(model, event_id, t, prev, nxt, confidence=1.0, status="confirmed", action="move", context="default"):
    return model.add_transition(
        event_id=event_id, event_time=t, context=context, action=action,
        previous_state_posterior=prev, next_state_posterior=nxt,
        state_confidence=confidence, execution_status=status)


class OnlineTransitionLearningTests(unittest.TestCase):
    def setUp(self):
        self.model = OnlineTransitionLearner(["s0", "s1", "s2"], ["move", "wait"],
                                             contexts=("default", "regime-a", "regime-b"),
                                             prior_alpha=1.0, min_confidence=0.8)
        self.s0 = {"s0": 1.0, "s1": 0.0, "s2": 0.0}
        self.s1 = {"s0": 0.0, "s1": 1.0, "s2": 0.0}
        self.s2 = {"s0": 0.0, "s1": 0.0, "s2": 1.0}

    def test_confirmed_feedback_updates_transition_posterior(self):
        for i in range(10):
            add(self.model, f"e{i}", i, self.s0, self.s1)
        p = self.model.predictive_distribution("s0", "move")
        self.assertGreater(p["s1"], 0.8)
        self.assertEqual(self.model.diagnostics()["accepted_event_ids"], [f"e{i}" for i in range(10)])

    def test_unconfirmed_or_failed_execution_is_quarantined(self):
        add(self.model, "u", 1, self.s0, self.s1, status="unconfirmed")
        add(self.model, "f", 2, self.s0, self.s1, status="failed")
        self.assertEqual(self.model.predictive_distribution("s0", "move"),
                         {"s0": 1/3, "s1": 1/3, "s2": 1/3})
        self.assertEqual(len(self.model.quarantined_event_ids), 2)

    def test_low_confidence_state_estimate_is_quarantined(self):
        add(self.model, "weak", 1, self.s0, self.s1, confidence=0.79)
        self.assertFalse(self.model.event_diagnostics("weak")["accepted_for_learning"])

    def test_soft_state_posterior_contributes_fractional_counts(self):
        prev = {"s0": 0.75, "s1": 0.25, "s2": 0.0}
        nxt = {"s0": 0.0, "s1": 0.6, "s2": 0.4}
        add(self.model, "soft", 1, prev, nxt, confidence=0.9)
        counts = self.model.diagnostics()["transition_counts"]["default|move"]
        self.assertAlmostEqual(counts["s0->s1"], 0.405)
        self.assertAlmostEqual(counts["s0->s2"], 0.27)
        self.assertAlmostEqual(counts["s1->s1"], 0.135)
        self.assertAlmostEqual(counts["s1->s2"], 0.09)

    def test_duplicate_event_is_rejected(self):
        add(self.model, "same", 1, self.s0, self.s1)
        with self.assertRaises(ValueError):
            add(self.model, "same", 2, self.s0, self.s2)

    def test_delayed_arrival_produces_same_counts(self):
        chronological = OnlineTransitionLearner(["s0", "s1", "s2"], ["move"])
        delayed = OnlineTransitionLearner(["s0", "s1", "s2"], ["move"])
        events = [
            ("e1", 1, self.s0, self.s1),
            ("e2", 2, self.s0, self.s2),
            ("e3", 3, self.s0, self.s1),
        ]
        for e in events:
            add(chronological, e[0], e[1], e[2], e[3])
        for e in (events[2], events[0], events[1]):
            add(delayed, e[0], e[1], e[2], e[3])
        self.assertEqual(chronological.counts, delayed.counts)
        self.assertEqual(chronological.predictive_distribution("s0", "move"),
                         delayed.predictive_distribution("s0", "move"))

    def test_contexts_keep_distinct_transition_models(self):
        add(self.model, "a1", 1, self.s0, self.s1, context="regime-a")
        add(self.model, "a2", 2, self.s0, self.s1, context="regime-a")
        add(self.model, "b1", 3, self.s0, self.s2, context="regime-b")
        add(self.model, "b2", 4, self.s0, self.s2, context="regime-b")
        self.assertGreater(self.model.predictive_distribution("s0", "move", "regime-a")["s1"], 0.5)
        self.assertGreater(self.model.predictive_distribution("s0", "move", "regime-b")["s2"], 0.5)

    def test_invalid_probability_mass_is_rejected(self):
        with self.assertRaises(ValueError):
            add(self.model, "bad", 1, {"s0": 0.5, "s1": 0.0, "s2": 0.0}, self.s1)


if __name__ == "__main__":
    unittest.main()
