import unittest
from pcse_context_discovery import OnlineMechanismDiscovery


class ContextDiscoveryTests(unittest.TestCase):
    def make(self, **kw):
        return OnlineMechanismDiscovery(["s0", "s1", "s2"], ["move"],
                                        warmup_events=20, candidate_train_events=8,
                                        candidate_validation_events=4, **kw)

    def add(self, model, event_id, t, nxt):
        return model.add_observation(event_id=event_id, event_time=t,
                                     state="s0", action="move", next_state=nxt)

    def warm(self, model):
        for i in range(20):
            self.add(model, f"w{i}", i, "s1")

    def test_persistent_new_mechanism_accepted_only_after_holdout(self):
        m = self.make()
        self.warm(m)
        for i in range(8):
            self.add(m, f"tr{i}", 20+i, "s2")
        self.assertEqual(m.diagnostics()["accepted_mechanisms"], [])
        for i in range(4):
            self.add(m, f"va{i}", 28+i, "s2")
        d = m.diagnostics()
        self.assertEqual(len(d["accepted_mechanisms"]), 1)
        self.assertEqual(d["accepted_mechanisms"][0]["transition_counts"], {"s2": 8.0})
        self.assertEqual(d["event_status"]["va3"], "candidate_context")

    def test_single_anomaly_does_not_create_context(self):
        m = self.make()
        self.warm(m)
        self.add(m, "outlier", 20, "s2")
        for i in range(21, 60):
            self.add(m, f"normal{i}", i, "s1")
        self.assertEqual(m.diagnostics()["accepted_mechanisms"], [])
        self.assertEqual(m.diagnostics()["candidate_pending_counts"]["s0|move"], 1)

    def test_duplicate_event_rejected(self):
        m = self.make()
        self.add(m, "x", 1, "s1")
        with self.assertRaises(ValueError):
            self.add(m, "x", 2, "s2")

    def test_late_arrival_replay_is_deterministic(self):
        a, b = self.make(), self.make()
        events = [(f"w{i}", i, "s1") for i in range(20)]
        events += [(f"c{i}", 20+i, "s2") for i in range(12)]
        for e in events:
            self.add(a, *e)
        for e in reversed(events):
            self.add(b, *e)
        self.assertEqual(a.diagnostics(), b.diagnostics())
        self.assertEqual(len(a.diagnostics()["accepted_mechanisms"]), 1)

    def test_unknown_symbols_rejected(self):
        m = self.make()
        with self.assertRaises(ValueError):
            m.add_observation(event_id="bad", event_time=0, state="s9",
                              action="move", next_state="s1")


if __name__ == "__main__":
    unittest.main()
