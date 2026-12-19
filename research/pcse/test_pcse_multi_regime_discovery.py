import unittest
from pcse_multi_regime_discovery import MultiRegimeDiscovery


class MultiRegimeDiscoveryTests(unittest.TestCase):
    def make(self):
        return MultiRegimeDiscovery(["s0", "s1", "s2"], ["move", "wait"],
                                    warmup_events=20, candidate_train_events=12,
                                    candidate_validation_events=8,
                                    anomaly_probability_threshold=0.15,
                                    min_log_loss_gain=0.25)

    def add(self, m, eid, t, nxt, state="s0", action="move"):
        return m.add_observation(event_id=eid, event_time=t, state=state,
                                 action=action, next_state=nxt)

    def warm(self, m, start=0, state="s0", action="move", outcome="s1"):
        for i in range(20):
            self.add(m, f"{state}-{action}-w{i}", start+i, outcome, state, action)

    def test_a_b_a_recurrence_keeps_both_regimes(self):
        m = self.make()
        self.warm(m)
        for i in range(20):
            self.add(m, f"b{i}", 20+i, "s2")
        d = m.diagnostics()
        models = [x for x in d["regimes"] if x["state"] == "s0" and x["action"] == "move"]
        self.assertEqual(len(models), 2)
        self.assertEqual(models[0]["transition_counts"], {"s1": 20.0})
        self.assertEqual(models[1]["transition_counts"], {"s2": 12.0})
        # Return to A must match the frozen baseline, not create a third model.
        for i in range(20):
            self.add(m, f"a-return{i}", 40+i, "s1")
        models = [x for x in m.diagnostics()["regimes"] if x["state"] == "s0" and x["action"] == "move"]
        self.assertEqual(len(models), 2)
        self.assertEqual(m.diagnostics()["event_status"]["a-return19"], "known_regime")

    def test_short_anomaly_burst_is_not_accepted(self):
        m = self.make()
        self.warm(m)
        for i in range(6):
            self.add(m, f"burst{i}", 20+i, "s2")
        for i in range(40):
            self.add(m, f"normal{i}", 26+i, "s1")
        models = [x for x in m.diagnostics()["regimes"] if x["state"] == "s0" and x["action"] == "move"]
        self.assertEqual(len(models), 1)

    def test_iid_noise_does_not_accumulate_across_normal_events(self):
        import random
        for seed in range(40):
            rng = random.Random(seed)
            m = self.make()
            self.warm(m)
            for i in range(240):
                outcome = "s2" if rng.random() < 0.15 else "s1"
                self.add(m, f"noise-{seed}-{i}", 20+i, outcome)
            models = [x for x in m.diagnostics()["regimes"]
                      if x["state"] == "s0" and x["action"] == "move"]
            self.assertEqual(len(models), 1, f"false discovery at seed {seed}")

    def test_bounded_gap_candidate_detects_noisy_persistent_shift(self):
        import random
        detected = 0
        for seed in range(40):
            rng = random.Random(1000 + seed)
            m = self.make()
            self.warm(m)
            for i in range(60):
                outcome = "s2" if rng.random() < 0.75 else "s1"
                self.add(m, f"shift-{seed}-{i}", 20+i, outcome)
            models = [x for x in m.diagnostics()["regimes"]
                      if x["state"] == "s0" and x["action"] == "move"]
            detected += len(models) == 2
        self.assertGreaterEqual(detected, 32)

    def test_distinct_state_action_signatures_are_separate(self):
        m = self.make()
        self.warm(m, 0, "s0", "move", "s1")
        self.warm(m, 20, "s0", "wait", "s0")
        for i in range(20):
            self.add(m, f"move-b{i}", 40+i, "s2", "s0", "move")
        for i in range(20):
            self.add(m, f"wait-a{i}", 60+i, "s0", "s0", "wait")
        d = m.diagnostics()
        move_models = [x for x in d["regimes"] if x["action"] == "move"]
        wait_models = [x for x in d["regimes"] if x["action"] == "wait"]
        self.assertEqual(len(move_models), 2)
        self.assertEqual(len(wait_models), 1)

    def test_late_arrival_replay_is_deterministic(self):
        events = [(f"w{i}", i, "s1") for i in range(20)]
        events += [(f"b{i}", 20+i, "s2") for i in range(20)]
        a, b = self.make(), self.make()
        for e, t, n in events:
            self.add(a, e, t, n)
        for e, t, n in reversed(events):
            self.add(b, e, t, n)
        self.assertEqual(a.diagnostics(), b.diagnostics())
        self.assertEqual(len(a.diagnostics()["regimes"]), 2)

    def test_duplicate_and_invalid_symbols_rejected(self):
        m = self.make()
        self.add(m, "x", 1, "s1")
        with self.assertRaises(ValueError):
            self.add(m, "x", 2, "s2")
        with self.assertRaises(ValueError):
            m.add_observation(event_id="bad", event_time=3, state="s9",
                              action="move", next_state="s1")


if __name__ == "__main__":
    unittest.main()
