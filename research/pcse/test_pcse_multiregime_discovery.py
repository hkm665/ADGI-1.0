import unittest
from pcse_multiregime_discovery import MultiRegimeMechanismDiscovery


class MultiRegimeDiscoveryTests(unittest.TestCase):
    def make(self, **kw):
        return MultiRegimeMechanismDiscovery(
            ["s0", "s1", "s2"], ["move"], warmup_events=20,
            candidate_train_events=8, candidate_validation_events=4, **kw)

    def add(self, model, event_id, t, nxt):
        return model.add_observation(event_id=event_id, event_time=t,
                                     state="s0", action="move", next_state=nxt)

    def stream(self, model, prefix, start, outcome, count):
        for i in range(count):
            self.add(model, f"{prefix}{i}", start+i, outcome)

    def test_discovers_second_regime_and_recognizes_return_to_baseline(self):
        model = self.make()
        self.stream(model, "warm", 0, "s1", 20)
        self.stream(model, "b", 20, "s2", 16)
        self.stream(model, "a_return", 36, "s1", 12)
        self.stream(model, "c", 48, "s0", 16)
        d = model.diagnostics()
        self.assertEqual(len(d["accepted_regimes"]), 3)
        self.assertEqual(d["accepted_regimes"][0]["kind"], "incumbent")
        self.assertEqual(d["accepted_regimes"][1]["transition_counts"], {"s2": 8.0})
        self.assertEqual(d["accepted_regimes"][2]["transition_counts"], {"s0": 8.0})
        self.assertTrue(all(d["event_status"][f"a_return{i}"] == "known_regime_0"
                            for i in range(12)))

    def test_short_anomaly_burst_is_not_accepted(self):
        model = self.make()
        self.stream(model, "warm", 0, "s1", 20)
        self.stream(model, "burst", 20, "s2", 10)
        self.stream(model, "return", 30, "s1", 30)
        self.assertEqual(len(model.diagnostics()["accepted_regimes"]), 1)

    def test_persistent_shift_is_accepted_after_sequential_holdout(self):
        model = self.make()
        self.stream(model, "warm", 0, "s1", 20)
        self.stream(model, "shift", 20, "s2", 12)
        d = model.diagnostics()
        self.assertEqual(len(d["accepted_regimes"]), 2)
        self.assertEqual(d["accepted_regimes"][1]["accepted_at_event"], "shift11")

    def test_stable_noise_does_not_create_regime(self):
        import random
        for seed in range(20):
            rng = random.Random(seed)
            model = self.make()
            self.stream(model, f"w{seed}-", 0, "s1", 20)
            for i in range(240):
                outcome = "s2" if rng.random() < 0.05 else "s1"
                self.add(model, f"e{seed}-{i}", 20+i, outcome)
            self.assertEqual(len(model.diagnostics()["accepted_regimes"]), 1,
                             f"false discovery at seed {seed}")

    def test_reverse_arrival_replay_is_deterministic_across_two_regimes(self):
        events = [(f"w{i}", i, "s1") for i in range(20)]
        events += [(f"b{i}", 20+i, "s2") for i in range(16)]
        events += [(f"a{i}", 36+i, "s1") for i in range(12)]
        events += [(f"c{i}", 48+i, "s0") for i in range(16)]
        forward, reverse = self.make(), self.make()
        for event in events:
            self.add(forward, *event)
        for event in reversed(events):
            self.add(reverse, *event)
        self.assertEqual(forward.diagnostics(), reverse.diagnostics())

    def test_duplicate_and_unknown_symbols_rejected(self):
        model = self.make()
        self.add(model, "dup", 0, "s1")
        with self.assertRaises(ValueError):
            self.add(model, "dup", 1, "s2")
        with self.assertRaises(ValueError):
            model.add_observation(event_id="bad", event_time=2, state="s9",
                                  action="move", next_state="s1")


if __name__ == "__main__":
    unittest.main()
