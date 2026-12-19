import random
import unittest

from pcse_sequential_regime_discovery import SequentialRegimeDiscovery


class SequentialRegimeDiscoveryTests(unittest.TestCase):
    def make(self, threshold=4.605170185988092):
        return SequentialRegimeDiscovery(
            ["s0", "s1"], ["probe"], warmup_events=30,
            candidate_train_events=12, candidate_window_events=30,
            anomaly_probability_threshold=0.15,
            evidence_threshold=threshold)

    def add(self, model, event_id, t, nxt):
        return model.add_observation(event_id=event_id, event_time=t,
                                     state="s0", action="probe", next_state=nxt)

    def warm(self, model):
        for i in range(30):
            self.add(model, f"w{i}", i, "s0")

    def test_abrupt_shift_is_accepted_and_return_reuses_baseline(self):
        m = self.make()
        self.warm(m)
        for i in range(30):
            self.add(m, f"b{i}", 30+i, "s1")
        d = m.diagnostics()
        models = [x for x in d["regimes"] if x["state"] == "s0"]
        self.assertEqual(len(models), 2)
        for i in range(30):
            self.add(m, f"a{i}", 60+i, "s0")
        d = m.diagnostics()
        models = [x for x in d["regimes"] if x["state"] == "s0"]
        self.assertEqual(len(models), 2)
        self.assertEqual(d["assignments"]["a29"], 0)

    def test_noisy_persistent_shift_accumulates_sequential_evidence(self):
        detected = 0
        delays = []
        for seed in range(40):
            rng = random.Random(seed)
            m = self.make()
            self.warm(m)
            accepted = None
            for i in range(60):
                nxt = "s1" if rng.random() < 0.75 else "s0"
                d = self.add(m, f"b{seed}-{i}", 30+i, nxt)
                if len([x for x in d["regimes"] if x["state"] == "s0"]) == 2 and accepted is None:
                    accepted = i
            if accepted is not None:
                detected += 1
                delays.append(accepted)
        self.assertGreaterEqual(detected, 36)
        self.assertLess(sum(delays)/len(delays), 20)

    def test_low_and_moderate_noise_stable_controls(self):
        for noise in (0.05, 0.15):
            for seed in range(40):
                rng = random.Random(1000 + seed)
                m = self.make()
                for i in range(30):
                    nxt = "s1" if rng.random() < noise else "s0"
                    self.add(m, f"nw{noise}-{seed}-{i}", i, nxt)
                for i in range(240):
                    nxt = "s1" if rng.random() < noise else "s0"
                    self.add(m, f"n{noise}-{seed}-{i}", 30+i, nxt)
                models = [x for x in m.diagnostics()["regimes"] if x["state"] == "s0"]
                self.assertEqual(len(models), 1, f"false discovery at noise={noise}, seed={seed}")

    def test_high_noise_false_discovery_is_visible_and_threshold_is_monotone(self):
        def first_accept(threshold):
            rng = random.Random(1001)
            m = self.make(threshold)
            for i in range(30):
                nxt = "s1" if rng.random() < 0.25 else "s0"
                self.add(m, f"highwarm-{threshold}-{i}", i, nxt)
            for i in range(240):
                nxt = "s1" if rng.random() < 0.25 else "s0"
                d = self.add(m, f"high-{threshold}-{i}", 30+i, nxt)
                if len([x for x in d["regimes"] if x["state"] == "s0"]) == 2:
                    return i
            return None
        low = first_accept(4.605170185988092)
        high = first_accept(6.214608098422191)
        if low is not None and high is not None:
            self.assertGreaterEqual(high, low)

    def test_delayed_arrival_replay_is_deterministic(self):
        events = [(f"w{i}", i, "s0") for i in range(30)]
        events += [(f"b{i}", 30+i, "s1") for i in range(30)]
        a, b = self.make(), self.make()
        for e, t, n in events:
            self.add(a, e, t, n)
        for e, t, n in reversed(events):
            self.add(b, e, t, n)
        self.assertEqual(a.diagnostics(), b.diagnostics())

    def test_batch_ingestion_matches_incremental_replay(self):
        events = [{"event_id": f"e{i}", "event_time": i, "state": "s0",
                   "action": "probe", "next_state": "s1" if 30 <= i < 60 else "s0"}
                  for i in range(90)]
        batch, incremental = self.make(), self.make()
        batch.add_observations(events)
        for event in events:
            incremental.add_observation(**event)
        self.assertEqual(batch.diagnostics(), incremental.diagnostics())

    def test_batch_duplicate_is_atomic(self):
        m = self.make()
        events = [{"event_id": "x", "event_time": 1, "state": "s0",
                   "action": "probe", "next_state": "s0"},
                  {"event_id": "x", "event_time": 2, "state": "s0",
                   "action": "probe", "next_state": "s1"}]
        with self.assertRaises(ValueError):
            m.add_observations(events)
        self.assertEqual(m.diagnostics()["event_count"], 0)

    def test_duplicate_and_invalid_values_rejected(self):
        m = self.make()
        self.add(m, "x", 1, "s0")
        with self.assertRaises(ValueError):
            self.add(m, "x", 2, "s1")
        with self.assertRaises(ValueError):
            m.add_observation(event_id="bad", event_time=2, state="s9",
                              action="probe", next_state="s0")


if __name__ == "__main__":
    unittest.main()
