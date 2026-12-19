import random
import unittest

from pcse_windowed_sequential_discovery import WindowedSequentialRegimeDiscovery


class WindowedSequentialDiscoveryTests(unittest.TestCase):
    def make(self, threshold=4.605170185988092):
        return WindowedSequentialRegimeDiscovery(
            ["s0", "s1"], ["probe"], warmup_events=30,
            candidate_train_events=8, proposal_check_events=4,
            proposal_window_events=12, min_proposal_gain=0.08,
            min_js_distance=0.08, evidence_threshold=threshold,
            validation_horizon=30)

    def test_abrupt_shift_and_a_recurrence(self):
        m = self.make()
        events = []
        for i in range(30):
            events.append({"event_id": f"a{i}", "event_time": i, "state": "s0",
                           "action": "probe", "next_state": "s0"})
        for i in range(60):
            events.append({"event_id": f"b{i}", "event_time": 30+i, "state": "s0",
                           "action": "probe", "next_state": "s1"})
        for i in range(60):
            events.append({"event_id": f"r{i}", "event_time": 90+i, "state": "s0",
                           "action": "probe", "next_state": "s0"})
        d = m.add_observations(events)
        models = [x for x in d["regimes"] if x["state"] == "s0"]
        self.assertEqual(len(models), 2)
        self.assertEqual(d["assignments"]["r59"], 0)

    def test_noisy_persistent_shift(self):
        detected = 0
        delays = []
        for seed in range(40):
            rng = random.Random(seed)
            m = self.make()
            events = []
            for t in range(30):
                y = "s1" if rng.random() < 0.15 else "s0"
                events.append({"event_id": f"w{seed}-{t}", "event_time": t,
                               "state": "s0", "action": "probe", "next_state": y})
            for t in range(60):
                y = "s1" if rng.random() < 0.75 else "s0"
                events.append({"event_id": f"b{seed}-{t}", "event_time": 30+t,
                               "state": "s0", "action": "probe", "next_state": y})
            d = m.add_observations(events)
            discovered = [x["accepted_at_event"] for x in d["regimes"]
                          if x["state"] == "s0" and x["origin"] == "discovered"]
            if discovered:
                detected += 1
                delays.append(int(discovered[0].split("-")[-1]) + 1)
        self.assertGreaterEqual(detected, 34)
        self.assertLess(sum(delays)/len(delays), 30)

    def test_stable_noise_false_discovery_is_bounded(self):
        false = 0
        for seed in range(40):
            rng = random.Random(1000+seed)
            m = self.make()
            events = []
            for t in range(270):
                y = "s1" if rng.random() < 0.25 else "s0"
                events.append({"event_id": f"n{seed}-{t}", "event_time": t,
                               "state": "s0", "action": "probe", "next_state": y})
            d = m.add_observations(events)
            false += len([x for x in d["regimes"]
                          if x["state"] == "s0" and x["origin"] == "discovered"]) > 0
        self.assertLessEqual(false, 2)

    def test_batch_and_incremental_arrival_match(self):
        events = [{"event_id": f"e{i}", "event_time": i, "state": "s0",
                   "action": "probe", "next_state": "s1" if 30 <= i < 90 else "s0"}
                  for i in range(150)]
        batch, incremental = self.make(), self.make()
        batch.add_observations(events)
        for event in events:
            incremental.add_observation(**event)
        self.assertEqual(batch.diagnostics(), incremental.diagnostics())

    def test_reverse_arrival_replay_matches(self):
        events = [{"event_id": f"e{i}", "event_time": i, "state": "s0",
                   "action": "probe", "next_state": "s1" if 30 <= i < 90 else "s0"}
                  for i in range(150)]
        a, b = self.make(), self.make()
        a.add_observations(events)
        b.add_observations(list(reversed(events)))
        self.assertEqual(a.diagnostics(), b.diagnostics())

    def test_duplicate_batch_is_atomic(self):
        m = self.make()
        rows = [{"event_id": "x", "event_time": 0, "state": "s0",
                 "action": "probe", "next_state": "s0"}] * 2
        with self.assertRaises(ValueError):
            m.add_observations(rows)
        self.assertEqual(m.diagnostics()["event_count"], 0)


if __name__ == "__main__":
    unittest.main()
