import random
import unittest

import torch

from scripts import context_iterative_kv_variable_binding as iterative
from scripts.context_multihop_variable_binding_experiment import SEEDS, make_program
from scripts.context_iterative_kv_per_hop_trace import trace_candidate


class IterativeKVPerHopTraceTests(unittest.TestCase):
    def test_trace_reports_all_stages_without_changing_prediction(self):
        (model, reader), _ = iterative.build_pair(SEEDS[0])
        program = make_program(random.Random(901), 3)
        expected = iterative.predict_candidate(model, reader, program)
        trace = trace_candidate(model, reader, program)
        self.assertEqual(trace["prediction"], expected)
        self.assertEqual(trace["correct"], expected == program["target"])
        self.assertGreaterEqual(trace["hop_count"], 1)
        first = trace["hops"][0]
        self.assertIn("attention_mass_on_matching_lhs", first)
        self.assertIn("rhs_copy_distribution_topk", first)
        self.assertIn("top_token_predictions", first)
        self.assertIn("state_transition", first)

    def test_oracle_annotations_do_not_control_inference(self):
        (model, reader), _ = iterative.build_pair(SEEDS[0])
        program = make_program(random.Random(902), 2)
        original = trace_candidate(model, reader, program)
        changed = dict(program)
        changed["path"] = list(reversed(program["path"]))
        changed_trace = trace_candidate(model, reader, changed)
        self.assertEqual(original["prediction"], changed_trace["prediction"])
        self.assertEqual(
            [x["predicted_token_id"] for x in original["hops"]],
            [x["predicted_token_id"] for x in changed_trace["hops"]],
        )

    def test_trace_stops_at_terminal_constant(self):
        (model, reader), _ = iterative.build_pair(SEEDS[0])
        program = make_program(random.Random(903), 1)
        trace = trace_candidate(model, reader, program)
        self.assertLessEqual(trace["hop_count"], iterative.MAX_HOPS)
        self.assertEqual(trace["prediction"], trace["hops"][-1]["predicted_token_id"])


if __name__ == "__main__":
    unittest.main()
