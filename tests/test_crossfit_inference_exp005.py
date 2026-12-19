import unittest
from experiments.causal_transportability.run_crossfit_inference_exp005 import run

class CrossfitInferenceTests(unittest.TestCase):
    def test_scenarios_and_reproducibility(self):
        a=run(20,12345,30); b=run(20,12345,30)
        self.assertEqual(a["summaries"],b["summaries"])
        self.assertEqual(set(a["summaries"]),{"moderate_shift","severe_shift","severe_shift_small_source"})
    def test_inference_outputs_are_well_formed(self):
        r=run(20,23456,30)
        for row in r["summaries"].values():
            self.assertIn("normal_if_coverage95",row["crossfit"])
            self.assertIn("bootstrap_percentile_coverage95",row["crossfit"])
            self.assertGreaterEqual(row["crossfit"]["mean_ci_width"],0)
            self.assertGreaterEqual(row["median_raw_weight_ess"],0)
    def test_truth_and_sample_size(self):
        r=run(20,34567,30)
        self.assertEqual(r["summaries"]["severe_shift_small_source"]["n_source"],800)
        self.assertGreater(r["summaries"]["moderate_shift"]["truth"],0)

if __name__=="__main__": unittest.main()
