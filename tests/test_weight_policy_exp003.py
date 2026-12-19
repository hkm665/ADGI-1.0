import unittest
from experiments.causal_transportability.run_weight_policy_exp003 import run

class WeightPolicyTests(unittest.TestCase):
    def test_scenarios_and_policies(self):
        r=run(8,101)
        self.assertEqual(set(r["summaries"]),{"moderate_shift","severe_shift","severe_shift_small_source"})
        self.assertEqual(set(r["summaries"]["moderate_shift"]),{"truth","replicates","none","cap_10","cap_25","cap_50"})

    def test_capping_never_clears_raw_overlap_gate(self):
        r=run(12,202)
        rows=r["replicate_records"]["severe_shift_small_source"]
        self.assertTrue(all(x["policies"]["cap_10"]["ess"] > x["policies"]["cap_10"]["raw_ess"] for x in rows))
        self.assertTrue(all(x["policies"]["cap_10"]["raw_ess"] < 100 for x in rows))
        self.assertTrue(all(x["policies"]["cap_10"]["raw_ess"] == x["policies"]["none"]["raw_ess"] for x in rows))

if __name__=="__main__": unittest.main()
