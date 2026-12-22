import unittest
from scripts.analyze_virtual_update_long_horizon_utility import analyze, collect_rows

class LongHorizonUtilityTests(unittest.TestCase):
    @staticmethod
    def fixture():
        seeds=[]
        for seed in range(8):
            base={"loss":1.0+seed*.01,"accuracy":.8}
            branches=[{"final_validation":base}]
            steps=[]
            for update in (254,255,256):
                projection=-.02+seed*.001+(update-254)*.0005
                effect=(seed-3)*.001+(update-254)*.0002
                branches.append({"skipped_update":update,"final_validation":{"loss":base["loss"]+effect,"accuracy":base["accuracy"]-effect*2}})
                steps.append({"update":update,"skipped":False,"virtual_first_order_predicted_validation_loss_delta":projection,"virtual_optimizer_step_max_abs_error":0.0})
            seeds.append({"seed":seed,"within_run_no_skip_repeat_exact":True,"candidate_prefix_pairs_match":True,
                          "branches":branches,"baseline_reference":{"steps":steps}})
        return {"seeds":seeds}

    def test_extracts_final_skip_effects(self):
        rows=collect_rows(self.fixture(),{0,1,2,3})
        self.assertEqual(len(rows),12)
        self.assertAlmostEqual(rows[0]["loss_effect"],-.003)
        self.assertAlmostEqual(rows[0]["accuracy_effect"],.006)

    def test_rejects_overlapping_seed_sets(self):
        with self.assertRaisesRegex(ValueError,"disjoint"):
            analyze(self.fixture(),[0,1,2,3],[3,4,5,6],n_resamples=1000)

    def test_rejects_missing_skip_branch(self):
        payload=self.fixture(); payload["seeds"][0]["branches"]=payload["seeds"][0]["branches"][:-1]
        with self.assertRaisesRegex(ValueError,"exactly one skip branch"):
            collect_rows(payload,{0})

    def test_rejects_virtual_live_mismatch(self):
        payload=self.fixture(); payload["seeds"][0]["baseline_reference"]["steps"][0]["virtual_optimizer_step_max_abs_error"]=1e-4
        with self.assertRaisesRegex(AssertionError,"virtual/live optimizer mismatch"):
            collect_rows(payload,{0})

if __name__=="__main__": unittest.main()
