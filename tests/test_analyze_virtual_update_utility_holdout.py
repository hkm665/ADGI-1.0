import unittest
import numpy as np
from scripts.analyze_virtual_update_utility_holdout import analyze, fit_calibrator, predict

class VirtualUpdateUtilityHoldoutTests(unittest.TestCase):
    def test_calibrator_recovers_signal_with_update_fixed_effects(self):
        rows=[]
        for seed in range(8):
            for update,effect in ((254,-.02),(255,-.01),(256,.005)):
                x=-.03+seed*.001+update*1e-6
                rows.append({"seed":seed,"update":update,"virtual_projection":x,"actual_loss_delta":.4*x+effect})
        model=fit_calibrator(rows); pred,_=predict(rows,model)
        actual=np.asarray([r["actual_loss_delta"] for r in rows])
        self.assertEqual(model["design_rank"],4)
        self.assertLess(float(np.max(np.abs(pred-actual))),1e-10)

    def test_holdout_requires_disjoint_seeds_and_valid_prefixes(self):
        seeds=[]
        for seed in (1,2,3,4):
            steps=[]
            for update,effect in ((254,-.01),(255,0.0),(256,.01)):
                x=-.02+seed*.001+update*1e-6
                steps.append({"update":update,"skipped":False,"virtual_optimizer_step_max_abs_error":0.0,
                    "virtual_first_order_predicted_validation_loss_delta":x,
                    "validation_before":{"loss":1.0},"validation_after":{"loss":1.0+.5*x+effect}})
            seeds.append({"seed":seed,"within_run_no_skip_repeat_exact":True,"candidate_prefix_pairs_match":True,
                "baseline_reference":{"steps":steps}})
        result=analyze({"seeds":seeds},[1,2],[3,4])
        self.assertEqual(result["calibration_rows"],6); self.assertEqual(result["holdout_rows"],6)
        self.assertEqual(result["reproducibility"]["max_virtual_optimizer_step_abs_error"],0.0)
        with self.assertRaises(ValueError): analyze({"seeds":seeds},[1,2],[2,3])

    def test_bad_virtual_optimizer_preview_is_rejected(self):
        seeds=[]
        for seed in (1,2):
            steps=[{"update":u,"skipped":False,"virtual_optimizer_step_max_abs_error":1e-3,
                "virtual_first_order_predicted_validation_loss_delta":-.1,
                "validation_before":{"loss":1.0},"validation_after":{"loss":.9}} for u in (254,255,256)]
            seeds.append({"seed":seed,"within_run_no_skip_repeat_exact":True,"candidate_prefix_pairs_match":True,
                "baseline_reference":{"steps":steps}})
        with self.assertRaises(AssertionError): analyze({"seeds":seeds},[1],[2])

if __name__=="__main__": unittest.main()
