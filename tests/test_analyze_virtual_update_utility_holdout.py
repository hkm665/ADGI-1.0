import unittest
import numpy as np
from scripts.analyze_virtual_update_utility_holdout import analyze, fit_calibrator, predict


def synthetic_payload():
    seeds=[]
    for seed in range(1,9):
        steps=[]
        for update,effect in ((254,-.01),(255,0.0),(256,.01)):
            x=-.02+seed*.001+update*1e-6
            steps.append({"update":update,"skipped":False,"virtual_optimizer_step_max_abs_error":0.0,
                "virtual_first_order_predicted_validation_loss_delta":x,
                "validation_before":{"loss":1.0},"validation_after":{"loss":1.0+.5*x+effect}})
        seeds.append({"seed":seed,"within_run_no_skip_repeat_exact":True,"candidate_prefix_pairs_match":True,
            "baseline_reference":{"steps":steps}})
    return {"seeds":seeds}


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
        payload=synthetic_payload()
        result=analyze(payload,[1,2,3,4],[5,6,7,8],bootstrap_resamples=1000)
        self.assertEqual(result["calibration_rows"],12)
        self.assertEqual(result["holdout_rows"],12)
        self.assertEqual(result["reproducibility"]["max_virtual_optimizer_step_abs_error"],0.0)
        self.assertEqual(result["holdout"]["seed_cluster_uncertainty"]["independent_seed_count"],4)
        with self.assertRaises(ValueError):
            analyze(payload,[1,2,3,4],[4,5,6,7],bootstrap_resamples=1000)

    def test_seed_cluster_bootstrap_is_deterministic(self):
        payload=synthetic_payload()
        a=analyze(payload,[1,2,3,4],[5,6,7,8],bootstrap_resamples=500)
        b=analyze(payload,[1,2,3,4],[5,6,7,8],bootstrap_resamples=500)
        self.assertEqual(a["holdout"]["seed_cluster_uncertainty"],b["holdout"]["seed_cluster_uncertainty"])

    def test_bad_virtual_optimizer_preview_is_rejected(self):
        payload=synthetic_payload()
        for item in payload["seeds"]:
            for step in item["baseline_reference"]["steps"]:
                step["virtual_optimizer_step_max_abs_error"]=1e-3
        with self.assertRaises(AssertionError):
            analyze(payload,[1,2,3,4],[5,6,7,8],bootstrap_resamples=1000)


if __name__=="__main__": unittest.main()
