import unittest
from scripts.audit_delayed_rollback_policy_xor_second import EXPECTED_SEEDS,audit
from scripts.analyze_delayed_rollback_policy_xor_second import analyze
def fixture():
 return {"seeds":[{"seed":s,"delayed_rollback":{"observed_update_255_validation_loss_delta":0.1 if i%2==0 else -0.1},"final_loss_delta_rollback_minus_keep":-0.02 if i%2==0 else 0.03,"final_accuracy_delta_rollback_minus_keep":0.01 if i%2==0 else -0.01} for i,s in enumerate(EXPECTED_SEEDS)]}
class XorSecondBatchTests(unittest.TestCase):
 def test_exact_seed_set_and_audit(self):
  p=fixture(); self.assertEqual(audit(p,1000,7)["seed_count"],16)
 def test_analyzer_uses_frozen_policy(self):
  self.assertEqual(analyze(fixture(),1000,7)["triggered_seed_count"],8)
 def test_rejects_first_xor_batch(self):
  p=fixture();p["seeds"][0]["seed"]=20261313
  with self.assertRaises(ValueError):audit(p,1000,7)
  with self.assertRaises(ValueError):analyze(p,1000,7)
if __name__=="__main__":unittest.main()
