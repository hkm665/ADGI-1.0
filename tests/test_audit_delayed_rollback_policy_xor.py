import unittest
from scripts.audit_delayed_rollback_policy_xor import EXPECTED_SEEDS,audit
def fixture():
 return {"seeds":[{"seed":s,"delayed_rollback":{"observed_update_255_validation_loss_delta":0.1 if i%2==0 else -0.1},"final_loss_delta_rollback_minus_keep":-0.02 if i%2==0 else 0.03,"final_accuracy_delta_rollback_minus_keep":0.01 if i%2==0 else -0.01} for i,s in enumerate(EXPECTED_SEEDS)]}
class XorAuditTests(unittest.TestCase):
 def test_exact_xor_seed_set(self):
  r=audit(fixture(),1000,7); self.assertEqual(r["seed_count"],16)
 def test_rejects_other_task_seed_ids(self):
  p=fixture();p["seeds"][0]["seed"]=20261297
  with self.assertRaises(ValueError):audit(p,1000,7)
if __name__=="__main__":unittest.main()
