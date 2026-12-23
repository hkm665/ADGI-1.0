import unittest
from scripts.compare_xor_reproducibility import compare

def fixture(tag):
    rows=[]
    for seed in [20261329,20261330]:
        record={"seed":seed,"parent_fingerprints":{"model_sha256":tag+str(seed)},"final_loss_delta_rollback_minus_keep":0.1,"final_accuracy_delta_rollback_minus_keep":0.2}
        rows.append({"seed":seed,"repeat_1":record,"repeat_2":record,"repeat_1_sha256":tag+str(seed),"repeat_2_sha256":tag+str(seed),"exact":True,"parent_fingerprints_match":True})
    return {"seed_ids":[20261329,20261330],"environment":{"cpu_model":tag},"per_seed":rows}

class CompareXorReproducibilityTests(unittest.TestCase):
    def test_exact_cross_host_reproduction(self):
        result=compare(fixture("same"),fixture("same"))
        self.assertTrue(result["summary"]["all_cross_host_repeat1_exact"])
        self.assertEqual(result["summary"]["parent_fingerprint_match_count"],2)
    def test_detects_cross_host_divergence(self):
        result=compare(fixture("a"),fixture("b"))
        self.assertFalse(result["summary"]["all_cross_host_repeat1_exact"])
        self.assertEqual(result["summary"]["cross_host_repeat1_exact_count"],0)
    def test_rejects_different_seed_sets(self):
        a,b=fixture("same"),fixture("same")
        b["seed_ids"]=[1]
        with self.assertRaises(ValueError):compare(a,b)
if __name__=="__main__":unittest.main()
