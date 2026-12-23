"""Tests for fail-closed paired same-host MKL comparison."""
import unittest
from scripts.audit_xor_paired_mkl_environment import MODES, compare_arms

def payload(tag="same", init="parent"):
    first={"model_sha256":init,"optimizer_sha256":"opt","rng_sha256":"rng"}
    row={"seed":11,"repeat_1":{"initial":first,"batch_sha256":"batch",
         "first_update":{"model_after_sha256":tag}},
         "repeat_2":{"initial":first,"batch_sha256":"batch",
         "first_update":{"model_after_sha256":tag}},"within_runner_exact":True}
    return {"seed_ids":[11],"per_seed":[row],
            "summary":{"within_runner_exact_all":True},
            "environment":{"cpu_model":"test-cpu","runtime_env":{"MKL_CBWR":None}}}

class PairedMKLAuditTests(unittest.TestCase):
    def arms(self, changed=None, init="parent"):
        return {name:payload(tag=("different" if name==changed else "same"),init=init)
                for name,_ in MODES}

    def test_identical_arms_pass_and_report_paired_exactness(self):
        result=compare_arms(self.arms(),[11])
        self.assertTrue(result["initial_state_and_batch_fingerprints_equal_across_all_arms"])
        self.assertTrue(result["summary"]["all_within_mode_repeats_exact"])
        self.assertTrue(result["summary"]["all_paired_treatment_exact"])

    def test_detects_treatment_difference_without_claiming_causality(self):
        result=compare_arms(self.arms(changed="compatible_b1"),[11])
        paired=[x for x in result["comparisons"] if "paired_treatment" in x["comparison"]]
        self.assertTrue(any(not x["all_exact"] for x in paired))
        self.assertIn("does not prove",result["claim_boundary"])

    def test_fails_closed_on_initial_state_mismatch(self):
        arms=self.arms()
        arms["compatible_b1"]=payload(init="different-parent")
        with self.assertRaisesRegex(ValueError,"FAIL_CLOSED"):
            compare_arms(arms,[11])

if __name__=="__main__": unittest.main()
