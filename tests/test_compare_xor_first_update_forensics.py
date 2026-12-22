"""Tests for first-update XOR numerical forensics comparator."""
import unittest
from scripts.compare_xor_first_update_forensics import compare_payloads

def payload(suffix="x"):
    row = {
        "seed": 7,
        "repeat_1": {
            "initial": {"model_sha256":"m0", "optimizer_sha256":"o0", "rng_sha256":"r0"},
            "batch_sha256":"b0",
            "first_update": {
                "loss_hex":"loss"+suffix,
                "gradient_preclip_sha256":"gpre"+suffix,
                "gradient_norm_preclip_hex":"norm"+suffix,
                "gradient_postclip_sha256":"gpost"+suffix,
                "parameter_update_l2_hex":"delta"+suffix,
                "model_after_sha256":"m1"+suffix,
                "optimizer_after_sha256":"o1"+suffix,
            },
        },
        "repeat_2": {},
        "within_runner_exact": True,
    }
    return {
        "seed_ids":[7],
        "environment":{"cpu_model":"test-cpu"},
        "summary":{"within_runner_exact_all":True},
        "per_seed":[row],
    }

class FirstUpdateForensicsTests(unittest.TestCase):
    def test_exact_replicas(self):
        result = compare_payloads({"A":payload(), "B":payload()})
        self.assertTrue(result["summary"]["all_pairs_exact"])

    def test_localizes_first_mismatch_to_loss(self):
        result = compare_payloads({"A":payload("x"), "B":payload("y")})
        pair = result["pairwise"][0]
        self.assertEqual(pair["first_mismatch_stage_counts"], {"first_update.loss_hex":1})

    def test_rejects_seed_mismatch(self):
        a, b = payload(), payload()
        b["seed_ids"] = [8]
        with self.assertRaises(ValueError):
            compare_payloads({"A":a, "B":b})

if __name__ == "__main__":
    unittest.main()
