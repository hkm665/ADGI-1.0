"""Tests for multi-replica XOR reproducibility comparison."""
import unittest
from scripts.compare_xor_reproducibility_matrix import compare_payloads


def payload(platform, seed=7, suffix="same"):
    parent = {"model_sha256": "m" + suffix, "optimizer_sha256": "o" + suffix, "rng_sha256": "r" + suffix}
    row = {
        "seed": seed,
        "repeat_1_sha256": "rep1" + suffix,
        "repeat_2_sha256": "rep2" + suffix,
        "repeat_1": {"parent_fingerprints": parent},
        "repeat_2": {"parent_fingerprints": parent},
    }
    return {"seed_ids": [seed], "environment": {"platform": platform}, "per_seed": [row]}


class CompareMatrixTests(unittest.TestCase):
    def test_exact_across_observed_aws_and_azure(self):
        result = compare_payloads({
            "A": payload("Linux-6.8-aws-x86_64"),
            "B": payload("Linux-6.8-azure-x86_64"),
        })
        self.assertTrue(result["summary"]["cloud_diversity_observed"])
        self.assertEqual(result["summary"]["cross_cloud_pair_count"], 1)
        self.assertTrue(result["summary"]["all_observed_cross_cloud_pairs_repeat1_exact"])
        self.assertTrue(result["summary"]["all_observed_cross_cloud_pairs_repeat2_exact"])

    def test_different_result_is_reported_not_hidden(self):
        result = compare_payloads({
            "A": payload("Linux-6.8-aws-x86_64"),
            "B": payload("Linux-6.8-azure-x86_64", suffix="different"),
        })
        self.assertFalse(result["summary"]["all_pairwise_repeat1_exact"])
        self.assertFalse(result["summary"]["all_pairwise_parent_repeat1_match"])

    def test_same_cloud_does_not_claim_cross_cloud_coverage(self):
        result = compare_payloads({
            "A": payload("Linux-6.8-azure-x86_64"),
            "B": payload("Linux-6.9-azure-x86_64"),
        })
        self.assertFalse(result["summary"]["cloud_diversity_observed"])
        self.assertIsNone(result["summary"]["all_observed_cross_cloud_pairs_repeat1_exact"])

    def test_seed_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            compare_payloads({
                "A": payload("Linux-6.8-aws-x86_64", seed=7),
                "B": payload("Linux-6.8-azure-x86_64", seed=8),
            })


if __name__ == "__main__":
    unittest.main()
