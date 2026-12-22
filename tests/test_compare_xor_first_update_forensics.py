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
                "forward_tensor_sha256":{"embedding":"e0","layer_000":"l0"+suffix},
                "gradient_parameter_sha256":{"layers.0.attention.q_proj.weight":"q"+suffix},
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

    def test_localizes_forward_tensor_before_gradient(self):
        a, b = payload("x"), payload("y")
        a["per_seed"][0]["repeat_1"]["first_update"]["loss_hex"] = "same"
        b["per_seed"][0]["repeat_1"]["first_update"]["loss_hex"] = "same"
        a["per_seed"][0]["repeat_1"]["first_update"]["gradient_preclip_sha256"] = "same"
        b["per_seed"][0]["repeat_1"]["first_update"]["gradient_preclip_sha256"] = "same"
        result = compare_payloads({"A":a, "B":b})
        self.assertEqual(
            result["pairwise"][0]["first_mismatch_stage_counts"],
            {"first_update.forward_tensor_sha256.layer_000":1},
        )

    def test_forward_stage_order_follows_model_execution_not_alphabetical_names(self):
        a, b = payload(), payload()
        for item in (a, b):
            row = item["per_seed"][0]["repeat_1"]["first_update"]
            row["loss_hex"] = "same"
            row["forward_tensor_sha256"].update({
                "final_norm": "same-final",
                "lm_head_logits": "same-logits",
                "layer_002": "same-layer-2",
                "layer_010": "same-layer-10",
            })
        arow = a["per_seed"][0]["repeat_1"]["first_update"]["forward_tensor_sha256"]
        brow = b["per_seed"][0]["repeat_1"]["first_update"]["forward_tensor_sha256"]
        arow["final_norm"] = "different-final"
        brow["layer_002"] = "different-layer-2"
        arow["layer_010"] = "different-layer-10"
        result = compare_payloads({"A": a, "B": b})
        self.assertEqual(
            result["pairwise"][0]["first_mismatch_stage_counts"],
            {"first_update.forward_tensor_sha256.layer_002": 1},
        )

    def test_localizes_parameter_gradient(self):
        a, b = payload("x"), payload("y")
        for item in (a, b):
            item["per_seed"][0]["repeat_1"]["first_update"]["loss_hex"] = "same"
            item["per_seed"][0]["repeat_1"]["first_update"]["gradient_preclip_sha256"] = "same"
            item["per_seed"][0]["repeat_1"]["first_update"]["forward_tensor_sha256"]["layer_000"] = "same"
        result = compare_payloads({"A":a, "B":b})
        self.assertEqual(
            result["pairwise"][0]["first_mismatch_stage_counts"],
            {"first_update.gradient_parameter_sha256.layers.0.attention.q_proj.weight":1},
        )

    def test_rejects_seed_mismatch(self):
        a, b = payload(), payload()
        b["seed_ids"] = [8]
        with self.assertRaises(ValueError):
            compare_payloads({"A":a, "B":b})

if __name__ == "__main__":
    unittest.main()
