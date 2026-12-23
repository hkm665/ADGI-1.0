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
                "backward_tensor_sha256":{"embedding":"be0","layer_000":"bl0"+suffix},
                "backward_tensor_numeric_summaries":{"embedding":{"min":0.0,"max":1.0,"mean":0.5,"rms":0.6,"l2":2.0,"nonfinite_count":0},"layer_000":{"min":-1.0,"max":1.0,"mean":0.0,"rms":0.5,"l2":3.0,"nonfinite_count":0}},
                "forward_tensor_numeric_summaries":{"embedding":{"min":0.0,"max":1.0,"mean":0.5,"rms":0.6,"l2":2.0,"nonfinite_count":0},"layer_000":{"min":-1.0,"max":1.0,"mean":0.0,"rms":0.5,"l2":3.0,"nonfinite_count":0}},
                "gradient_parameter_sha256":{"layers.0.attention.q_proj.weight":"q"+suffix},
                "gradient_parameter_numeric_summaries":{"layers.0.attention.q_proj.weight":{"min":-0.1,"max":0.1,"mean":0.0,"rms":0.02,"l2":0.4,"nonfinite_count":0}},
                "gradient_parameter_samples":{"layers.0.attention.q_proj.weight":{"numel":4,"indices":[0,1,2,3],"values_hex":[float(0.1).hex(),float(0.2).hex(),float(0.3).hex(),float(0.4).hex()]}},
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

    def test_localizes_loss_after_matching_forward_tensors(self):
        a, b = payload("x"), payload("y")
        for item in (a, b):
            row = item["per_seed"][0]["repeat_1"]["first_update"]
            row["forward_tensor_sha256"]["layer_000"] = "same-forward"
        result = compare_payloads({"A":a, "B":b})
        pair = result["pairwise"][0]
        self.assertEqual(pair["first_mismatch_stage_counts"], {"first_update.loss_hex":1})

    def test_forward_mismatch_precedes_loss_mismatch(self):
        result = compare_payloads({"A":payload("x"), "B":payload("y")})
        pair = result["pairwise"][0]
        self.assertEqual(pair["first_mismatch_stage_counts"], {"first_update.forward_tensor_sha256.layer_000":1})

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

    def test_localizes_backward_tensor_before_parameter_gradient(self):
        a, b = payload("x"), payload("y")
        for item in (a, b):
            row = item["per_seed"][0]["repeat_1"]["first_update"]
            row["loss_hex"] = "same"
            row["gradient_preclip_sha256"] = "same"
            row["forward_tensor_sha256"]["layer_000"] = "same"
        result = compare_payloads({"A": a, "B": b})
        self.assertEqual(result["pairwise"][0]["first_mismatch_stage_counts"],
                         {"first_update.backward_tensor_sha256.layer_000": 1})

    def test_localizes_parameter_gradient(self):
        a, b = payload("x"), payload("y")
        for item in (a, b):
            item["per_seed"][0]["repeat_1"]["first_update"]["loss_hex"] = "same"
            item["per_seed"][0]["repeat_1"]["first_update"]["gradient_preclip_sha256"] = "same"
            item["per_seed"][0]["repeat_1"]["first_update"]["forward_tensor_sha256"]["layer_000"] = "same"
            item["per_seed"][0]["repeat_1"]["first_update"]["backward_tensor_sha256"]["layer_000"] = "same"
        result = compare_payloads({"A":a, "B":b})
        self.assertEqual(
            result["pairwise"][0]["first_mismatch_stage_counts"],
            {"first_update.gradient_parameter_sha256.layers.0.attention.q_proj.weight":1},
        )

    def test_numeric_summary_deltas_are_reported_for_forward_and_gradients(self):
        a, b = payload(), payload()
        arow = a["per_seed"][0]["repeat_1"]["first_update"]
        brow = b["per_seed"][0]["repeat_1"]["first_update"]
        brow["forward_tensor_numeric_summaries"]["layer_000"]["max"] = 1.25
        brow["gradient_parameter_numeric_summaries"]["layers.0.attention.q_proj.weight"]["rms"] = 0.03
        brow["backward_tensor_numeric_summaries"]["layer_000"]["rms"] = 0.55
        result = compare_payloads({"A": a, "B": b})
        numeric = result["pairwise"][0]["numeric_summary_deltas_by_seed"]["7"]
        self.assertAlmostEqual(
            numeric["forward"]["layer_000"]["deltas"]["max"], 0.25
        )
        self.assertAlmostEqual(
            numeric["parameter_gradients"]["layers.0.attention.q_proj.weight"]["deltas"]["rms"],
            0.01,
        )
        self.assertAlmostEqual(numeric["backward"]["layer_000"]["deltas"]["rms"], 0.05)

    def test_reports_sampled_gradient_element_differences(self):
        a, b = payload(), payload()
        sample = b["per_seed"][0]["repeat_1"]["first_update"]["gradient_parameter_samples"]["layers.0.attention.q_proj.weight"]
        sample["values_hex"][2] = float(0.3000001).hex()
        result = compare_payloads({"A": a, "B": b})
        differences = result["pairwise"][0]["sampled_gradient_differences_by_seed"]["7"]
        item = differences["layers.0.attention.q_proj.weight"]
        self.assertEqual(item["status"], "sampled-values-differ")
        self.assertEqual(item["first_differences"][0]["index"], 2)

    def test_localizes_first_per_parameter_optimizer_update_difference(self):
        a, b = payload(), payload()
        left = a["per_seed"][0]["repeat_1"]["first_update"]
        right = b["per_seed"][0]["repeat_1"]["first_update"]
        for field in ("loss_hex", "forward_tensor_sha256", "backward_tensor_sha256",
                      "gradient_parameter_sha256", "gradient_preclip_sha256",
                      "gradient_norm_preclip_hex", "gradient_postclip_sha256"):
            right[field] = left[field]
        left["parameter_update_by_parameter"] = {
            "layers.0.attention.q_proj.weight": {
                "before_sha256": "before", "after_sha256": "after-A",
                "delta_sha256": "delta-A"
            }
        }
        right["parameter_update_by_parameter"] = {
            "layers.0.attention.q_proj.weight": {
                "before_sha256": "before", "after_sha256": "after-B",
                "delta_sha256": "delta-B"
            }
        }
        left["optimizer_state_by_parameter"] = right["optimizer_state_by_parameter"] = {}
        right["parameter_update_l2_hex"] = left["parameter_update_l2_hex"]
        result = compare_payloads({"A": a, "B": b})
        self.assertEqual(
            result["pairwise"][0]["first_mismatch_stage_counts"],
            {"first_update.parameter_update_by_parameter.layers.0.attention.q_proj.weight.delta_sha256": 1},
        )

    def test_localizes_optimizer_moment_difference_after_equal_parameter_delta(self):
        a, b = payload(), payload()
        left = a["per_seed"][0]["repeat_1"]["first_update"]
        right = b["per_seed"][0]["repeat_1"]["first_update"]
        for field in ("loss_hex", "forward_tensor_sha256", "backward_tensor_sha256",
                      "gradient_parameter_sha256", "gradient_preclip_sha256",
                      "gradient_norm_preclip_hex", "gradient_postclip_sha256",
                      "parameter_update_l2_hex", "model_after_sha256", "optimizer_after_sha256"):
            right[field] = left[field]
        update = {"before_sha256": "before", "after_sha256": "after", "delta_sha256": "delta"}
        left["parameter_update_by_parameter"] = right["parameter_update_by_parameter"] = {
            "layers.0.weight": update
        }
        left["optimizer_state_by_parameter"] = {
            "layers.0.weight": {"exp_avg": {"sha256": "moment-A"}}
        }
        right["optimizer_state_by_parameter"] = {
            "layers.0.weight": {"exp_avg": {"sha256": "moment-B"}}
        }
        result = compare_payloads({"A": a, "B": b})
        self.assertEqual(
            result["pairwise"][0]["first_mismatch_stage_counts"],
            {"first_update.optimizer_state_by_parameter.layers.0.weight.exp_avg": 1},
        )

    def test_rejects_seed_mismatch(self):
        a, b = payload(), payload()
        b["seed_ids"] = [8]
        with self.assertRaises(ValueError):
            compare_payloads({"A":a, "B":b})

if __name__ == "__main__":
    unittest.main()
