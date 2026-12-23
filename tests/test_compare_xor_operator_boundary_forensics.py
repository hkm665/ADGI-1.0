"""Contract tests for module-boundary comparator numeric diagnostics."""
import unittest
from scripts.compare_xor_operator_boundary_forensics import compare_payloads


def payload(name, output_hash, exact=True, gradient=1.0, update=0.25):
    trace = [{"sequence": 0, "module": "layers.0.attention.q_proj", "module_type": "Linear",
        "input_sha256": "in0", "output_sha256": output_hash}]
    first = {"initial": {"model_sha256": "m", "optimizer_sha256": "o", "rng_sha256": "r", "batch_sha256": "b"},
        "module_trace": trace, "loss_hex": "0x1.0p+0", "gradient_norm_pre_clip": gradient,
        "parameter_update_l2": update, "model_after_sha256": "ma", "optimizer_after_sha256": "oa"}
    second = {**first, "initial": dict(first["initial"]), "module_trace": [dict(trace[0])]}
    return {"seed_ids": [7], "environment": {"replica": name},
        "summary": {"within_runner_exact_all": exact},
        "per_seed": [{"seed": 7, "repeat_1": first, "repeat_2": second, "within_runner_exact": exact}]}


class OperatorBoundaryComparatorTests(unittest.TestCase):
    def test_localizes_first_projection_output_difference(self):
        result = compare_payloads({"A": payload("A", "same"), "B": payload("B", "different")})
        self.assertEqual(result["pairwise"][0]["first_mismatch_stage_counts"],
            {"layers.0.attention.q_proj.output": 1})

    def test_quantifies_gradient_norm_difference(self):
        result = compare_payloads({"A": payload("A", "same", gradient=2.0),
                                   "B": payload("B", "same", gradient=1.5)})
        row = result["pairwise"][0]["per_seed"]["7"]
        self.assertEqual(row["first_mismatch_stage"], "gradient_norm_pre_clip")
        self.assertEqual(row["gradient_norm_pre_clip"]["absolute_delta"], 0.5)
        self.assertEqual(row["gradient_norm_pre_clip"]["relative_delta"], 0.25)

    def test_quantifies_parameter_update_difference_after_equal_gradient(self):
        result = compare_payloads({"A": payload("A", "same", update=0.25),
                                   "B": payload("B", "same", update=0.20)})
        row = result["pairwise"][0]["per_seed"]["7"]
        self.assertEqual(row["first_mismatch_stage"], "parameter_update_l2")
        self.assertAlmostEqual(row["parameter_update_l2"]["absolute_delta"], 0.05)
        self.assertAlmostEqual(row["parameter_update_l2"]["relative_delta"], 0.2)

    def test_zero_values_have_defined_relative_delta(self):
        result = compare_payloads({"A": payload("A", "same", gradient=0.0),
                                   "B": payload("B", "same", gradient=0.0)})
        metric = result["pairwise"][0]["per_seed"]["7"]["gradient_norm_pre_clip"]
        self.assertEqual(metric["relative_delta"], 0.0)
        self.assertTrue(metric["exact"])

    def test_non_finite_metric_is_reported_not_serialized_as_delta(self):
        result = compare_payloads({"A": payload("A", "same", gradient=float("nan")),
                                   "B": payload("B", "same", gradient=1.0)})
        metric = result["pairwise"][0]["per_seed"]["7"]["gradient_norm_pre_clip"]
        self.assertFalse(metric["comparable"])
        self.assertEqual(metric["reason"], "non_finite")

    def test_rejects_nonrepeatable_replica(self):
        with self.assertRaisesRegex(ValueError, "exactness failed"):
            compare_payloads({"A": payload("A", "same", False), "B": payload("B", "same")})

    def test_rejects_seed_mismatch(self):
        a, b = payload("A", "same"), payload("B", "same"); b["seed_ids"] = [8]
        with self.assertRaisesRegex(ValueError, "identical seed IDs"):
            compare_payloads({"A": a, "B": b})


if __name__ == "__main__": unittest.main()
