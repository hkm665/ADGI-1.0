"""Contract tests for module-boundary comparator."""
import unittest
from scripts.compare_xor_operator_boundary_forensics import compare_payloads

def payload(name, output_hash, exact=True):
    trace = [{"sequence": 0, "module": "layers.0.attention.q_proj", "module_type": "Linear",
        "input_sha256": "in0", "output_sha256": output_hash}]
    first = {"initial": {"model_sha256": "m", "optimizer_sha256": "o", "rng_sha256": "r", "batch_sha256": "b"},
        "module_trace": trace, "loss_hex": "0x1.0p+0", "model_after_sha256": "ma", "optimizer_after_sha256": "oa"}
    second = {"initial": dict(first["initial"]), "module_trace": [dict(trace[0])],
        "loss_hex": first["loss_hex"], "model_after_sha256": "ma", "optimizer_after_sha256": "oa"}
    return {"seed_ids": [7], "environment": {"replica": name},
        "summary": {"within_runner_exact_all": exact},
        "per_seed": [{"seed": 7, "repeat_1": first, "repeat_2": second, "within_runner_exact": exact}]}

class OperatorBoundaryComparatorTests(unittest.TestCase):
    def test_localizes_first_projection_output_difference(self):
        result = compare_payloads({"A": payload("A", "same"), "B": payload("B", "different")})
        self.assertEqual(result["pairwise"][0]["first_mismatch_stage_counts"],
            {"layers.0.attention.q_proj.output": 1})
    def test_rejects_nonrepeatable_replica(self):
        with self.assertRaisesRegex(ValueError, "exactness failed"):
            compare_payloads({"A": payload("A", "same", False), "B": payload("B", "same")})
    def test_rejects_seed_mismatch(self):
        a, b = payload("A", "same"), payload("B", "same"); b["seed_ids"] = [8]
        with self.assertRaisesRegex(ValueError, "identical seed IDs"):
            compare_payloads({"A": a, "B": b})

if __name__ == "__main__": unittest.main()
