"""Contract tests for the XOR internal SDPA forensic comparator."""
import unittest
from scripts.compare_xor_sdpa_internal_forensics import compare_payloads

def payload(name,trace,repeat=True,seed=7):
    row={"seed":seed,"repeat_1":{"initial":{"model_sha256":"m","optimizer_sha256":"o","rng_sha256":"r","batch_sha256":"b"},
         "trace":trace,"loss_hex":"0x1.0p+0","gradient_sha256":"g"},
         "repeat_2":{"initial":{"model_sha256":"m","optimizer_sha256":"o","rng_sha256":"r","batch_sha256":"b"},
         "trace":dict(trace),"loss_hex":"0x1.0p+0","gradient_sha256":"g"},"within_runner_exact":repeat}
    return {"seed_ids":[seed],"environment":{"replica":name},"summary":{"within_runner_exact_all":repeat},"per_seed":[row]}

class SDPAComparatorTests(unittest.TestCase):
    def test_localizes_first_rope_tensor_difference(self):
        a=payload("A",{"layer_000.rope.q_input":{"sha256":"x"},"layer_000.sdpa.output":{"sha256":"same"}})
        b=payload("B",{"layer_000.rope.q_input":{"sha256":"y"},"layer_000.sdpa.output":{"sha256":"same"}})
        result=compare_payloads({"A":a,"B":b})
        self.assertEqual(result["pairwise"][0]["first_mismatch_stage_counts"],{"layer_000.rope.q_input":1})
    def test_localizes_sdpa_output_difference_after_equal_inputs(self):
        common={"layer_000.sdpa.q":{"sha256":"q"},"layer_000.sdpa.k":{"sha256":"k"},"layer_000.sdpa.v":{"sha256":"v"}}
        a=payload("A",{**common,"layer_000.sdpa.output":{"sha256":"x"}})
        b=payload("B",{**common,"layer_000.sdpa.output":{"sha256":"y"}})
        result=compare_payloads({"A":a,"B":b})
        self.assertEqual(result["pairwise"][0]["first_mismatch_stage_counts"],{"layer_000.sdpa.output":1})
    def test_equal_replicas_are_exact(self):
        p=payload("A",{"layer_000.sdpa.output":{"sha256":"same"}})
        q=payload("B",{"layer_000.sdpa.output":{"sha256":"same"}})
        result=compare_payloads({"A":p,"B":q})
        self.assertTrue(result["summary"]["all_pairs_exact"])
    def test_rejects_nonrepeatable_replica(self):
        with self.assertRaisesRegex(ValueError,"exactness failed"):
            compare_payloads({"A":payload("A",{},False),"B":payload("B",{})})
    def test_rejects_seed_mismatch(self):
        a,b=payload("A",{}),payload("B",{})
        b["seed_ids"]=[8]
        with self.assertRaisesRegex(ValueError,"identical seed IDs"):
            compare_payloads({"A":a,"B":b})
if __name__=="__main__": unittest.main()
