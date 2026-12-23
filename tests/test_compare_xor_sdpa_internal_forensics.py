"""Contract tests for the XOR internal SDPA forensic comparator."""
import unittest
from scripts.compare_xor_sdpa_internal_forensics import compare_payloads

def payload(name,trace,repeat=True,seed=7,order=None):
    row={"seed":seed,"repeat_1":{"initial":{"model_sha256":"m","optimizer_sha256":"o","rng_sha256":"r","batch_sha256":"b"},
         "trace":trace,"trace_order":order or list(trace),"loss_hex":"0x1.0p+0","gradient_sha256":"g"},
         "repeat_2":{"initial":{"model_sha256":"m","optimizer_sha256":"o","rng_sha256":"r","batch_sha256":"b"},
         "trace":dict(trace),"trace_order":order or list(trace),"loss_hex":"0x1.0p+0","gradient_sha256":"g"},"within_runner_exact":repeat}
    return {"seed_ids":[seed],"environment":{"replica":name},"summary":{"within_runner_exact_all":repeat},"per_seed":[row]}

class SDPAComparatorTests(unittest.TestCase):
    def test_uses_execution_order_not_alphabetical_key_order(self):
        order=["embedding.output","layer_000.rope.q_input","layer_000.rope.k_input","embedding.backward"]
        a=payload("A",{"embedding.output":{"sha256":"same"},"layer_000.rope.q_input":{"sha256":"x"},
          "layer_000.rope.k_input":{"sha256":"k"},"embedding.backward":{"sha256":"g"}},order=order)
        b=payload("B",{"embedding.output":{"sha256":"same"},"layer_000.rope.q_input":{"sha256":"y"},
          "layer_000.rope.k_input":{"sha256":"k"},"embedding.backward":{"sha256":"g"}},order=order)
        result=compare_payloads({"A":a,"B":b})
        self.assertEqual(result["pairwise"][0]["first_mismatch_stage_counts"],{"layer_000.rope.q_input":1})
    def test_localizes_sdpa_output_difference_after_equal_inputs(self):
        common={"layer_000.sdpa.q":{"sha256":"q"},"layer_000.sdpa.k":{"sha256":"k"},"layer_000.sdpa.v":{"sha256":"v"}}
        order=list(common)+["layer_000.sdpa.output"]
        a=payload("A",{**common,"layer_000.sdpa.output":{"sha256":"x"}},order=order)
        b=payload("B",{**common,"layer_000.sdpa.output":{"sha256":"y"}},order=order)
        result=compare_payloads({"A":a,"B":b})
        self.assertEqual(result["pairwise"][0]["first_mismatch_stage_counts"],{"layer_000.sdpa.output":1})
    def test_equal_replicas_are_exact(self):
        p=payload("A",{"layer_000.sdpa.output":{"sha256":"same"}})
        q=payload("B",{"layer_000.sdpa.output":{"sha256":"same"}})
        self.assertTrue(compare_payloads({"A":p,"B":q})["summary"]["all_pairs_exact"])
    def test_rejects_nonrepeatable_replica(self):
        with self.assertRaisesRegex(ValueError,"exactness failed"):
            compare_payloads({"A":payload("A",{},False),"B":payload("B",{})})
    def test_rejects_seed_mismatch(self):
        a,b=payload("A",{}),payload("B",{})
        b["seed_ids"]=[8]
        with self.assertRaisesRegex(ValueError,"identical seed IDs"):
            compare_payloads({"A":a,"B":b})
if __name__=="__main__": unittest.main()
