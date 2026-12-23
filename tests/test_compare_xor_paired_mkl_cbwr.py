"""Tests for paired same-host MKL_CBWR comparator."""
import unittest
from scripts.compare_xor_paired_mkl_cbwr import compare_host

def payload(mode, mismatch=False):
    first = {
        "initial": {"model_sha256":"m", "optimizer_sha256":"o", "rng_sha256":"r"},
        "batch_sha256":"b",
        "first_update": {
            "loss_hex":"loss",
            "forward_tensor_sha256":{"embedding":"e","layer_000":"different" if mismatch else "l"},
            "backward_tensor_sha256":{"embedding":"be","layer_000":"bl"},
            "gradient_preclip_sha256":"g","gradient_norm_preclip_hex":"n",
            "gradient_postclip_sha256":"gp","parameter_update_l2_hex":"u",
            "model_after_sha256":"ma","optimizer_after_sha256":"oa",
        },
    }
    return {
        "seed_ids":[7],
        "environment":{
            "cpu_model":"test-cpu","platform":"test-platform","python":"3.12",
            "torch":"2.16","torch_build_config_sha256":"build","cpu_flags":["avx2"],
            "cpu_capability":"AVX2","torch_threads":1,"torch_interop_threads":1,
            "mkldnn_enabled":False,"mkl_backend_available":True,"mkl_backend_enabled":True,"deterministic_algorithms":True,
            "runtime_env":{"MKL_CBWR":"COMPATIBLE" if mode=="compatible" else None},
        },
        "summary":{"within_runner_exact_all":True},
        "per_seed":[{"seed":7,"repeat_1":first,"repeat_2":first,"within_runner_exact":True}],
    }

class PairedMklTests(unittest.TestCase):
    def test_same_host_triplet_and_environment_contrast(self):
        result=compare_host({
            "default_before":payload("default_before"),
            "compatible":payload("compatible", mismatch=True),
            "default_after":payload("default_after"),
        })
        self.assertTrue(result["default_repeat"]["exact"])
        self.assertEqual(result["default_before_vs_compatible"]["mismatch_seed_count"],1)

    def test_rejects_host_environment_drift(self):
        a,b,c=(payload(x) for x in ("default_before","compatible","default_after"))
        c["environment"]["cpu_model"]="different-host"
        with self.assertRaisesRegex(ValueError,"environment changed"):
            compare_host({"default_before":a,"compatible":b,"default_after":c})

    def test_rejects_misconfigured_mode(self):
        a,b,c=(payload(x) for x in ("default_before","compatible","default_after"))
        b["environment"]["runtime_env"]["MKL_CBWR"]=None
        with self.assertRaisesRegex(ValueError,"expected MKL_CBWR"):
            compare_host({"default_before":a,"compatible":b,"default_after":c})

if __name__ == "__main__":
    unittest.main()
