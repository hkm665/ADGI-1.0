"""Tests for paired same-host MKL forensic artifact validation."""
import unittest

from scripts.validate_xor_mkl_paired_forensics import validate_payloads


def payload(mode):
    env = {
        "host_node": "runner-host",
        "platform": "Linux-test",
        "cpu_model": "Test CPU",
        "cpu_flags": ["avx2"],
        "cpu_capability": "AVX2",
        "python": "3.12.16",
        "torch": "2.16.0+cpu",
        "torch_build_config_sha256": "build",
        "torch_threads": 1,
        "torch_interop_threads": 1,
        "deterministic_algorithms": True,
        "mkldnn_enabled": False,
        "mkl_available": True,
        "runtime_env": {"MKL_CBWR": None if mode == "default" else "COMPATIBLE"},
    }
    row = {
        "seed": 7,
        "repeat_1": {
            "batch_sha256": "batch",
            "initial": {
                "model_sha256": "model",
                "optimizer_sha256": "optimizer",
                "rng_sha256": "rng",
            },
        },
        "repeat_2": {
            "batch_sha256": "batch",
            "initial": {
                "model_sha256": "model",
                "optimizer_sha256": "optimizer",
                "rng_sha256": "rng",
            },
        },
        "within_runner_exact": True,
    }
    return {
        "environment": env,
        "seed_ids": [7],
        "summary": {"within_runner_exact_all": True},
        "per_seed": [row],
    }


def paired_payloads():
    return {
        f"{replica}-{mode}": payload(mode)
        for replica in ("A", "B", "C", "D")
        for mode in ("default", "compatible")
    }


class PairedMKLForensicsTests(unittest.TestCase):
    def test_accepts_four_identical_host_pairs(self):
        result = validate_payloads(paired_payloads())
        self.assertTrue(result["all_pairs_validated"])
        self.assertEqual(result["replica_pair_count"], 4)

    def test_rejects_different_host(self):
        data = paired_payloads()
        data["A-compatible"]["environment"]["host_node"] = "other-host"
        with self.assertRaisesRegex(ValueError, "environment differs"):
            validate_payloads(data)

    def test_rejects_different_parent_fingerprint(self):
        data = paired_payloads()
        data["B-compatible"]["per_seed"][0]["repeat_1"]["initial"]["model_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "model_sha256 differs"):
            validate_payloads(data)

    def test_rejects_unset_compatible_mode(self):
        data = paired_payloads()
        data["C-compatible"]["environment"]["runtime_env"]["MKL_CBWR"] = None
        with self.assertRaisesRegex(ValueError, "must be COMPATIBLE"):
            validate_payloads(data)

    def test_rejects_missing_replica_mode(self):
        data = paired_payloads()
        del data["D-default"]
        with self.assertRaisesRegex(ValueError, "expected exactly paired artifacts"):
            validate_payloads(data)


if __name__ == "__main__":
    unittest.main()
