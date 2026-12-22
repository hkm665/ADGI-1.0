import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.causal_transportability.compare_canonical_dispatch_diagnostics import (
    compare_diagnostics,
)


def diagnostic(offset=0.0, architecture="Haswell"):
    factor = np.eye(4) + offset
    domains = {}
    for name in ("source", "moderate", "severe"):
        domains[name] = {
            "covariance_sha256": "same-cov",
            "standard_normal_sha256": "same-z",
            "canonical_svd_factor": factor.tolist(),
            "canonical_svd_sample": (factor * 2.0).tolist(),
            "canonical_svd_factor_sha256": "same-factor" if offset == 0 else "other-factor",
            "canonical_svd_sample_sha256": "same-sample" if offset == 0 else "other-sample",
            "canonical_svd_reconstruction_frobenius": 0.0,
        }
    return {
        "status": "NON_FORMAL_FIXED_DRAW_FACTOR_DIAGNOSTIC",
        "numerical_environment": {"threadpool_runtime": [{"architecture": architecture}]},
        "covariance_diagnostics": domains,
        "pairwise_empirical_mmd": {
            "source_vs_moderate_canonical_svd_empirical_mmd": 0.1 + offset,
            "source_vs_severe_canonical_svd_empirical_mmd": 0.2 + offset,
        },
    }


class TestCompareCanonicalDispatchDiagnostics(unittest.TestCase):
    def test_compares_factor_deltas_and_random_stream_fingerprints(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "default.json").write_text(json.dumps(diagnostic(0.0, "SkylakeX")))
            (root / "haswell.json").write_text(json.dumps(diagnostic(1e-14, "Haswell")))
            (root / "skylakex.json").write_text(json.dumps(diagnostic(0.0, "SkylakeX")))
            result = compare_diagnostics({
                "default": root / "default.json",
                "haswell": root / "haswell.json",
                "skylakex": root / "skylakex.json",
            })
            item = result["comparisons"]["default_vs_haswell"]
            self.assertTrue(item["same_covariance_and_Z_all_domains"])
            self.assertGreater(item["per_domain"]["source"]["canonical_factor_max_abs_delta"], 0.0)
            self.assertGreater(item["per_domain"]["source"]["canonical_sample_max_abs_delta"], 0.0)
            self.assertEqual(result["comparisons"]["default_vs_skylakex"]["per_domain"]["source"]["canonical_factor_max_abs_delta"], 0.0)

    def test_marks_unsupported_skylakex_as_skipped(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "default.json").write_text(json.dumps(diagnostic()))
            (root / "haswell.json").write_text(json.dumps(diagnostic()))
            (root / "skylakex.json").write_text(json.dumps({"status": "SKIPPED_UNSUPPORTED_HOST_ISA"}))
            result = compare_diagnostics({
                "default": root / "default.json",
                "haswell": root / "haswell.json",
                "skylakex": root / "skylakex.json",
            })
            self.assertEqual(result["comparisons"]["default_vs_skylakex"]["status"], "SKIPPED_UNSUPPORTED_HOST_ISA")


if __name__ == "__main__":
    unittest.main()
