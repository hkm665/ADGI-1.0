import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from experiments.causal_transportability.aggregate_mmd_exp010_scaling import aggregate
from experiments.causal_transportability.run_mmd_exp010_scaling import scaling_caps
from experiments.causal_transportability.run_mmd_exp010 import SCENARIOS


def make_fixture(root: Path):
    for batch in range(10):
        folder = root / f"batch-{batch}"
        folder.mkdir(parents=True)
        start, stop = batch * 100, (batch + 1) * 100
        rows = []
        for scenario, cfg in SCENARIOS.items():
            for ell in (1.0, 2.0):
                for replicate in range(start, stop):
                    for cap_index, (ns, nt) in enumerate(scaling_caps(cfg["n_source"], cfg["n_target"])):
                        rows.append({
                            "scenario": scenario, "ell": ell, "replicate": replicate,
                            "batch_index": batch, "cap_index": cap_index,
                            "mmd_n_source": ns, "mmd_n_target": nt,
                            "target_interval_covers": True, "source_interval_covers": True,
                            "mmd_bound_covers": True, "target_ate_width": 0.3,
                            "empirical_mmd": 0.05, "mmd_upper": 0.1, "population_mmd": 0.04,
                        })
        rb = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
        sb = b"{}\n"
        (folder / "rows.jsonl").write_bytes(rb)
        (folder / "summary.json").write_bytes(sb)
        provenance = {
            "batch_index": batch, "replicate_start_inclusive": start,
            "replicate_stop_exclusive": stop, "seed": 20261220,
            "runner_sha256": "a" * 64,
            "rows_sha256": hashlib.sha256(rb).hexdigest(),
            "summary_sha256": hashlib.sha256(sb).hexdigest(),
        }
        (folder / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")


class TestScalingAggregator(unittest.TestCase):
    def test_complete_ten_batch_fixture_aggregates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            result = aggregate(root)
            self.assertEqual(result["status"], "VALIDATED_COMPLETE")
            self.assertEqual(result["raw_row_count"], 24000)
            self.assertEqual(result["unique_key_count"], 24000)
            self.assertEqual(result["group_count"], 24)
            self.assertTrue(all(v["replicates"] == 1000 for v in result["results"].values()))
            self.assertTrue(all(v["target_coverage"] == 1.0 for v in result["results"].values()))

    def test_digest_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            p = root / "batch-0" / "rows.jsonl"
            p.write_text(p.read_text() + "{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                aggregate(root)


if __name__ == "__main__":
    unittest.main()
