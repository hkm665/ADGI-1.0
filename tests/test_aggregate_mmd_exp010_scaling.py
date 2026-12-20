import hashlib
import json
import math
import os
import tempfile
import unittest
from unittest.mock import patch
from functools import lru_cache

import numpy as np
from pathlib import Path

from experiments.causal_transportability.aggregate_mmd_exp010_scaling import aggregate
from experiments.causal_transportability.run_mmd_exp010_scaling_batch import wilson_interval
from experiments.causal_transportability.run_mmd_exp010_scaling import scaling_caps
from experiments.causal_transportability.run_mmd_exp010 import (
    ALPHA_MMD, ALPHA_SOURCE, BETA, SCENARIOS, covariance, gaussian_ate,
    draw_replicate, gaussian_rbf_mmd, mmd_upper_bound, source_ate_interval,
)


@lru_cache(maxsize=20000)
def fixture_source_stats(scenario: str, ell: float, replicate: int):
    cfg = SCENARIOS[scenario]
    data_seed = 20261220 + list(SCENARIOS).index(scenario) * 1_000_000 + int(ell * 1000) * 10_000 + replicate
    _, _, treatment, outcome = draw_replicate(data_seed, cfg, ell)
    return source_ate_interval(outcome, treatment)


def batch_artifact_dir(root: Path, batch: int) -> Path:
    attempt = int(os.environ.get("GITHUB_RUN_ATTEMPT", "1"))
    return root / f"ct-exp017-scaling-batch-{batch}-attempt-{attempt}"


def make_fixture(root: Path, total_replicates: int = 1000):
    if total_replicates < 10 or total_replicates % 10:
        raise ValueError("fixture total_replicates must be >=10 and divisible by ten")
    batch_size = total_replicates // 10
    for batch in range(10):
        folder = batch_artifact_dir(root, batch)
        folder.mkdir(parents=True)
        start, stop = batch * batch_size, (batch + 1) * batch_size
        rows = []
        for scenario, cfg in SCENARIOS.items():
            for ell in (1.0, 2.0):
                for replicate in range(start, stop):
                    fixture_estimate, fixture_low, fixture_high, fixture_radius = fixture_source_stats(scenario, ell, replicate)
                    for cap_index, (ns, nt) in enumerate(scaling_caps(cfg["n_source"], cfg["n_target"])):
                        mmd_upper = mmd_upper_bound(0.01, ns, nt, ALPHA_MMD)
                        target_low, target_high = fixture_low - BETA * mmd_upper, fixture_high + BETA * mmd_upper
                        rows.append({
                            "scenario": scenario, "ell": ell, "replicate": replicate,
                            "batch_index": batch, "cap_index": cap_index,
                            "n_source": cfg["n_source"], "n_target": cfg["n_target"],
                            "source_n_treated": cfg["n_source"] // 2,
                            "source_n_control": cfg["n_source"] - cfg["n_source"] // 2,
                            "mmd_n_source": ns, "mmd_n_target": nt,
                            "source_ate_truth": gaussian_ate(covariance("source"), ell),
                            "target_ate_truth": gaussian_ate(covariance(cfg["target_cov"]), ell),
                            "source_ate_estimate": fixture_estimate,
                            "source_ate_radius": fixture_radius,
                            "source_ate_low": fixture_low, "source_ate_high": fixture_high,
                            "population_mmd": gaussian_rbf_mmd(covariance("source"), covariance(cfg["target_cov"]), ell),
                            "empirical_mmd": 0.01,
                            "mmd_upper": mmd_upper,
                            "target_ate_low": target_low,
                            "target_ate_high": target_high,
                            "target_ate_width": target_high - target_low,
                            "target_interval_covers": target_low <= gaussian_ate(covariance(cfg["target_cov"]), ell) <= target_high,
                            "source_interval_covers": fixture_low <= gaussian_ate(covariance("source"), ell) <= fixture_high,
                            "mmd_bound_covers": mmd_upper + 1e-12 >= gaussian_rbf_mmd(covariance("source"), covariance(cfg["target_cov"]), ell),
                        })
        rb = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
        groups = {}
        for row in rows:
            key = f'{row["scenario"]}|ell={row["ell"]:g}|nS={row["mmd_n_source"]}|nT={row["mmd_n_target"]}'
            groups.setdefault(key, []).append(row)
        summary_groups = {}
        for key, group in groups.items():
            n = len(group)
            tc = sum(bool(r["target_interval_covers"]) for r in group)
            sc = sum(bool(r["source_interval_covers"]) for r in group)
            mc = sum(bool(r["mmd_bound_covers"]) for r in group)
            summary_groups[key] = {
                "replicates": n,
                "target_coverage": tc / n, "target_coverage_wilson_95": wilson_interval(tc, n),
                "source_coverage": sc / n, "source_coverage_wilson_95": wilson_interval(sc, n),
                "mmd_bound_coverage": mc / n, "mmd_bound_coverage_wilson_95": wilson_interval(mc, n),
                "mean_target_width": float(sum(r["target_ate_width"] for r in group) / n),
                "median_target_width": float(np.median([r["target_ate_width"] for r in group])),
                "mean_empirical_mmd": float(sum(r["empirical_mmd"] for r in group) / n),
                "mean_mmd_upper": float(sum(r["mmd_upper"] for r in group) / n),
            }
        sb = (json.dumps({
            "experiment": "CT-EXP-017-MMD-subsample-scaling",
            "batch_index": batch,
            "batch_size": batch_size,
            "replicate_start_inclusive": start,
            "replicate_stop_exclusive": stop,
            "total_replicates": total_replicates,
            "seed": 20261220,
            "alpha_source": ALPHA_SOURCE,
            "alpha_mmd": ALPHA_MMD,
            "groups": summary_groups,
        }, sort_keys=True) + "\n").encode()
        (folder / "rows.jsonl").write_bytes(rb)
        (folder / "summary.json").write_bytes(sb)
        provenance = {
            "experiment": "CT-EXP-017-MMD-subsample-scaling",
            "raw_row_count": len(rows),
            "batch_index": batch, "replicate_start_inclusive": start,
            "replicate_stop_exclusive": stop, "seed": 20261220,
            "runner_sha256": hashlib.sha256(Path("experiments/causal_transportability/run_mmd_exp010_scaling_batch.py").read_bytes()).hexdigest(),
            "git_commit_sha": os.environ.get("GITHUB_SHA"),
            "rows_sha256": hashlib.sha256(rb).hexdigest(),
            "summary_sha256": hashlib.sha256(sb).hexdigest(),
        }
        (folder / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")


class TestScalingAggregator(unittest.TestCase):
    def test_downloaded_semantic_fixture_with_small_replicate_count_aggregates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root, total_replicates=10)
            result = aggregate(root, expected_batches=10, total_replicates=10)
            self.assertEqual(result["status"], "VALIDATED_COMPLETE")
            self.assertEqual(result["raw_row_count"], 240)
            self.assertEqual(result["unique_key_count"], 240)
            self.assertEqual(result["group_count"], 24)
            self.assertTrue(any("post-hoc cap selection" in item for item in result["limitations"]))
            self.assertTrue(all(v["replicates"] == 10 for v in result["results"].values()))
            contrasts = result["paired_scaling_contrasts"]
            self.assertEqual(len(contrasts), 6)
            paired_rows = {0: {}, 1: {}}
            for batch in range(10):
                folder = batch_artifact_dir(root, batch)
                for line in (folder / "rows.jsonl").read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    if row["scenario"] == "moderate" and row["ell"] == 1.0 and row["cap_index"] in paired_rows:
                        paired_rows[row["cap_index"]][row["replicate"]] = row
            expected_width_reduction = np.mean([
                paired_rows[0][i]["target_ate_width"] - paired_rows[1][i]["target_ate_width"]
                for i in range(10)
            ])
            observed_width_reduction = contrasts["moderate|ell=1"]["contrasts"][0]["target_width_reduction_vs_512"]["mean"]
            self.assertAlmostEqual(observed_width_reduction, expected_width_reduction, places=12)
            for cell in contrasts.values():
                self.assertEqual(cell["baseline_cap_index"], 0)
                self.assertEqual(len(cell["contrasts"]), 3)
                for contrast in cell["contrasts"]:
                    self.assertEqual(contrast["paired_replicates"], 10)
                    self.assertEqual(
                        contrast["target_coverage_difference_vs_512"]["improved_replicates"]
                        + contrast["target_coverage_difference_vs_512"]["worsened_replicates"]
                        + contrast["target_coverage_difference_vs_512"]["unchanged_replicates"],
                        10,
                    )
                    for metric in (
                        "target_width_reduction_vs_512",
                        "target_coverage_difference_vs_512",
                        "empirical_mmd_reduction_vs_512",
                        "mmd_upper_reduction_vs_512",
                    ):
                        self.assertEqual(len(contrast[metric]["normal_95_ci"]), 2)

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
            for values in result["results"].values():
                coverage = values["target_coverage"]
                lower, upper = values["target_coverage_wilson_95"]
                self.assertGreaterEqual(coverage, 0.0)
                self.assertLessEqual(coverage, 1.0)
                self.assertLessEqual(lower, coverage)
                self.assertGreaterEqual(upper, coverage)


    def test_cap_index_sample_size_mismatch_is_rejected_even_with_matching_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            p = batch_artifact_dir(root, 0) / "rows.jsonl"
            rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
            rows[0]["cap_index"] = (rows[0]["cap_index"] + 1) % 4
            raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
            p.write_bytes(raw)
            prov_path = batch_artifact_dir(root, 0) / "provenance.json"
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            prov["rows_sha256"] = hashlib.sha256(raw).hexdigest()
            prov_path.write_text(json.dumps(prov), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cap_index/sample-size mismatch"):
                aggregate(root)

    def test_scenario_sample_size_mismatch_is_rejected_even_with_matching_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            p = batch_artifact_dir(root, 0) / "rows.jsonl"
            rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
            rows[0]["n_source"] += 1
            raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
            p.write_bytes(raw)
            prov_path = batch_artifact_dir(root, 0) / "provenance.json"
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            prov["rows_sha256"] = hashlib.sha256(raw).hexdigest()
            prov_path.write_text(json.dumps(prov), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "scenario sample-size mismatch"):
                aggregate(root)


    def test_mmd_upper_formula_tamper_is_rejected_even_with_matching_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            p = batch_artifact_dir(root, 0) / "rows.jsonl"
            rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
            rows[0]["mmd_upper"] += 0.01
            raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
            p.write_bytes(raw)
            prov_path = batch_artifact_dir(root, 0) / "provenance.json"
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            prov["rows_sha256"] = hashlib.sha256(raw).hexdigest()
            prov_path.write_text(json.dumps(prov), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "MMD upper bound formula mismatch"):
                aggregate(root)

    def test_analytic_truth_tamper_is_rejected_even_with_matching_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            p = batch_artifact_dir(root, 0) / "rows.jsonl"
            rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
            rows[0]["target_ate_truth"] += 0.01
            raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
            p.write_bytes(raw)
            prov_path = batch_artifact_dir(root, 0) / "provenance.json"
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            prov["rows_sha256"] = hashlib.sha256(raw).hexdigest()
            prov_path.write_text(json.dumps(prov), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "analytic DGP oracle"):
                aggregate(root)





    def test_batch_summary_tamper_is_rejected_even_with_matching_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            summary_path = batch_artifact_dir(root, 0) / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            first_key = next(iter(summary["groups"]))
            summary["groups"][first_key]["target_coverage"] = 0.123
            raw = (json.dumps(summary, sort_keys=True) + "\n").encode()
            summary_path.write_bytes(raw)
            prov_path = batch_artifact_dir(root, 0) / "provenance.json"
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            prov["summary_sha256"] = hashlib.sha256(raw).hexdigest()
            prov_path.write_text(json.dumps(prov), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "batch summary target_coverage mismatch"):
                aggregate(root)

    def test_source_ate_estimate_tamper_is_rejected_even_with_matching_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            p = batch_artifact_dir(root, 0) / "rows.jsonl"
            rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
            rows[0]["source_ate_estimate"] += 0.01
            rows[0]["source_ate_low"] += 0.01
            rows[0]["source_ate_high"] += 0.01
            raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
            p.write_bytes(raw)
            prov_path = batch_artifact_dir(root, 0) / "provenance.json"
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            prov["rows_sha256"] = hashlib.sha256(raw).hexdigest()
            prov_path.write_text(json.dumps(prov), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source ATE estimate does not reproduce from frozen seed"):
                aggregate(root)

    def test_source_ate_radius_tamper_is_rejected_even_with_matching_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            p = batch_artifact_dir(root, 0) / "rows.jsonl"
            rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
            rows[0]["source_ate_radius"] += 0.01
            rows[0]["source_ate_low"] = rows[0]["source_ate_estimate"] - rows[0]["source_ate_radius"]
            rows[0]["source_ate_high"] = rows[0]["source_ate_estimate"] + rows[0]["source_ate_radius"]
            raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
            p.write_bytes(raw)
            prov_path = batch_artifact_dir(root, 0) / "provenance.json"
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            prov["rows_sha256"] = hashlib.sha256(raw).hexdigest()
            prov_path.write_text(json.dumps(prov), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source ATE radius formula mismatch"):
                aggregate(root)

    def test_uniform_forged_runner_digest_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            for p in root.glob("ct-exp017-scaling-batch-*-attempt-*/provenance.json"):
                prov = json.loads(p.read_text(encoding="utf-8"))
                prov["runner_sha256"] = "b" * 64
                p.write_text(json.dumps(prov), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "runner digest does not match aggregator checkout"):
                aggregate(root)


    def test_uniform_alternate_seed_is_rejected_even_when_all_batches_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            for p in root.glob("ct-exp017-scaling-batch-*-attempt-*/provenance.json"):
                prov = json.loads(p.read_text(encoding="utf-8"))
                prov["seed"] = 20261221
                p.write_text(json.dumps(prov), encoding="utf-8")
                summary_path = p.parent / "summary.json"
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                summary["seed"] = 20261221
                raw_summary = (json.dumps(summary, sort_keys=True) + "\n").encode()
                summary_path.write_bytes(raw_summary)
                prov["summary_sha256"] = hashlib.sha256(raw_summary).hexdigest()
                p.write_text(json.dumps(prov), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "preregistered seed"):
                aggregate(root)


    def test_batch_summary_alpha_metadata_tamper_is_rejected_even_with_matching_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            summary_path = batch_artifact_dir(root, 0) / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["alpha_mmd"] = 0.25
            raw = (json.dumps(summary, sort_keys=True) + "\n").encode()
            summary_path.write_bytes(raw)
            prov_path = batch_artifact_dir(root, 0) / "provenance.json"
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            prov["summary_sha256"] = hashlib.sha256(raw).hexdigest()
            prov_path.write_text(json.dumps(prov), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "batch summary alpha_mmd mismatch"):
                aggregate(root)

    def test_batch_summary_replicate_range_tamper_is_rejected_even_with_matching_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            summary_path = batch_artifact_dir(root, 0) / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["replicate_stop_exclusive"] = 99
            raw = (json.dumps(summary, sort_keys=True) + "\n").encode()
            summary_path.write_bytes(raw)
            prov_path = batch_artifact_dir(root, 0) / "provenance.json"
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            prov["summary_sha256"] = hashlib.sha256(raw).hexdigest()
            prov_path.write_text(json.dumps(prov), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "batch summary replicate_stop_exclusive mismatch"):
                aggregate(root)


    def test_unexpected_nested_batch_artifact_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            stray = batch_artifact_dir(root, 0) / "nested" / "untracked.json"
            stray.parent.mkdir()
            stray.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unexpected batch artifact directory contents"):
                aggregate(root)

    def test_artifacts_from_another_workflow_attempt_are_not_mixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            with patch.dict(os.environ, {"GITHUB_RUN_ATTEMPT": "2"}):
                with self.assertRaisesRegex(ValueError, "batch artifact root contents"):
                    aggregate(root)

    def test_unexpected_empty_artifact_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            (root / f"ct-exp017-scaling-batch-unexpected-attempt-{int(os.environ.get('GITHUB_RUN_ATTEMPT', '1'))}").mkdir()
            with self.assertRaisesRegex(ValueError, "unexpected_dirs"):
                aggregate(root)

    def test_artifact_directory_name_must_match_declared_batch_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            provenance_path = batch_artifact_dir(root, 3) / "provenance.json"
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            provenance["batch_index"] = 8
            provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifact directory name does not match batch"):
                aggregate(root)

    def test_extra_orphan_summary_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            extra = root / "orphan" / "summary.json"
            extra.parent.mkdir()
            extra.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "batch artifact root contents"):
                aggregate(root)

    def test_digest_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            p = batch_artifact_dir(root, 0) / "rows.jsonl"
            p.write_text(p.read_text() + "{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                aggregate(root)


if __name__ == "__main__":
    unittest.main()
