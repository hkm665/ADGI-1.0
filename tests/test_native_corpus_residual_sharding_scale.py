import tempfile
import unittest
from pathlib import Path

from experiments.adgi_model_output.benchmark_native_corpus_residual_sharding import _sqlite_bytes, run_benchmark
from adgi.native_corpus_residual_sqlite import _pairwise_swap_loss_delta


class NativeCorpusResidualShardingScaleTests(unittest.TestCase):
    def test_pairwise_swap_delta_matches_full_objective(self):
        names = ("train", "validation", "test")
        targets_docs = {"train": 800.0, "validation": 100.0, "test": 100.0}
        targets_bytes = {"train": 8000.0, "validation": 1000.0, "test": 1000.0}
        doc_counts = {"train": 760, "validation": 130, "test": 110}
        byte_counts = {"train": 8200, "validation": 900, "test": 900}
        weight = 0.37

        def objective(docs, sizes):
            doc_loss = sum(((docs[n] - targets_docs[n]) / targets_docs[n]) ** 2 for n in names)
            byte_loss = sum(((sizes[n] - targets_bytes[n]) / targets_bytes[n]) ** 2 for n in names)
            return (1.0 - weight) * doc_loss + weight * byte_loss

        delta = _pairwise_swap_loss_delta(
            doc_counts, byte_counts, targets_docs, targets_bytes, weight,
            "train", "validation", 17, 430, 11, 280,
        )
        projected_docs = dict(doc_counts)
        projected_bytes = dict(byte_counts)
        projected_docs["train"] += 11 - 17
        projected_docs["validation"] += 17 - 11
        projected_bytes["train"] += 280 - 430
        projected_bytes["validation"] += 430 - 280
        self.assertAlmostEqual(
            delta, objective(projected_docs, projected_bytes) - objective(doc_counts, byte_counts),
            places=12,
        )

    def test_cached_residual_pairwise_delta_matches_full_objective(self):
        from adgi.native_corpus_residual_sqlite import _pairwise_swap_loss_delta_from_residuals

        names = ("train", "validation", "test")
        targets_docs = {"train": 800.0, "validation": 100.0, "test": 100.0}
        targets_bytes = {"train": 8000.0, "validation": 1000.0, "test": 1000.0}
        doc_counts = {"train": 760, "validation": 130, "test": 110}
        byte_counts = {"train": 8200, "validation": 900, "test": 900}
        weight = 0.37
        left, right = "train", "validation"

        def objective(docs, sizes):
            doc_loss = sum(((docs[n] - targets_docs[n]) / targets_docs[n]) ** 2 for n in names)
            byte_loss = sum(((sizes[n] - targets_bytes[n]) / targets_bytes[n]) ** 2 for n in names)
            return (1.0 - weight) * doc_loss + weight * byte_loss

        delta = _pairwise_swap_loss_delta_from_residuals(
            (doc_counts[left] - targets_docs[left]) / targets_docs[left],
            (doc_counts[right] - targets_docs[right]) / targets_docs[right],
            (byte_counts[left] - targets_bytes[left]) / targets_bytes[left],
            (byte_counts[right] - targets_bytes[right]) / targets_bytes[right],
            17, 430, 11, 280,
            1.0 / targets_docs[left], 1.0 / targets_docs[right],
            1.0 / targets_bytes[left], 1.0 / targets_bytes[right],
            weight,
        )
        projected_docs = dict(doc_counts)
        projected_bytes = dict(byte_counts)
        projected_docs[left] += 11 - 17
        projected_docs[right] += 17 - 11
        projected_bytes[left] += 280 - 430
        projected_bytes[right] += 430 - 280
        self.assertAlmostEqual(
            delta, objective(projected_docs, projected_bytes) - objective(doc_counts, byte_counts),
            places=12,
        )

    def test_cached_residual_updates_match_recomputed_residuals_after_swap(self):
        names = ("train", "validation", "test")
        targets_docs = {"train": 800.0, "validation": 100.0, "test": 100.0}
        targets_bytes = {"train": 8000.0, "validation": 1000.0, "test": 1000.0}
        doc_counts = {"train": 760, "validation": 130, "test": 110}
        byte_counts = {"train": 8200, "validation": 900, "test": 900}
        inv_docs = {name: 1.0 / targets_docs[name] for name in names}
        inv_bytes = {name: 1.0 / targets_bytes[name] for name in names}
        residual_docs = {name: (doc_counts[name] - targets_docs[name]) * inv_docs[name] for name in names}
        residual_bytes = {name: (byte_counts[name] - targets_bytes[name]) * inv_bytes[name] for name in names}

        doc_counts["train"] += 11 - 17
        doc_counts["validation"] += 17 - 11
        byte_counts["train"] += 280 - 430
        byte_counts["validation"] += 430 - 280
        residual_docs["train"] += (11 - 17) * inv_docs["train"]
        residual_docs["validation"] += (17 - 11) * inv_docs["validation"]
        residual_bytes["train"] += (280 - 430) * inv_bytes["train"]
        residual_bytes["validation"] += (430 - 280) * inv_bytes["validation"]

        for name in names:
            self.assertAlmostEqual(
                residual_docs[name], (doc_counts[name] - targets_docs[name]) / targets_docs[name],
                places=14,
            )
            self.assertAlmostEqual(
                residual_bytes[name], (byte_counts[name] - targets_bytes[name]) / targets_bytes[name],
                places=14,
            )

    def test_batched_component_digest_scan_matches_per_component_digest_with_utf8_ids(self):
        import sqlite3
        from adgi.native_corpus_residual_sqlite import (
            _component_digest, _create_component_digest_table,
        )

        db = sqlite3.connect(":memory:")
        db.execute(
            "CREATE TABLE corpus_group_nodes ("
            "document_id TEXT PRIMARY KEY, parent_id TEXT NOT NULL, component_size INTEGER NOT NULL)"
        )
        rows = [
            ("组-甲-root", "组-甲-root", 2),
            ("组-甲-子", "组-甲-root", 1),
            ("é-root", "é-root", 2),
            ("é-child", "é-root", 1),
            ("z-root", "z-root", 1),
        ]
        db.executemany(
            "INSERT INTO corpus_group_nodes(document_id, parent_id, component_size) VALUES (?, ?, ?)",
            rows,
        )
        self.assertEqual(_create_component_digest_table(db), 3)
        batched = dict(db.execute(
            "SELECT component_id, component_sha256 FROM temp.component_digests"
        ))
        for component_id in ("组-甲-root", "é-root", "z-root"):
            expected, count = _component_digest(db, component_id)
            self.assertEqual(batched[component_id], expected)
            actual_count = db.execute(
                "SELECT document_count FROM temp.component_digests WHERE component_id = ?",
                (component_id,),
            ).fetchone()[0]
            self.assertEqual(actual_count, count)
        db.close()

    def test_sqlite_sampler_finds_nested_shard_database_files(self):
        with tempfile.TemporaryDirectory() as temp:
            nested = Path(temp) / "residual-shards"
            nested.mkdir()
            database = nested / "adgi-split-test.sqlite"
            database.write_bytes(b"x" * 1234)
            self.assertEqual(_sqlite_bytes(Path(temp)), 1234)

    def test_integrated_residual_benchmark_replays_and_conserves_docs_and_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            report = run_benchmark(
                Path(temp) / "balanced",
                documents=600,
                byte_balance_weight=0.5,
            )
            self.assertEqual(report["status"], "VALIDATED")
            self.assertEqual(report["strategy"], "group_aware_residual")
            self.assertEqual(report["algorithm"], "smallest-seed-largest-first-multidimensional-residual-v6-bounded-128-anchor-pairwise-refinement")
            self.assertGreaterEqual(report["refinement_passes"], 1)
            self.assertGreaterEqual(report["pairwise_refinement_passes"], 1)
            self.assertGreater(report["peak_sqlite_file_bytes_sampled"], 0)
            self.assertLess(report["document_max_abs_residual_fraction"], 0.01)
            self.assertLess(report["byte_max_abs_residual_fraction"], 0.01)
            self.assertTrue(report["independent_replay_verified"])
            self.assertEqual(report["replayed_component_count"], report["component_count"])
            self.assertEqual(sum(report["document_actual"].values()), 600)
            self.assertEqual(sum(report["byte_actual"].values()), report["source_corpus_bytes"])
            self.assertEqual(report["shard_bytes"], report["byte_actual"])
            self.assertEqual(set(report["document_counts"]), {"train", "validation", "test"})


    def test_disabled_sampler_uses_one_final_scan_and_records_cpu_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            report = run_benchmark(
                Path(temp) / "sampler-disabled",
                documents=600,
                resource_sampler_enabled=False,
            )
            self.assertEqual(report["status"], "VALIDATED")
            self.assertEqual(report["sqlite_sampler_measurement_mode"], "single_final_scan_after_cleanup_not_a_peak")
            self.assertEqual(report["sqlite_sampler_sample_count"], 1)
            self.assertFalse(report["sqlite_sampler_peak_measurement_available"])
            self.assertIsNone(report["peak_sqlite_file_bytes_sampled"])
            self.assertEqual(report["sqlite_file_bytes_at_final_scan"], 0)
            self.assertGreaterEqual(report["sqlite_sampler_total_scan_seconds"], 0.0)
            self.assertGreater(report["preparation_cpu_seconds"], 0.0)
            self.assertGreater(report["verification_cpu_seconds"], 0.0)

    def test_sampler_rejects_nonpositive_interval(self):
        from experiments.adgi_model_output.benchmark_native_corpus_residual_sharding import _ResourceSampler
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                _ResourceSampler(Path(temp), interval_seconds=0)

    def test_one_indivisible_component_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            report = run_benchmark(
                Path(temp) / "one-component",
                documents=600,
                giant_component_fraction=1.0,
            )
            self.assertEqual(report["status"], "FAILED_CLOSED_EMPTY_PARTITION")
            self.assertIsNone(report["verification_seconds"])
            self.assertIn("at least three components", report["error"])


if __name__ == "__main__":
    unittest.main()
