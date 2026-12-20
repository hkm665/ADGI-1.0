import tempfile
import unittest
from pathlib import Path

from experiments.adgi_model_output.benchmark_native_corpus_residual_sharding import _sqlite_bytes, run_benchmark
from adgi.native_corpus_residual_sqlite import _objective_after_swap


class NativeCorpusResidualShardingScaleTests(unittest.TestCase):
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


    def test_pairwise_swap_fast_objective_matches_reference_exactly(self):
        import random

        rng = random.Random(20261221)
        names = ("train", "validation", "test")
        for _ in range(500):
            doc_counts = {name: rng.randint(1, 100000) for name in names}
            byte_counts = {name: rng.randint(1, 10000000) for name in names}
            targets_docs = {name: rng.uniform(1, 100000) for name in names}
            targets_bytes = {name: rng.uniform(1, 10000000) for name in names}
            weight = rng.random()
            current_split, partner_split = rng.sample(names, 2)
            doc_delta = rng.randint(-1000, 1000)
            byte_delta = rng.randint(-100000, 100000)

            projected_docs = dict(doc_counts)
            projected_bytes = dict(byte_counts)
            projected_docs[current_split] += doc_delta
            projected_bytes[current_split] += byte_delta
            projected_docs[partner_split] -= doc_delta
            projected_bytes[partner_split] -= byte_delta
            doc_loss = sum(
                ((projected_docs[name] - targets_docs[name]) / targets_docs[name]) ** 2
                for name in names
            )
            byte_loss = sum(
                ((projected_bytes[name] - targets_bytes[name]) / targets_bytes[name]) ** 2
                for name in names
            )
            expected = (1.0 - weight) * doc_loss + weight * byte_loss
            actual = _objective_after_swap(
                doc_counts, byte_counts, targets_docs, targets_bytes, weight,
                current_split, partner_split, doc_delta, byte_delta,
            )
            self.assertEqual(actual, expected)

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
