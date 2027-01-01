import copy
import unittest

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.open_growth_tokenizer import BoundaryAwarePhraseTokenizer
from scripts.experiment_bapl_three_policy_disjoint import _adapt_policy, _rank_policies, _train_minibatches
from scripts.bapl_synthetic_partitions import build_synthetic_bapl_partitions


class ThreePolicyDisjointTests(unittest.TestCase):
    def test_four_data_roles_are_document_disjoint(self):
        parts = build_synthetic_bapl_partitions(42424)
        groups = [set(group) for group in parts]
        for index, group in enumerate(groups):
            self.assertTrue(group)
            for other in groups[index + 1:]:
                self.assertFalse(group & other)

    def test_hybrid_ranking_combines_compression_and_predictive_order(self):
        rows = [
            {"phrase": "A", "net_serialized_bytes_saved": 100, "predictive_nll_nats_per_byte": 4.0},
            {"phrase": "B", "net_serialized_bytes_saved": 80, "predictive_nll_nats_per_byte": 1.0},
            {"phrase": "C", "net_serialized_bytes_saved": 20, "predictive_nll_nats_per_byte": 2.0},
            {"phrase": "D", "net_serialized_bytes_saved": 10, "predictive_nll_nats_per_byte": 3.0},
        ]
        policies = _rank_policies(rows, [b"A", b"C"], [b"B", b"D"], 2)
        self.assertEqual(policies["compression-only"], ["A", "C"])
        self.assertEqual(policies["length-frequency-matched-control"], ["B", "D"])
        self.assertEqual(policies["hybrid-rank-sum"], ["B", "A"])

    def test_policy_adaptation_updates_only_new_embedding_rows(self):
        seed = 1729
        base = BoundaryAwarePhraseTokenizer()
        config = NativeTransformerConfig(
            vocab_size=base.vocab_size, d_model=16, n_layers=1,
            n_heads=2, n_kv_heads=1, d_ff=32, max_seq_len=64,
            dropout=0.0, tie_embeddings=True,
        )
        model = build_model(config)
        optimizer, _ = _train_minibatches(
            model, base, ["模型预测结果。", "系统读取上下文。"],
            steps=1, batch_size=2, lr=1e-3, seed=seed, device="cpu",
        )
        state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        optimizer_state = copy.deepcopy(optimizer.state_dict())
        result = _adapt_policy(
            "test", ["模型"], base, config, state, optimizer_state,
            ["模型预测结果。", "模型读取上下文。"], ["模型预测结果。"],
            seed=seed, steps=2, batch_size=2, lr=1e-3, device="cpu",
        )
        self.assertEqual(result["adaptation_scope"],
            "tied; transformer_and_old_rows_frozen")
        self.assertTrue(result["old_embedding_prefix_preserved"])
        self.assertTrue(result["optimizer_prefix_unchanged_during_adaptation"])
        self.assertTrue(result["tied_embedding_head_preserved"])
        self.assertGreater(result["new_embedding_update_l2"], 0.0)
        self.assertGreater(result["mean_new_embedding_gradient_norm"], 0.0)

    def test_input_only_and_output_only_adaptation_are_isolated_and_matched(self):
        seed = 2718
        base = BoundaryAwarePhraseTokenizer()
        config = NativeTransformerConfig(
            vocab_size=base.vocab_size, d_model=16, n_layers=1,
            n_heads=2, n_kv_heads=1, d_ff=32, max_seq_len=64,
            dropout=0.0, tie_embeddings=True,
        )
        model = build_model(config)
        optimizer, _ = _train_minibatches(
            model, base, ["模型预测结果。", "系统读取上下文。"],
            steps=1, batch_size=2, lr=1e-3, seed=seed, device="cpu",
        )
        state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        optimizer_state = copy.deepcopy(optimizer.state_dict())
        common = dict(
            name="directional", phrases=["模型"], base=base, config=config,
            base_state=state, optimizer_state=optimizer_state,
            adaptation_texts=["模型预测结果。", "模型读取上下文。"],
            heldout_texts=["模型预测结果。"], seed=seed, steps=2,
            batch_size=2, lr=1e-3, device="cpu",
        )
        tied_result = _adapt_policy(**common, adaptation_mode="tied")
        input_result = _adapt_policy(**common, adaptation_mode="input-only")
        output_result = _adapt_policy(**common, adaptation_mode="output-only")
        self.assertEqual(tied_result["optimizer_step_at_adaptation_start"],
            input_result["optimizer_step_at_adaptation_start"])
        self.assertEqual(tied_result["optimizer_step_at_adaptation_start"],
            output_result["optimizer_step_at_adaptation_start"])
        self.assertEqual(input_result["adaptation_target_positions_total"],
            output_result["adaptation_target_positions_total"])
        self.assertEqual(input_result["adaptation_raw_utf8_bytes_total"],
            output_result["adaptation_raw_utf8_bytes_total"])
        for result, mode in ((input_result, "input-only"), (output_result, "output-only")):
            self.assertEqual(result["adaptation_mode"], mode)
            self.assertTrue(result["input_output_rows_initially_equal"])
            self.assertTrue(result["old_embedding_prefix_preserved"])
            self.assertTrue(result["old_output_prefix_preserved"])
            self.assertGreater(result["new_embedding_update_l2"], 0.0)
            self.assertGreater(result["mean_new_embedding_gradient_norm"], 0.0)
            self.assertFalse(result["tied_embedding_head_preserved"])

    def test_fixed_policy_candidates_must_have_valid_predictive_scores(self):
        rows = [
            {"phrase": "A", "net_serialized_bytes_saved": 100, "predictive_nll_nats_per_byte": None},
            {"phrase": "B", "net_serialized_bytes_saved": 80, "predictive_nll_nats_per_byte": 1.0},
            {"phrase": "C", "net_serialized_bytes_saved": 20, "predictive_nll_nats_per_byte": 2.0},
        ]
        with self.assertRaisesRegex(RuntimeError, "valid predictive score"):
            _rank_policies(rows, [b"A"], [b"B"], 1)


if __name__ == "__main__":
    unittest.main()
