import unittest

from adgi.experimental_capacity_budget import estimate_capacity_budget


class CapacityBudgetAccountingTests(unittest.TestCase):
    def test_fixed_and_dynamic_compact_ffn_macs_match_at_exact_mean_budget(self):
        r, h, n = 128, 256, 10
        fixed = estimate_capacity_budget(
            [r // 2] * n, valid_tokens=n, residual_width=64,
            representation_width=r, ffn_hidden_width=h, execution="compact",
        )
        dynamic = estimate_capacity_budget(
            [r // 4] * 5 + [3 * r // 4] * 5, valid_tokens=n,
            residual_width=64, representation_width=r, ffn_hidden_width=h,
            execution="compact",
        )
        self.assertEqual(dynamic["active_coordinates_total"], fixed["active_coordinates_total"])
        self.assertEqual(dynamic["ffn_linear_macs"], fixed["ffn_linear_macs"])
        self.assertEqual(dynamic["mean_active_coordinates"], r / 2)

    def test_router_overhead_is_reported_separately(self):
        n, r, h, d = 8, 128, 256, 64
        result = estimate_capacity_budget(
            [r // 4] * 4 + [3 * r // 4] * 4, valid_tokens=n,
            residual_width=d, representation_width=r, ffn_hidden_width=h,
            execution="compact", router_enabled=True, router_input_width=d,
        )
        self.assertEqual(result["router_linear_macs"], 3 * d * n)
        self.assertEqual(result["total_counted_macs"],
                         result["ffn_linear_macs"] + result["router_linear_macs"])

    def test_dense_masked_execution_does_not_claim_mask_savings(self):
        r, h, n = 128, 256, 6
        masked = estimate_capacity_budget(
            [r // 4] * n, valid_tokens=n, residual_width=64,
            representation_width=r, ffn_hidden_width=h, execution="dense_masked",
        )
        full = estimate_capacity_budget(
            [r] * n, valid_tokens=n, residual_width=64,
            representation_width=r, ffn_hidden_width=h, execution="dense_masked",
        )
        self.assertEqual(masked["ffn_linear_macs"], full["ffn_linear_macs"])
        self.assertEqual(masked["gather_scatter_min_bytes"], 0)

    def test_compact_reports_minimum_gather_scatter_traffic(self):
        result = estimate_capacity_budget(
            [16, 32, 48], valid_tokens=3, residual_width=64,
            representation_width=64, ffn_hidden_width=128, execution="compact",
            element_size_bytes=2,
        )
        self.assertEqual(result["gather_scatter_min_bytes"], 2 * 96 * 2)

    def test_invalid_counts_and_router_contract_are_rejected(self):
        common = dict(valid_tokens=2, residual_width=64, representation_width=64,
                      ffn_hidden_width=128, execution="compact")
        with self.assertRaises(ValueError):
            estimate_capacity_budget([16], **common)
        with self.assertRaises(TypeError):
            estimate_capacity_budget([16, True], **common)
        with self.assertRaises(ValueError):
            estimate_capacity_budget([16, 16], **common, router_enabled=True)
        with self.assertRaises(ValueError):
            estimate_capacity_budget([16, 16], **common, router_input_width=64)


if __name__ == "__main__":
    unittest.main()
