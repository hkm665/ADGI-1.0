import unittest
from types import SimpleNamespace

from adgi.native_pretrain import _build_model_config, build_parser
from adgi.native_transformer import NativeTransformerConfig


class NativePretrainArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = SimpleNamespace(vocab_size=128)

    def parse(self, *extra):
        return build_parser().parse_args(["--data", "unused.jsonl", "--output", "unused.pt", *extra])

    def test_new_run_defaults_to_dense_swiglu(self):
        config = _build_model_config(self.parse(), self.tokenizer)
        self.assertEqual(config.ffn_type, "swiglu")
        self.assertEqual(config.moe_num_experts, 4)
        self.assertEqual(config.moe_top_k, 2)

    def test_new_run_can_select_moe_and_pin_all_router_settings(self):
        args = self.parse("--ffn-type", "moe", "--moe-num-experts", "6",
                          "--moe-top-k", "2", "--moe-aux-loss-coefficient", "0.03",
                          "--moe-max-routed-tokens", "4096")
        config = _build_model_config(args, self.tokenizer)
        self.assertEqual(config.ffn_type, "moe")
        self.assertEqual(config.moe_num_experts, 6)
        self.assertEqual(config.moe_top_k, 2)
        self.assertAlmostEqual(config.moe_aux_loss_coefficient, 0.03)
        self.assertEqual(config.moe_max_routed_tokens, 4096)

    def test_invalid_moe_configuration_fails_before_training(self):
        args = self.parse("--ffn-type", "moe", "--moe-num-experts", "2", "--moe-top-k", "3")
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            _build_model_config(args, self.tokenizer)

    def test_moe_specific_flags_cannot_be_silently_ignored_by_dense_default(self):
        args = self.parse("--moe-num-experts", "6")
        with self.assertRaisesRegex(ValueError, "require --ffn-type moe"):
            _build_model_config(args, self.tokenizer)

    def test_resume_inherits_saved_moe_architecture_when_flags_are_omitted(self):
        saved = NativeTransformerConfig(vocab_size=128, d_model=32, n_layers=2,
            n_heads=4, n_kv_heads=2, d_ff=64, ffn_type="moe",
            moe_num_experts=6, moe_top_k=2, moe_aux_loss_coefficient=0.03,
            moe_max_routed_tokens=4096).to_dict()
        config = _build_model_config(self.parse(), self.tokenizer, {"model_config": saved})
        self.assertEqual(config.to_dict(), saved)

    def test_resume_rejects_explicit_architecture_mismatch(self):
        saved = NativeTransformerConfig(vocab_size=128, d_model=32, n_layers=2,
            n_heads=4, n_kv_heads=2, d_ff=64, ffn_type="moe").to_dict()
        with self.assertRaisesRegex(ValueError, "does not match explicit"):
            _build_model_config(self.parse("--ffn-type", "swiglu"),
                                self.tokenizer, {"model_config": saved})


if __name__ == "__main__":
    unittest.main()
