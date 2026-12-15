import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import torch

from adgi.native_pretrain import _build_model_config, _build_tokenizer_corpus, build_parser, main
from adgi.native_transformer import NativeTransformerConfig


class NativePretrainArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = SimpleNamespace(vocab_size=128)

    def parse(self, *extra):
        return build_parser().parse_args(["--data", "unused.jsonl", "--output", "unused.pt", *extra])

    def test_bpe_sampler_preserves_short_document_text_and_real_separator(self):
        documents = [
            SimpleNamespace(
                text="target",
                context=(SimpleNamespace(text="state"),),
            )
        ]
        samples = _build_tokenizer_corpus(
            documents, include_context=True, max_bytes=64, seed=5
        )
        self.assertEqual(samples, ["target\\nstate"])

    def test_bpe_sample_is_seeded_and_stratified_across_documents(self):
        documents = [
            SimpleNamespace(text="A" * 100, context=()),
            SimpleNamespace(text="B" * 100, context=()),
            SimpleNamespace(text="C" * 100, context=()),
        ]
        first = _build_tokenizer_corpus(
            documents, include_context=False, max_bytes=96, seed=29
        )
        second = _build_tokenizer_corpus(
            documents, include_context=False, max_bytes=96, seed=29
        )
        self.assertEqual(first, second)
        self.assertEqual({sample[0] for sample in first}, {"A", "B", "C"})
        self.assertLessEqual(sum(len(sample.encode("utf-8")) for sample in first), 96)

    def test_bpe_sampling_is_stratified_by_document_not_context_count(self):
        documents = [
            SimpleNamespace(
                text="A" * 100,
                context=tuple(SimpleNamespace(text="A" * 100) for _ in range(20)),
            ),
            SimpleNamespace(text="B" * 100, context=()),
            SimpleNamespace(text="C" * 100, context=()),
        ]
        samples = _build_tokenizer_corpus(
            documents, include_context=True, max_bytes=96, seed=31
        )
        self.assertEqual({sample[0] for sample in samples}, {"A", "B", "C"})
        self.assertLessEqual(sum(len(sample.encode("utf-8")) for sample in samples), 96)

    def test_bpe_sampling_respects_multibyte_utf8_budget(self):
        documents = [
            SimpleNamespace(text="中文语言模型" * 20, context=()),
            SimpleNamespace(text="数据库训练样本" * 20, context=()),
            SimpleNamespace(text="编程代码语料" * 20, context=()),
        ]
        samples = _build_tokenizer_corpus(
            documents, include_context=False, max_bytes=96, seed=7
        )
        self.assertEqual(len(samples), 3)
        self.assertLessEqual(sum(len(sample.encode("utf-8")) for sample in samples), 96)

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

    def test_cli_executes_real_moe_training_step_and_saves_architecture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            rows = [
                {"id": f"doc-{i}", "text": f"ADGI training document number {i} contains useful language tokens."}
                for i in range(8)
            ]
            corpus.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            checkpoint = root / "moe-native.pt"
            output = io.StringIO()
            with redirect_stdout(output):
                status = main([
                    "--data", str(corpus), "--output", str(checkpoint),
                    "--epochs", "1", "--max-steps", "1",
                    "--batch-size", "1", "--max-seq-len", "16",
                    "--validation-fraction", "0.25",
                    "--d-model", "16", "--layers", "1",
                    "--heads", "2", "--kv-heads", "1", "--d-ff", "32",
                    "--tokenizer-vocab-size", "64", "--tokenizer-sample-bytes", "4096",
                    "--ffn-type", "moe", "--moe-num-experts", "3",
                    "--moe-top-k", "2", "--device", "cpu",
                ])
            self.assertEqual(status, 0)
            self.assertTrue(checkpoint.exists())
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(payload["model_config"]["ffn_type"], "moe")
            self.assertTrue(any("feed_forward.router.weight" in key for key in payload["model_state"]))
            report = json.loads(output.getvalue())
            self.assertEqual(report["model_config"]["ffn_type"], "moe")
            self.assertEqual(report["status"], "training_completed")
            self.assertGreater(report["history"][-1]["moe_aux_loss"], 0.0)

    def test_resume_rejects_explicit_dense_architecture_mismatches(self):
        saved = NativeTransformerConfig(
            vocab_size=128, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, ffn_type="moe",
        ).to_dict()
        for flag, value in (
            ("--d-model", "64"),
            ("--layers", "3"),
            ("--heads", "2"),
            ("--kv-heads", "1"),
            ("--d-ff", "128"),
        ):
            with self.subTest(flag=flag):
                args = self.parse(flag, value)
                with self.assertRaisesRegex(ValueError, "does not match explicit"):
                    _build_model_config(args, self.tokenizer, {"model_config": saved})


    def test_resume_inherits_sequence_and_cognitive_context_flags(self):
        args = self.parse()
        payload = {"tokenizer_metadata": {"corpus": {
            "max_seq_len": 1024,
            "max_context_tokens": 192,
            "cognitive_context_enabled": True,
        }}}
        from adgi.native_pretrain import _resolve_data_config
        _resolve_data_config(args, payload)
        self.assertEqual(args.max_seq_len, 1024)
        self.assertEqual(args.max_context_tokens, 192)
        self.assertTrue(args.use_cognitive_context)

    def test_rejects_explicit_context_budget_when_cognitive_context_is_disabled(self):
        from adgi.native_pretrain import _resolve_data_config
        for args in (
            self.parse("--max-context-tokens", "192"),
            self.parse("--no-use-cognitive-context", "--max-context-tokens", "192"),
        ):
            with self.assertRaisesRegex(ValueError, "requires cognitive context"):
                _resolve_data_config(args)

    def test_allows_zero_context_budget_when_cognitive_context_is_disabled(self):
        from adgi.native_pretrain import _resolve_data_config
        args = self.parse("--no-use-cognitive-context", "--max-context-tokens", "0")
        _resolve_data_config(args)
        self.assertEqual(args.max_context_tokens, 0)
        self.assertFalse(args.use_cognitive_context)

    def test_explicit_sequence_and_context_flags_are_preserved(self):
        args = self.parse("--max-seq-len", "512", "--no-use-cognitive-context")
        payload = {"tokenizer_metadata": {"corpus": {
            "max_seq_len": 1024,
            "max_context_tokens": 192,
            "cognitive_context_enabled": True,
        }}}
        from adgi.native_pretrain import _resolve_data_config
        _resolve_data_config(args, payload)
        self.assertEqual(args.max_seq_len, 512)
        self.assertFalse(args.use_cognitive_context)

    def test_resume_omitted_dense_architecture_flags_inherit_checkpoint(self):
        saved = NativeTransformerConfig(
            vocab_size=128, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, ffn_type="moe",
        ).to_dict()
        config = _build_model_config(
            self.parse(), self.tokenizer, {"model_config": saved}
        )
        self.assertEqual(
            (config.d_model, config.n_layers, config.n_heads, config.n_kv_heads, config.d_ff),
            (32, 2, 4, 2, 64),
        )

    def test_resume_rejects_explicit_architecture_mismatch(self):
        saved = NativeTransformerConfig(vocab_size=128, d_model=32, n_layers=2,
            n_heads=4, n_kv_heads=2, d_ff=64, ffn_type="moe").to_dict()
        with self.assertRaisesRegex(ValueError, "does not match explicit"):
            _build_model_config(self.parse("--ffn-type", "swiglu"),
                                self.tokenizer, {"model_config": saved})


if __name__ == "__main__":
    unittest.main()
