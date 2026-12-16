import unittest
import torch
from torch import nn
from adgi.native_lcsi_eval import evaluate_lcsi_ablation, evaluate_lcsi_generation


class _StateSensitiveToyModel(nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.attention = nn.Dropout()
        self.norm = nn.LayerNorm(2)
        self.fail = fail

    def forward(self, input_ids, *, labels=None, attention_mask=None,
                cognitive_state_input_ids=None, cognitive_state_type_ids=None,
                cognitive_state_attention_mask=None, cognitive_state_mode="pooled"):
        if self.fail:
            raise RuntimeError("synthetic forward failure")
        batch, seq = input_ids.shape
        logits = torch.zeros(batch, seq, 10, device=input_ids.device) + self.anchor
        if cognitive_state_input_ids is not None:
            logits[..., 5] += 4.0
            logits[..., 6] += 4.0
        return {"logits": logits}


def _batch():
    return {
        "input_ids": torch.tensor([[1, 5, 6]], dtype=torch.long),
        "labels": torch.tensor([[-100, 5, 6]], dtype=torch.long),
        "attention_mask": torch.ones((1, 3), dtype=torch.long),
        "cognitive_state_input_ids": torch.tensor([[[7]]], dtype=torch.long),
        "cognitive_state_type_ids": torch.tensor([[[0]]], dtype=torch.long),
        "cognitive_state_attention_mask": torch.ones((1, 1, 1), dtype=torch.long),
        "cognitive_state_mode": "cross_attention",
    }


class NativeLCSIEvaluationTests(unittest.TestCase):
    def test_matched_ablation_reports_paired_metrics_and_restores_mixed_modes(self):
        model = _StateSensitiveToyModel()
        model.train()
        model.attention.eval()
        before = [module.training for module in model.modules()]
        report = evaluate_lcsi_ablation(model, [_batch()], device="cpu")
        after = [module.training for module in model.modules()]
        self.assertEqual(before, after)
        self.assertEqual(report["schema"], "adgi-lcsi-matched-ablation-v1")
        self.assertEqual(report["evaluation_type"], "teacher_forced_next_token")
        self.assertEqual(report["cognitive_state_mode"], "cross_attention")
        self.assertEqual(report["cognitive_state_mode"], "cross_attention")
        self.assertTrue(report["weights_identical"])
        self.assertEqual(report["examples"], 1)
        self.assertEqual(report["target_tokens"], 2)
        self.assertGreater(report["without_state_mean_nll"], report["with_state_mean_nll"])
        self.assertEqual(report["examples_with_lower_nll_when_state_supplied"], 1)
        self.assertEqual(len(report["paired_examples"]), 1)

    def test_uncertainty_uses_independent_documents_not_repeated_chunks(self):
        model = _StateSensitiveToyModel()
        first = _batch()
        first["document_ids"] = ["doc-a"]
        second = _batch()
        second["document_ids"] = ["doc-a"]
        repeated = evaluate_lcsi_ablation(model, [first, second], device="cpu")
        self.assertEqual(repeated["examples"], 2)
        self.assertEqual(repeated["independent_document_count"], 1)
        self.assertIsNone(repeated["paired_document_delta_standard_error"])
        self.assertEqual(repeated["uncertainty_unit"], "not_estimable")

        third = _batch()
        third["document_ids"] = ["doc-b"]
        independent = evaluate_lcsi_ablation(model, [first, third], device="cpu")
        self.assertEqual(independent["independent_document_count"], 2)
        self.assertEqual(independent["uncertainty_unit"], "document")
        self.assertIsNotNone(independent["paired_document_delta_standard_error"])


    def test_rejects_partial_document_id_traceability_across_batches(self):
        model = _StateSensitiveToyModel()
        with_ids = _batch()
        with_ids["document_ids"] = ["doc-a"]
        without_ids = _batch()
        with self.assertRaisesRegex(ValueError, "document_ids must be supplied for every batch or none"):
            evaluate_lcsi_ablation(model, [with_ids, without_ids], device="cpu")

    def test_rejects_invalid_document_ids_for_uncertainty_grouping(self):
        model = _StateSensitiveToyModel()
        batch = _batch()
        batch["document_ids"] = [None]
        with self.assertRaisesRegex(ValueError, "one non-empty string ID"):
            evaluate_lcsi_ablation(model, [batch], device="cpu")


    def test_evaluation_restores_mixed_modes_after_forward_exception(self):
        model = _StateSensitiveToyModel(fail=True)
        model.train()
        model.norm.eval()
        before = [module.training for module in model.modules()]
        with self.assertRaisesRegex(RuntimeError, "synthetic forward failure"):
            evaluate_lcsi_ablation(model, [_batch()], device="cpu")
        self.assertEqual(before, [module.training for module in model.modules()])

    def test_matched_ablation_runs_against_real_native_transformer(self):
        from adgi.native_transformer import NativeTransformerConfig, build_model
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=16, n_layers=1, n_heads=2,
            n_kv_heads=1, d_ff=32, max_seq_len=8,
            context_types=6, enable_lcsi=True,
        ))
        batch = {
            "input_ids": torch.tensor([[1, 20, 21, 2]], dtype=torch.long),
            "labels": torch.tensor([[1, 20, 21, 2]], dtype=torch.long),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
            "cognitive_state_input_ids": torch.tensor([[[1, 30, 2]]], dtype=torch.long),
            "cognitive_state_type_ids": torch.zeros((1, 1, 3), dtype=torch.long),
            "cognitive_state_attention_mask": torch.ones((1, 1, 3), dtype=torch.long),
            "cognitive_state_mode": "cross_attention",
        }
        report = evaluate_lcsi_ablation(model, [batch], device="cpu")
        self.assertEqual(report["examples"], 1)
        self.assertEqual(report["target_tokens"], 3)
        self.assertTrue(torch.isfinite(torch.tensor(report["with_state_mean_nll"])))
        self.assertTrue(torch.isfinite(torch.tensor(report["without_state_mean_nll"])))

    def test_paired_free_generation_runs_on_native_transformer(self):
        from adgi.native_transformer import NativeTransformerConfig, build_model, ByteTokenizer
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=16, n_layers=1, n_heads=2,
            n_kv_heads=1, d_ff=32, max_seq_len=16,
            context_types=6, enable_lcsi=True,
        ))
        model.train()
        model.layers[0].attention.eval()
        before = [module.training for module in model.modules()]
        report = evaluate_lcsi_generation(
            model,
            [{
                "id": "heldout-1",
                "prompt": "Answer:",
                "expected": "yes",
                "records": [{"type_id": 0, "text": "The answer is yes."}],
            }],
            tokenizer=ByteTokenizer(),
            max_new_tokens=2,
            cognitive_state_mode="cross_attention",
            device="cpu",
        )
        self.assertEqual(report["schema"], "adgi-lcsi-generation-ablation-v1")
        self.assertEqual(report["evaluation_type"], "paired_greedy_free_generation")
        self.assertTrue(report["weights_identical"])
        self.assertEqual(report["evaluation_data_provenance"], "caller_supplied_unverified")
        self.assertFalse(report["split_membership_verified"])
        self.assertEqual(report["examples"], 1)
        self.assertFalse(report["raw_text_included"])
        self.assertNotIn("expected", report["paired_examples"][0])
        self.assertIn("with_state_exact_match", report)
        self.assertIn("without_state_exact_match", report)
        self.assertEqual(before, [module.training for module in model.modules()])

    def test_generation_evaluation_rejects_tokenizer_vocab_mismatch(self):
        from types import SimpleNamespace
        from adgi.native_transformer import NativeTransformerConfig, build_model, ByteTokenizer
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=16, n_layers=1, n_heads=2,
            n_kv_heads=1, d_ff=32, max_seq_len=16,
            context_types=6, enable_lcsi=True,
        ))
        tokenizer = SimpleNamespace(vocab_size=259)
        with self.assertRaisesRegex(ValueError,"tokenizer vocabulary"):
            evaluate_lcsi_generation(
                model,[{"id":"x","prompt":"p","expected":"x",
                        "records":[{"type_id":0,"text":"fact"}]}],
                tokenizer=tokenizer,max_new_tokens=2,device="cpu",
            )

    def test_generation_evaluation_rejects_out_of_range_context_type(self):
        from adgi.native_transformer import NativeTransformerConfig, build_model, ByteTokenizer
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=16, n_layers=1, n_heads=2,
            n_kv_heads=1, d_ff=32, max_seq_len=16,
            context_types=6, enable_lcsi=True,
        ))
        with self.assertRaisesRegex(ValueError,"invalid state type_id"):
            evaluate_lcsi_generation(
                model,[{"id":"x","prompt":"p","expected":"x",
                        "records":[{"type_id":6,"text":"fact"}]}],
                tokenizer=ByteTokenizer(),max_new_tokens=2,device="cpu",
            )

    def test_generation_evaluation_rejects_context_budget_overflow(self):
        from adgi.native_transformer import NativeTransformerConfig, build_model, ByteTokenizer
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=16, n_layers=1, n_heads=2,
            n_kv_heads=1, d_ff=32, max_seq_len=4,
            context_types=6, enable_lcsi=True,
        ))
        with self.assertRaisesRegex(ValueError, "context budget"):
            evaluate_lcsi_generation(
                model,
                [{"id": "too-long", "prompt": "long prompt", "expected": "x",
                  "records": [{"type_id": 0, "text": "fact"}]}],
                tokenizer=ByteTokenizer(), max_new_tokens=2, device="cpu",
            )

    def test_rejects_mixed_cognitive_state_modes_in_one_ablation(self):
        second = _batch()
        second["cognitive_state_mode"] = "pooled"
        with self.assertRaisesRegex(ValueError,"same cognitive_state_mode"):
            evaluate_lcsi_ablation(_StateSensitiveToyModel(),[_batch(),second],device="cpu")

    def test_rejects_batch_without_typed_state_records(self):
        model = _StateSensitiveToyModel()
        batch = _batch()
        batch.pop("cognitive_state_type_ids")
        with self.assertRaisesRegex(ValueError, "missing fields"):
            evaluate_lcsi_ablation(model, [batch], device="cpu")


if __name__ == "__main__":
    unittest.main()
