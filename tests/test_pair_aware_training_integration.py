import unittest

try:
    import torch
except ImportError:
    torch = None

from adgi.dialogue_windows import build_pair_aware_answer_windows
from adgi.native_transformer import NativeTransformerConfig, build_model


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class PairAwareTrainingIntegrationTests(unittest.TestCase):
    def test_answer_only_labels_align_with_next_token_loss_after_padding(self):
        torch.manual_seed(20261231)
        windows = build_pair_aware_answer_windows(
            [
                {"user_ids": [20, 21], "assistant_ids": [30, 31, 32, 33, 34]},
                {"user_ids": [22], "assistant_ids": [40, 41]},
            ],
            bos_token_id=1,
            eos_token_id=2,
            user_header_ids=[10],
            assistant_header_ids=[11],
            max_seq_len=10,
            history_cap=4,
            continuation_context_cap=2,
        )
        # Use two real windows with different lengths to exercise right padding.
        selected = [windows[0], windows[-1]]
        width = max(len(row["input_ids"]) for row in selected)
        input_ids = torch.tensor([
            row["input_ids"] + [0] * (width - len(row["input_ids"]))
            for row in selected
        ], dtype=torch.long)
        labels = torch.tensor([
            row["labels"] + [-100] * (width - len(row["labels"]))
            for row in selected
        ], dtype=torch.long)
        attention_mask = torch.tensor([
            [1] * len(row["input_ids"]) + [0] * (width - len(row["input_ids"]))
            for row in selected
        ], dtype=torch.long)

        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        )).train()
        output = model(
            input_ids,
            labels=labels,
            attention_mask=attention_mask,
        )
        shifted = labels[:, 1:].contiguous().view(-1)
        expected_count = int((shifted != -100).sum().item())
        expected_loss = torch.nn.functional.cross_entropy(
            output["logits"][:, :-1, :].contiguous().view(-1, 64),
            shifted,
            ignore_index=-100,
        )
        self.assertEqual(output["loss_token_count"], expected_count)
        self.assertTrue(torch.allclose(output["language_model_loss"], expected_loss))
        self.assertTrue(torch.isfinite(output["loss"]).item())
        output["loss"].backward()
        self.assertIsNotNone(model.lm_head.weight.grad)
        self.assertGreater(model.lm_head.weight.grad.abs().sum().item(), 0.0)

    def test_every_answer_target_and_final_eos_is_counted_once_across_windows(self):
        windows = build_pair_aware_answer_windows(
            [{"user_ids": [20], "assistant_ids": [30, 31, 32, 33, 34, 35]}],
            bos_token_id=1,
            eos_token_id=2,
            user_header_ids=[10],
            assistant_header_ids=[11],
            max_seq_len=8,
            history_cap=0,
            continuation_context_cap=2,
        )
        supervised = [
            label
            for row in windows
            for label in row["labels"][1:]
            if label != -100
        ]
        self.assertEqual(supervised, [30, 31, 32, 33, 34, 35, 2])


if __name__ == "__main__":
    unittest.main()
