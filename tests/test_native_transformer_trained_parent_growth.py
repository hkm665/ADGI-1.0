import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_training import save_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.native_transformer_trained_parent_growth import (
    OLD_OPERATIONS,
    branch_from_checkpoint,
    make_batch,
    make_mixed_batch,
)


class TrainedParentGrowthTests(unittest.TestCase):
    def test_composition_uses_only_seen_operator_tokens_and_held_out_values(self):
        train = make_batch(101, 128, task="composition", validation=False)
        validation = make_batch(102, 128, task="composition", validation=True)
        for batch, low, high in ((train, 16, 24), (validation, 24, 32)):
            self.assertTrue(torch.all((batch["input_ids"][:, 0] >= 4) & (batch["input_ids"][:, 0] <= 7)))
            self.assertTrue(torch.all((batch["input_ids"][:, 1] >= 4) & (batch["input_ids"][:, 1] <= 7)))
            self.assertTrue(torch.all((batch["input_ids"][:, 2] >= low) & (batch["input_ids"][:, 2] < high)))
            for first, second, value, target in batch["input_ids"].tolist():
                expected = 16 + ((value - 16 + OLD_OPERATIONS[first] + OLD_OPERATIONS[second]) % 16)
                self.assertEqual(target, expected)

    def test_mixed_training_batch_contains_old_and_composition_examples(self):
        batch = make_mixed_batch(103, 32)
        old_rows = batch["attention_mask"][:, 3].eq(0)
        new_rows = batch["attention_mask"][:, 3].eq(1)
        self.assertEqual(int(old_rows.sum()), 16)
        self.assertEqual(int(new_rows.sum()), 16)
        self.assertTrue(torch.all(batch["labels"][old_rows, 2].ne(-100)))
        self.assertTrue(torch.all(batch["labels"][new_rows, 3].ne(-100)))

    def test_inserted_block_preserves_trained_parent_logits_and_restores_adam_state(self):
        config = NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=48, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=3, max_position_embeddings=8, dropout=0.0,
            ffn_type="swiglu",
        )
        model = build_model(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
        batch = make_batch(104, 4, task="old", validation=False)
        optimizer.zero_grad(set_to_none=True)
        model(**batch)["loss"].backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "parent.pt"
            save_native_checkpoint(
                checkpoint, model, optimizer=optimizer,
                training_state={"global_step": 1, "completed_epochs": 0, "resume_supported": True},
            )
            parent_config = NativeTransformerConfig(**{**config.to_dict(), "max_seq_len": 4})
            parent = build_model(parent_config)
            parent.load_state_dict(model.state_dict())
            with torch.no_grad():
                expected = parent(batch["input_ids"], attention_mask=batch["attention_mask"])["logits"]
            torch.manual_seed(105)
            rng_state = torch.random.get_rng_state().clone()
            grown, restored_optimizer, block, _, metadata = branch_from_checkpoint(
                checkpoint, insert_new_layer=True, block_rng_state=rng_state,
            )
            with torch.no_grad():
                actual = grown(batch["input_ids"], attention_mask=batch["attention_mask"])["logits"]
            self.assertTrue(torch.equal(expected, actual))
            self.assertEqual(len(grown.layers), 49)
            self.assertTrue(metadata["optimizer_state_restored"])
            self.assertEqual(len(block.attention.o_proj.weight.shape), 2)
            self.assertGreater(len(restored_optimizer.state), 0)


if __name__ == "__main__":
    unittest.main()
