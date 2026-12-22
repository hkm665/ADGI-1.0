import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_training import save_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.native_transformer_trained_parent_growth import (
    NEW_OPERATIONS,
    branch_from_checkpoint,
    make_batch,
)


class TrainedParentGrowthTests(unittest.TestCase):
    def test_new_task_validation_values_are_disjoint_from_training_values(self):
        train = make_batch(101, 128, new_task=True, validation=False)
        validation = make_batch(102, 128, new_task=True, validation=True)
        self.assertTrue(torch.all((train["input_ids"][:, 1] >= 16) & (train["input_ids"][:, 1] < 24)))
        self.assertTrue(torch.all((validation["input_ids"][:, 1] >= 24) & (validation["input_ids"][:, 1] < 32)))
        for operation, value, target in validation["input_ids"].tolist():
            self.assertEqual(target, 16 + ((value - 16 + NEW_OPERATIONS[operation]) % 16))

    def test_inserted_block_preserves_trained_parent_logits_and_restores_adam_state(self):
        config = NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=48, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=3, max_position_embeddings=8, dropout=0.0,
            ffn_type="swiglu",
        )
        model = build_model(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
        batch = make_batch(103, 4, new_task=False, validation=False)
        optimizer.zero_grad(set_to_none=True)
        model(**batch)["loss"].backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "parent.pt"
            save_native_checkpoint(
                checkpoint, model, optimizer=optimizer,
                training_state={"global_step": 1, "completed_epochs": 0, "resume_supported": True},
            )
            parent = build_model(config)
            parent.load_state_dict(model.state_dict())
            with torch.no_grad():
                expected = parent(batch["input_ids"])["logits"]
            torch.manual_seed(104)
            rng_state = torch.random.get_rng_state().clone()
            grown, restored_optimizer, block, _, metadata = branch_from_checkpoint(
                checkpoint, insert_new_layer=True, block_rng_state=rng_state,
            )
            with torch.no_grad():
                actual = grown(batch["input_ids"])["logits"]
            self.assertTrue(torch.equal(expected, actual))
            self.assertEqual(len(grown.layers), 49)
            self.assertTrue(metadata["optimizer_state_restored"])
            self.assertEqual(len(block.attention.o_proj.weight.shape), 2)
            self.assertGreater(len(restored_optimizer.state), 0)


if __name__ == "__main__":
    unittest.main()
