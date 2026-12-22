import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_training import load_native_checkpoint, save_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.native_transformer_trained_parent_growth import (
    OLD_OPERATIONS,
    block_contribution,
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

    def test_time_resolved_block_ablation_reports_full_and_bypassed_metrics(self):
        config = NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=4, max_position_embeddings=8, dropout=0.0,
            ffn_type="swiglu",
        )
        model = build_model(config)
        block = model.layers[0]
        old_batch = make_batch(107, 8, task="old", validation=True)
        new_batch = make_batch(108, 8, task="composition", validation=True)
        original_o = block.attention.o_proj.weight.detach().clone()
        original_down = block.feed_forward.down_proj.weight.detach().clone()

        result = block_contribution(model, block, old_batch, new_batch)

        self.assertIn("full_model", result)
        self.assertIn("bypassed_new_block", result)
        for task in ("old_task", "new_task"):
            self.assertIn("loss", result["full_model"][task])
            self.assertIn("accuracy", result["full_model"][task])
            self.assertIn("loss", result["bypassed_new_block"][task])
            self.assertIn("accuracy", result["bypassed_new_block"][task])
        self.assertTrue(torch.equal(original_o, block.attention.o_proj.weight))
        self.assertTrue(torch.equal(original_down, block.feed_forward.down_proj.weight))

    def test_inserted_block_preserves_trained_parent_logits_and_restores_adam_state(self):
        config = NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=48, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=4, max_position_embeddings=8, dropout=0.0,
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
            parent_config = config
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

    def test_49_layer_three_group_optimizer_checkpoint_resumes_for_frozen_and_joint_parent(self):
        config = NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=48, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=4, max_position_embeddings=8, dropout=0.0,
            ffn_type="swiglu",
        )
        parent = build_model(config)
        parent_optimizer = torch.optim.AdamW(parent.parameters(), lr=1e-3, weight_decay=0.0)
        batch = make_batch(106, 8, task="old", validation=False)
        parent_optimizer.zero_grad(set_to_none=True)
        parent(**batch)["loss"].backward()
        parent_optimizer.step()

        with tempfile.TemporaryDirectory() as directory:
            parent_checkpoint = Path(directory) / "parent.pt"
            save_native_checkpoint(
                parent_checkpoint, parent, optimizer=parent_optimizer,
                training_state={"global_step": 1, "completed_epochs": 0, "resume_supported": True},
            )
            rng_state = torch.random.get_rng_state().clone()

            for branch in ("joint", "frozen"):
                grown, optimizer, block, parent_initial, metadata = branch_from_checkpoint(
                    parent_checkpoint, insert_new_layer=True, block_rng_state=rng_state,
                )
                parent_parameters = [parameter for parameter, _ in parent_initial]
                output_parameters = [block.attention.o_proj.weight, block.feed_forward.down_proj.weight]
                output_ids = {id(parameter) for parameter in output_parameters}
                upstream_parameters = [
                    parameter for parameter in block.parameters() if id(parameter) not in output_ids
                ]
                for parameter in upstream_parameters:
                    parameter.requires_grad_(False)
                if branch == "frozen":
                    for parameter in parent_parameters:
                        parameter.requires_grad_(False)
                optimizer.add_param_group({"params": output_parameters})

                optimizer.zero_grad(set_to_none=True)
                grown(**batch)["loss"].backward()
                optimizer.step()

                for parameter in upstream_parameters:
                    parameter.requires_grad_(True)
                optimizer.add_param_group({"params": upstream_parameters})
                optimizer.zero_grad(set_to_none=True)
                grown(**batch)["loss"].backward()
                optimizer.step()

                checkpoint = Path(directory) / f"{branch}-49.pt"
                save_native_checkpoint(
                    checkpoint, grown, optimizer=optimizer,
                    training_state={"global_step": 3, "completed_epochs": 0, "resume_supported": True},
                )

                restored = build_model(NativeTransformerConfig(**grown.config.to_dict()))
                restored_block = restored.layers[24]
                restored_block_parameters = {id(parameter) for parameter in restored_block.parameters()}
                restored_parent_parameters = [
                    parameter for parameter in restored.parameters()
                    if id(parameter) not in restored_block_parameters
                ]
                restored_output_parameters = [
                    restored_block.attention.o_proj.weight,
                    restored_block.feed_forward.down_proj.weight,
                ]
                restored_output_ids = {id(parameter) for parameter in restored_output_parameters}
                restored_upstream_parameters = [
                    parameter for parameter in restored_block.parameters()
                    if id(parameter) not in restored_output_ids
                ]
                if branch == "frozen":
                    for parameter in restored_parent_parameters:
                        parameter.requires_grad_(False)
                restored_optimizer = torch.optim.AdamW(
                    restored_parent_parameters, lr=1e-3, weight_decay=0.0,
                )
                restored_optimizer.add_param_group({"params": restored_output_parameters})
                restored_optimizer.add_param_group({"params": restored_upstream_parameters})
                restored_metadata = load_native_checkpoint(
                    checkpoint, restored, optimizer=restored_optimizer, map_location="cpu",
                )
                self.assertTrue(restored_metadata["optimizer_state_restored"])
                self.assertEqual(restored_metadata["training_state"]["global_step"], 3)
                self.assertEqual(len(restored_optimizer.param_groups), 3)
                self.assertGreater(len(restored_optimizer.state), 0)

                restored_optimizer.zero_grad(set_to_none=True)
                restored(**batch)["loss"].backward()
                restored_optimizer.step()


if __name__ == "__main__":
    unittest.main()
