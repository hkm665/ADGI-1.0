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
        import copy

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

        def make_three_group_optimizer(model):
            block = model.layers[24]
            block_parameters = {id(parameter) for parameter in block.parameters()}
            parent_parameters = [
                parameter for parameter in model.parameters()
                if id(parameter) not in block_parameters
            ]
            output_parameters = [block.attention.o_proj.weight, block.feed_forward.down_proj.weight]
            output_ids = {id(parameter) for parameter in output_parameters}
            upstream_parameters = [
                parameter for parameter in block.parameters()
                if id(parameter) not in output_ids
            ]
            optimizer = torch.optim.AdamW(parent_parameters, lr=1e-3, weight_decay=0.0)
            optimizer.add_param_group({"params": output_parameters})
            optimizer.add_param_group({"params": upstream_parameters})
            return optimizer

        def assert_nested_equal(testcase, left, right, path="root"):
            testcase.assertEqual(type(left), type(right), path)
            if isinstance(left, torch.Tensor):
                testcase.assertTrue(torch.equal(left, right), path)
            elif isinstance(left, dict):
                testcase.assertEqual(set(left), set(right), path)
                for key in left:
                    assert_nested_equal(testcase, left[key], right[key], f"{path}.{key}")
            elif isinstance(left, (list, tuple)):
                testcase.assertEqual(len(left), len(right), path)
                for index, (a, b) in enumerate(zip(left, right)):
                    assert_nested_equal(testcase, a, b, f"{path}[{index}]")
            else:
                testcase.assertEqual(left, right, path)

        with tempfile.TemporaryDirectory() as directory:
            parent_checkpoint = Path(directory) / "parent.pt"
            save_native_checkpoint(
                parent_checkpoint, parent, optimizer=parent_optimizer,
                training_state={"global_step": 1, "completed_epochs": 0, "resume_supported": True},
            )
            rng_state = torch.random.get_rng_state().clone()

            for branch in ("joint", "frozen"):
                grown, optimizer, block, _, _ = branch_from_checkpoint(
                    parent_checkpoint, insert_new_layer=True, block_rng_state=rng_state,
                )
                parent_parameters = [
                    parameter for parameter in grown.parameters()
                    if id(parameter) not in {id(p) for p in block.parameters()}
                ]
                output_parameters = [block.attention.o_proj.weight, block.feed_forward.down_proj.weight]
                output_ids = {id(parameter) for parameter in output_parameters}
                upstream_parameters = [
                    parameter for parameter in block.parameters()
                    if id(parameter) not in output_ids
                ]
                for parameter in upstream_parameters:
                    parameter.requires_grad_(False)
                if branch == "frozen":
                    for parameter in parent_parameters:
                        parameter.requires_grad_(False)
                optimizer.add_param_group({"params": output_parameters})
                optimizer.add_param_group({"params": upstream_parameters})

                # Stage A checkpoint: parent policy and output-only trainability must survive reload.
                for parameter in upstream_parameters:
                    parameter.requires_grad_(False)
                stage_a_checkpoint = Path(directory) / f"{branch}-stage-a-49.pt"
                save_native_checkpoint(
                    stage_a_checkpoint, grown, optimizer=optimizer,
                    training_state={
                        "global_step": 2,
                        "completed_epochs": 0,
                        "resume_supported": True,
                        "training_stage": "stage_a",
                        "freeze_policy": {
                            "parent": "frozen" if branch == "frozen" else "trainable",
                            "new_block_output": "trainable",
                            "new_block_upstream": "frozen",
                        },
                    },
                )
                stage_a_restored = build_model(NativeTransformerConfig(**grown.config.to_dict()))
                stage_a_optimizer = make_three_group_optimizer(stage_a_restored)
                stage_a_metadata = load_native_checkpoint(
                    stage_a_checkpoint, stage_a_restored,
                    optimizer=stage_a_optimizer, map_location="cpu",
                    require_trainability_state=True, expected_training_stage="stage_a",
                )
                self.assertTrue(stage_a_metadata["trainability_state_restored"])
                self.assertEqual(stage_a_metadata["training_stage"], "stage_a")
                self.assertEqual(
                    {name: p.requires_grad for name, p in grown.named_parameters()},
                    {name: p.requires_grad for name, p in stage_a_restored.named_parameters()},
                )

                # Advance through output-only Stage A and then unfreeze the new block for Stage B.
                optimizer.zero_grad(set_to_none=True)
                grown(**batch)["loss"].backward()
                optimizer.step()
                for parameter in upstream_parameters:
                    parameter.requires_grad_(True)
                optimizer.zero_grad(set_to_none=True)
                grown(**batch)["loss"].backward()
                optimizer.step()

                checkpoint = Path(directory) / f"{branch}-49.pt"
                save_native_checkpoint(
                    checkpoint, grown, optimizer=optimizer,
                    training_state={
                        "global_step": 3,
                        "completed_epochs": 0,
                        "resume_supported": True,
                        "training_stage": "stage_b",
                        "freeze_policy": {
                            "parent": "frozen" if branch == "frozen" else "trainable",
                            "new_block_output": "trainable",
                            "new_block_upstream": "trainable",
                        },
                    },
                )

                # Preserve an uninterrupted in-memory continuation at the exact checkpoint boundary.
                uninterrupted = build_model(NativeTransformerConfig(**grown.config.to_dict()))
                uninterrupted.load_state_dict(copy.deepcopy(grown.state_dict()))
                for name, parameter in uninterrupted.named_parameters():
                    parameter.requires_grad_(dict(grown.named_parameters())[name].requires_grad)
                uninterrupted_optimizer = make_three_group_optimizer(uninterrupted)
                uninterrupted_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))

                restored = build_model(NativeTransformerConfig(**grown.config.to_dict()))
                restored_optimizer = make_three_group_optimizer(restored)
                restored_metadata = load_native_checkpoint(
                    checkpoint, restored, optimizer=restored_optimizer, map_location="cpu",
                    require_trainability_state=True, expected_training_stage="stage_b",
                )
                self.assertTrue(restored_metadata["optimizer_state_restored"])
                self.assertTrue(restored_metadata["trainability_state_restored"])
                self.assertEqual(restored_metadata["training_stage"], "stage_b")
                self.assertEqual(restored_metadata["training_state"]["global_step"], 3)
                self.assertEqual(
                    {name: p.requires_grad for name, p in grown.named_parameters()},
                    {name: p.requires_grad for name, p in restored.named_parameters()},
                )
                self.assertEqual(len(restored_optimizer.param_groups), 3)

                # Every optimizer tensor and scalar must match before the next update.
                assert_nested_equal(self, optimizer.state_dict(), restored_optimizer.state_dict())
                assert_nested_equal(
                    self, uninterrupted_optimizer.state_dict(), restored_optimizer.state_dict()
                )
                for expected, actual in zip(uninterrupted.parameters(), restored.parameters()):
                    self.assertTrue(torch.equal(expected, actual))

                # Same batch, same optimizer, same model state: resumed and uninterrupted
                # execution must produce exactly the same next update.
                uninterrupted_optimizer.zero_grad(set_to_none=True)
                restored_optimizer.zero_grad(set_to_none=True)
                uninterrupted_loss = uninterrupted(**batch)["loss"]
                restored_loss = restored(**batch)["loss"]
                self.assertTrue(torch.equal(uninterrupted_loss, restored_loss))
                uninterrupted_loss.backward()
                restored_loss.backward()
                uninterrupted_optimizer.step()
                restored_optimizer.step()

                for expected, actual in zip(uninterrupted.parameters(), restored.parameters()):
                    self.assertTrue(torch.equal(expected, actual))
                assert_nested_equal(
                    self, uninterrupted_optimizer.state_dict(), restored_optimizer.state_dict()
                )


if __name__ == "__main__":
    unittest.main()
