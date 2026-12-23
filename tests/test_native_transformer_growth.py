"""Numerical contracts for function-preserving Transformer depth growth."""
import copy
import unittest
from dataclasses import replace

try:
    import torch
except ImportError:
    torch = None

from adgi.native_transformer import NativeTransformerConfig, TransformerBlock, build_model


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeTransformerGrowthTests(unittest.TestCase):
    def config(self, layers=48):
        config = NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=layers, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16,
            max_position_embeddings=32, dropout=0.0, tie_embeddings=True,
        )
        config.validate()
        return config

    def insert_identity_block(self, parent, position):
        child = copy.deepcopy(parent)
        child.config = replace(parent.config, n_layers=len(parent.layers) + 1)
        block = TransformerBlock(child.config)
        torch.nn.init.zeros_(block.attention.o_proj.weight)
        torch.nn.init.zeros_(block.feed_forward.down_proj.weight)
        child.layers.insert(position, block)
        if child.config.n_layers != len(child.layers):
            raise AssertionError("candidate config depth must match actual layer count")
        return child, block

    def test_48_layer_parent_is_logit_identical_after_identity_insert_at_edges_and_middle(self):
        torch.manual_seed(4101)
        parent = build_model(self.config()).eval()
        tokens = torch.randint(4, 64, (2, 9))
        with torch.no_grad():
            expected = parent(tokens)["logits"]
        self.assertEqual(len(parent.layers), 48)
        for position in (0, 24, 48):
            with self.subTest(position=position):
                child, _ = self.insert_identity_block(parent, position)
                child.eval()
                with torch.no_grad():
                    actual = child(tokens)["logits"]
                self.assertTrue(torch.equal(expected, actual))
                self.assertEqual(len(child.layers), 49)
                self.assertEqual(child.config.n_layers, 49)

    def test_staged_activation_reaches_upstream_only_after_output_projection_moves(self):
        torch.manual_seed(4102)
        config = self.config()
        parent = build_model(config)
        child, block = self.insert_identity_block(parent, 24)
        for parameter in child.parameters():
            parameter.requires_grad_(False)
        block.attention.o_proj.weight.requires_grad_(True)
        block.feed_forward.down_proj.weight.requires_grad_(True)
        tokens = torch.randint(4, 64, (2, 9))
        optimizer_a = torch.optim.AdamW(
            [block.attention.o_proj.weight, block.feed_forward.down_proj.weight],
            lr=1e-3, weight_decay=0.1,
        )
        upstream = {
            name: dict(block.named_parameters())[name]
            for name in (
                "attention.q_proj.weight", "attention.k_proj.weight",
                "attention.v_proj.weight", "feed_forward.gate_proj.weight",
                "feed_forward.up_proj.weight",
            )
        }
        upstream_before = {name: p.detach().clone() for name, p in upstream.items()}
        child.train()
        optimizer_a.zero_grad(set_to_none=True)
        loss_a = child(tokens, labels=tokens)["loss"]
        loss_a.backward()
        self.assertGreater(block.attention.o_proj.weight.grad.norm().item(), 0.0)
        self.assertGreater(block.feed_forward.down_proj.weight.grad.norm().item(), 0.0)
        self.assertTrue(all(p.grad is None for p in upstream.values()))
        optimizer_a.step()
        self.assertGreater(block.attention.o_proj.weight.detach().norm().item(), 0.0)
        self.assertGreater(block.feed_forward.down_proj.weight.detach().norm().item(), 0.0)
        self.assertTrue(all(torch.equal(upstream_before[n], p.detach()) for n, p in upstream.items()))

        for parameter in block.parameters():
            parameter.requires_grad_(True)
        optimizer_b = torch.optim.AdamW(block.parameters(), lr=2e-4, weight_decay=0.01)
        optimizer_b.zero_grad(set_to_none=True)
        loss_b = child(tokens, labels=tokens)["loss"]
        loss_b.backward()
        self.assertTrue(all(p.grad is not None for p in upstream.values()))
        self.assertTrue(all(p.grad.norm().item() > 0.0 for p in upstream.values()))

    def test_adamw_weight_decay_changes_upstream_parameter_with_zero_gradient_tensor(self):
        torch.manual_seed(4103)
        config = self.config(layers=2)
        model = build_model(config)
        block = TransformerBlock(config)
        torch.nn.init.zeros_(block.attention.o_proj.weight)
        torch.nn.init.zeros_(block.feed_forward.down_proj.weight)
        model.layers.insert(1, block)
        tokens = torch.randint(4, 64, (2, 9))
        parameter = block.attention.q_proj.weight
        before = parameter.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
        optimizer.zero_grad(set_to_none=False)
        model(tokens, labels=tokens)["loss"].backward()
        self.assertIsNotNone(parameter.grad)
        self.assertEqual(parameter.grad.norm().item(), 0.0)
        optimizer.step()
        self.assertGreater((parameter.detach() - before).norm().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
