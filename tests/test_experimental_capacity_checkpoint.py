import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None

from adgi.experimental_capacity_checkpoint import (
    restore_capacity_pilot_checkpoint,
    save_capacity_pilot_checkpoint,
)


@unittest.skipIf(torch is None, "PyTorch is required")
class DynamicCapacityCheckpointTests(unittest.TestCase):
    def config(self):
        return {
            "representation_width": 16,
            "capacity_levels": [4, 8, 12],
            "temperature": 1.0,
            "routing_rule": "stable_rank_quota_v1",
            "gradient_estimator": "straight_through_v1",
        }

    def build(self, seed):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 3))
        return model, torch.optim.AdamW(model.parameters(), lr=1e-3)

    def step(self, model, optimizer, x, target):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x) - target).square().mean()
        loss.backward()
        optimizer.step()
        return float(loss.detach())

    def test_model_router_and_optimizer_round_trip_without_mutating_live_objects(self):
        model, optimizer = self.build(41)
        x, target = torch.randn(4, 5), torch.randn(4, 3)
        self.step(model, optimizer, x, target)
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capacity.pt"
            save_capacity_pilot_checkpoint(path, model, optimizer, routing_config=self.config(), step=1)
            fresh_model, fresh_optimizer = self.build(99)
            candidate = restore_capacity_pilot_checkpoint(
                path, fresh_model, fresh_optimizer, expected_routing_config=self.config()
            )
            self.assertEqual(candidate["step"], 1)
            self.assertTrue(all(torch.equal(v, candidate["model"].state_dict()[k]) for k, v in before.items()))
            self.assertTrue(all(torch.equal(v, fresh_model.state_dict()[k]) for k, v in fresh_model.state_dict().items()))
            self.assertIsNot(candidate["model"], fresh_model)
            self.assertIsNot(candidate["optimizer"], fresh_optimizer)
            self.assertEqual(len(candidate["optimizer"].state), len(optimizer.state))

    def test_uninterrupted_and_save_restore_training_are_equivalent(self):
        full_model, full_optimizer = self.build(123)
        split_model, split_optimizer = self.build(123)
        batches = [(torch.randn(3, 5), torch.randn(3, 3)) for _ in range(4)]
        # Same fixed batches are used by both paths.
        for x, y in batches:
            self.step(full_model, full_optimizer, x, y)
        for x, y in batches[:2]:
            self.step(split_model, split_optimizer, x, y)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            save_capacity_pilot_checkpoint(path, split_model, split_optimizer,
                                           routing_config=self.config(), step=2)
            resumed_model, resumed_optimizer = self.build(777)
            candidate = restore_capacity_pilot_checkpoint(
                path, resumed_model, resumed_optimizer, expected_routing_config=self.config()
            )
            resumed_model, resumed_optimizer = candidate["model"], candidate["optimizer"]
            for x, y in batches[2:]:
                self.step(resumed_model, resumed_optimizer, x, y)
        for name, value in full_model.state_dict().items():
            torch.testing.assert_close(value, resumed_model.state_dict()[name], rtol=0, atol=0)
        self.assertEqual(full_optimizer.state_dict()["state"].keys(),
                         resumed_optimizer.state_dict()["state"].keys())
        for key, state in full_optimizer.state_dict()["state"].items():
            for name, value in state.items():
                other = resumed_optimizer.state_dict()["state"][key][name]
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, other, rtol=0, atol=0)
                else:
                    self.assertEqual(value, other)

    def test_rejects_routing_manifest_mismatch_without_mutating_live_model(self):
        model, optimizer = self.build(17)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad-config.pt"
            save_capacity_pilot_checkpoint(path, model, optimizer, routing_config=self.config(), step=0)
            wrong = dict(self.config(), temperature=0.5)
            before = {k: v.detach().clone() for k, v in model.state_dict().items()}
            with self.assertRaisesRegex(ValueError, "routing configuration differs"):
                restore_capacity_pilot_checkpoint(path, model, optimizer, expected_routing_config=wrong)
            self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in before.items()))

    def test_rejects_invalid_capacity_manifest(self):
        model, optimizer = self.build(17)
        bad = dict(self.config(), capacity_levels=[2, 8, 12])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "capacity_levels"):
                save_capacity_pilot_checkpoint(Path(directory) / "bad.pt", model, optimizer,
                                               routing_config=bad, step=0)


if __name__ == "__main__":
    unittest.main()
