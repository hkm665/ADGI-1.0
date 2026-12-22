import copy
import unittest

import torch

from scripts.native_transformer_delayed_update_rollback import (
    capture_rollback_state, restore_rollback_state,
)


class DelayedUpdateRollbackTests(unittest.TestCase):
    def test_restore_recovers_model_optimizer_and_rng(self):
        torch.manual_seed(91)
        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False, fused=False)
        loss = model(torch.ones(4, 3)).pow(2).mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        snapshot = capture_rollback_state(model, optimizer)
        expected_model = copy.deepcopy(model.state_dict())
        expected_optimizer = copy.deepcopy(optimizer.state_dict())
        expected_rng = torch.get_rng_state().clone()

        torch.rand(5)
        changed_loss = model(torch.randn(4, 3)).pow(2).mean()
        changed_loss.backward()
        optimizer.step()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(3.0)

        restore_rollback_state(model, optimizer, snapshot)
        for key, value in expected_model.items():
            torch.testing.assert_close(model.state_dict()[key], value)
        self.assertEqual(optimizer.state_dict()["state"].keys(), expected_optimizer["state"].keys())
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
        for parameter, saved in zip(model.parameters(), expected_model.values()):
            torch.testing.assert_close(parameter, saved)

    def test_restore_includes_adamw_step_counter(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.02, foreach=False, fused=False)
        loss = model(torch.ones(2, 2)).sum()
        loss.backward()
        optimizer.step()
        snapshot = capture_rollback_state(model, optimizer)
        before_steps = [int(state["step"].item()) for state in optimizer.state.values()]
        loss = model(torch.full((2, 2), 2.0)).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        restore_rollback_state(model, optimizer, snapshot)
        after_steps = [int(state["step"].item()) for state in optimizer.state.values()]
        self.assertEqual(before_steps, after_steps)


if __name__ == "__main__":
    unittest.main()
