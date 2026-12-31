import unittest

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    F = None

from adgi.experimental_capacity_growth import grow_registered_parameters


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class CapacityGrowthOptimizerMigrationTests(unittest.TestCase):
    class TinyBasis(nn.Module):
        def __init__(self, width=4, hidden=6):
            super().__init__()
            torch.manual_seed(71)
            self.gate = nn.Parameter(torch.randn(hidden, width))
            self.up = nn.Parameter(torch.randn(hidden, width))
            self.down = nn.Parameter(torch.randn(width, hidden))

        def forward(self, x):
            return F.linear(F.silu(F.linear(x, self.gate)) * F.linear(x, self.up), self.down)

    def _updated_model(self):
        model = self.TinyBasis()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(3, 4)
        loss = model(x).square().mean()
        loss.backward()
        optimizer.step()
        return model, optimizer, x

    def _candidates(self, model):
        width = model.gate.shape[1]
        hidden = model.gate.shape[0]
        gate = nn.Parameter(torch.randn(hidden, width + 2))
        up = nn.Parameter(torch.randn(hidden, width + 2))
        down = nn.Parameter(torch.zeros(width + 2, hidden))
        gate.data[:, :width].copy_(model.gate.detach())
        up.data[:, :width].copy_(model.up.detach())
        down.data[:width].copy_(model.down.detach())
        gate.data[:, width:].zero_()
        up.data[:, width:].zero_()
        return {"gate": (gate, 1), "up": (up, 1), "down": (down, 0)}

    def test_growth_preserves_function_and_migrates_adamw_moments(self):
        model, optimizer, x = self._updated_model()
        before = model(x).detach()
        old_params = {name: getattr(model, name) for name in ("gate", "up", "down")}
        old_state = {
            name: {key: value.detach().clone() if isinstance(value, torch.Tensor) else value
                   for key, value in optimizer.state[param].items()}
            for name, param in old_params.items()
        }
        result = grow_registered_parameters(model, optimizer, self._candidates(model))
        self.assertEqual(result["replaced"], ("gate", "up", "down"))
        padded_x = torch.cat([x, torch.zeros(*x.shape[:-1], 2)], dim=-1)
        grown_output = model(padded_x)
        torch.testing.assert_close(before, grown_output[..., :before.shape[-1]], rtol=3e-6, atol=3e-6)
        self.assertEqual(torch.count_nonzero(grown_output[..., before.shape[-1]:]).item(), 0)
        for name, old in old_params.items():
            new = getattr(model, name)
            self.assertIsNot(old, new)
            self.assertFalse(any(p is old for group in optimizer.param_groups for p in group["params"]))
            self.assertEqual(sum(p is new for group in optimizer.param_groups for p in group["params"]), 1)
            state = optimizer.state[new]
            for key in ("exp_avg", "exp_avg_sq"):
                old_moment = old_state[name][key]
                migrated = state[key]
                axis = 0 if name == "down" else 1
                slices = [slice(None)] * migrated.ndim
                slices[axis] = slice(0, old.shape[axis])
                torch.testing.assert_close(migrated[tuple(slices)], old_moment, rtol=0, atol=0)
                new_slices = [slice(None)] * migrated.ndim
                new_slices[axis] = slice(old.shape[axis], None)
                self.assertEqual(torch.count_nonzero(migrated[tuple(new_slices)]).item(), 0)
            self.assertEqual(state["step"].item(), old_state[name]["step"].item())

        # Use nonzero newly introduced input coordinates and a target that
        # exercises the expanded output coordinates; zero-padding alone cannot
        # produce a learning signal for an initially zero output slice.
        learning_x = torch.cat([x, torch.ones(*x.shape[:-1], 2)], dim=-1)
        target = torch.randn_like(model(learning_x))
        before_update = {name: getattr(model, name).detach().clone() for name in ("gate", "up", "down")}
        optimizer.zero_grad(set_to_none=True)
        (model(learning_x) - target).square().mean().backward()
        self.assertTrue(all(torch.isfinite(getattr(model, name).grad).all().item() for name in ("gate", "up", "down")))
        self.assertGreater(torch.count_nonzero(model.gate.grad[:, 4:]).item(), 0)
        self.assertGreater(torch.count_nonzero(model.up.grad[:, 4:]).item(), 0)
        self.assertGreater(torch.count_nonzero(model.down.grad[4:]).item(), 0)
        optimizer.step()
        self.assertGreater(torch.count_nonzero(model.gate.detach()[:, 4:]).item(), 0)
        self.assertGreater(torch.count_nonzero(model.up.detach()[:, 4:]).item(), 0)
        self.assertGreater(torch.count_nonzero(model.down.detach()[4:]).item(), 0)
        self.assertTrue(all(not torch.equal(before_update[name], getattr(model, name).detach()) for name in ("gate", "up", "down")))
        self.assertTrue(all(torch.isfinite(p).all().item() for p in model.parameters()))

    def test_growth_is_rejected_while_ewc_is_active_without_mutation(self):
        model, optimizer, _ = self._updated_model()
        old_ids = {name: id(getattr(model, name)) for name in ("gate", "up", "down")}
        old_groups = [[id(p) for p in group["params"]] for group in optimizer.param_groups]
        old_state_ids = {id(p) for p in optimizer.state}
        with self.assertRaisesRegex(ValueError, "EWC is active"):
            grow_registered_parameters(
                model, optimizer, self._candidates(model), ewc_active=True
            )
        self.assertEqual({name: id(getattr(model, name)) for name in old_ids}, old_ids)
        self.assertEqual([[id(p) for p in group["params"]] for group in optimizer.param_groups], old_groups)
        self.assertEqual({id(p) for p in optimizer.state}, old_state_ids)

    def test_unknown_optimizer_state_layout_rejects_all_replacements_atomically(self):
        model, optimizer, _ = self._updated_model()
        old_ids = {name: id(getattr(model, name)) for name in ("gate", "up", "down")}
        old_groups = [[id(p) for p in group["params"]] for group in optimizer.param_groups]
        old_state_keys = {id(p) for p in optimizer.state}
        optimizer.state[model.down]["unknown_layout"] = torch.ones(2, 3)
        with self.assertRaises(ValueError):
            grow_registered_parameters(model, optimizer, self._candidates(model))
        self.assertEqual({name: id(getattr(model, name)) for name in old_ids}, old_ids)
        self.assertEqual([[id(p) for p in group["params"]] for group in optimizer.param_groups], old_groups)
        self.assertEqual({id(p) for p in optimizer.state}, old_state_keys)
        self.assertEqual(torch.count_nonzero(optimizer.state[model.down]["unknown_layout"]).item(), 6)

    def test_missing_optimizer_membership_rejects_without_mutation(self):
        model = self.TinyBasis()
        optimizer = torch.optim.AdamW([model.gate, model.up], lr=1e-3)
        old_ids = {name: id(getattr(model, name)) for name in ("gate", "up", "down")}
        with self.assertRaises(ValueError):
            grow_registered_parameters(model, optimizer, self._candidates(model))
        self.assertEqual({name: id(getattr(model, name)) for name in old_ids}, old_ids)

    def test_non_growth_shape_is_rejected(self):
        model = self.TinyBasis()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        wrong = nn.Parameter(torch.zeros(5, 5))
        with self.assertRaises(ValueError):
            grow_registered_parameters(model, optimizer, {"gate": (wrong, 1)})
        self.assertEqual(tuple(model.gate.shape), (6, 4))

    def test_aliased_parameter_requires_explicit_alias_aware_migration(self):
        model = self.TinyBasis()
        model.gate_alias = model.gate
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        with self.assertRaises(ValueError):
            grow_registered_parameters(model, optimizer, {"gate": (nn.Parameter(torch.zeros(6, 6)), 1)})
        self.assertIs(model.gate, model.gate_alias)


if __name__ == "__main__":
    unittest.main()
