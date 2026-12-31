"""Native checkpoint contract tests for registered dynamic-capacity submodules.

This is an integration-boundary fixture, not a production architecture change:
the router and basis are registered on a NativeTransformer instance, while
the normal Transformer forward path remains untouched.
"""
import copy
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None

from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_training import (
    _validate_capacity_growth_manifest_binding,
    load_native_checkpoint,
    save_native_checkpoint,
)
from adgi.experimental_capacity_manifest import create_capacity_growth_manifest


@dataclass(frozen=True)
class CapacityNativeConfig(NativeTransformerConfig):
    dynamic_capacity_enabled: bool = True
    dynamic_capacity_schema: str = "router-basis-v1"
    dynamic_capacity_width: int = 32
    dynamic_capacity_levels: tuple = (8, 16, 24, 32)
    dynamic_capacity_temperature: float = 1.0
    dynamic_capacity_gradient_estimator: str = "straight_through_v1"

    def to_dict(self):
        values = super().to_dict()
        values["dynamic_capacity_levels"] = list(self.dynamic_capacity_levels)
        return values


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeDynamicCapacityCheckpointContractTests(unittest.TestCase):
    def build(self, seed, temperature=1.0):
        torch.manual_seed(seed)
        config = CapacityNativeConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
            dynamic_capacity_temperature=temperature,
        )
        model = build_model(config)
        # These modules are genuine registered children: named_parameters(),
        # state_dict(), and the native checkpoint machinery must all see them.
        model.capacity_router = nn.Linear(config.d_model, 3)
        model.capacity_shared_basis = nn.Linear(config.d_model, config.d_model, bias=False)
        return model

    def update(self, model, optimizer, hidden):
        optimizer.zero_grad(set_to_none=True)
        logits = model.capacity_router(hidden)
        projected = model.capacity_shared_basis(hidden)
        loss = logits.square().mean() + projected.square().mean()
        loss.backward()
        optimizer.step()
        return float(loss.detach())

    def test_native_checkpoint_round_trip_includes_router_basis_and_optimizer(self):
        model = self.build(101)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        hidden = torch.randn(2, 4, 32)
        self.update(model, optimizer, hidden)
        saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native-capacity.pt"
            save_native_checkpoint(
                path, model, optimizer=optimizer,
                training_state={"global_step": 1, "training_stage": "capacity-mechanics"},
            )
            restored = self.build(202)
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
            result = load_native_checkpoint(
                path, restored, optimizer=restored_optimizer,
                require_trainability_state=True, require_rng_state=True,
            )
        self.assertTrue(result["optimizer_state_restored"])
        self.assertTrue(result["trainability_state_restored"])
        self.assertTrue(result["rng_state_restored"])
        self.assertIn("capacity_router.weight", saved)
        self.assertIn("capacity_shared_basis.weight", saved)
        for name, value in saved.items():
            torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
        self.assertEqual(len(optimizer.state), len(restored_optimizer.state))
        self.assertEqual(
            set(dict(model.named_parameters())),
            set(dict(restored.named_parameters())),
        )

    def test_native_resume_matches_uninterrupted_router_and_basis_updates(self):
        uninterrupted = self.build(303)
        split = self.build(303)
        opt_full = torch.optim.AdamW(uninterrupted.parameters(), lr=1e-3)
        opt_split = torch.optim.AdamW(split.parameters(), lr=1e-3)
        batches = [torch.randn(2, 4, 32) for _ in range(4)]
        for batch in batches:
            self.update(uninterrupted, opt_full, batch)
        for batch in batches[:2]:
            self.update(split, opt_split, batch)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native-resume.pt"
            save_native_checkpoint(
                path, split, optimizer=opt_split,
                training_state={"global_step": 2, "training_stage": "capacity-mechanics"},
            )
            resumed = self.build(404)
            opt_resumed = torch.optim.AdamW(resumed.parameters(), lr=1e-3)
            load_native_checkpoint(
                path, resumed, optimizer=opt_resumed,
                require_trainability_state=True, require_rng_state=True,
            )
            for batch in batches[2:]:
                self.update(resumed, opt_resumed, batch)
        for name, value in uninterrupted.state_dict().items():
            torch.testing.assert_close(value, resumed.state_dict()[name], rtol=0, atol=0)
        full_state = opt_full.state_dict()["state"]
        resumed_state = opt_resumed.state_dict()["state"]
        self.assertEqual(full_state.keys(), resumed_state.keys())
        for key, state in full_state.items():
            for name, value in state.items():
                other = resumed_state[key][name]
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, other, rtol=0, atol=0)
                else:
                    self.assertEqual(value, other)

    def test_native_loader_rejects_capacity_manifest_mismatch_before_mutation(self):
        source = self.build(505)
        optimizer = torch.optim.AdamW(source.parameters(), lr=1e-3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.pt"
            save_native_checkpoint(path, source, optimizer=optimizer)
            target = self.build(606, temperature=0.5)
            before = {k: v.detach().clone() for k, v in target.state_dict().items()}
            target_optimizer = torch.optim.AdamW(target.parameters(), lr=1e-3)
            with self.assertRaisesRegex(ValueError, "model configuration does not match"):
                load_native_checkpoint(path, target, optimizer=target_optimizer)
            for name, value in before.items():
                torch.testing.assert_close(value, target.state_dict()[name], rtol=0, atol=0)

    def test_manifest_binding_rejects_boolean_and_float_config_dimensions(self):
        manifest = create_capacity_growth_manifest(32, [8, 16, 24, 32])
        valid = {"dynamic_capacity_width": 32, "dynamic_capacity_levels": [8, 16, 24, 32]}
        self.assertEqual(
            _validate_capacity_growth_manifest_binding(manifest, valid),
            manifest,
        )
        invalid_configs = [
            {"dynamic_capacity_width": True, "dynamic_capacity_levels": [8, 16, 24, 32]},
            {"dynamic_capacity_width": 32.0, "dynamic_capacity_levels": [8, 16, 24, 32]},
            {"dynamic_capacity_width": 32, "dynamic_capacity_levels": [8, 16, 24, True]},
            {"dynamic_capacity_width": 32, "dynamic_capacity_levels": [8, 16, 24, 32.0]},
        ]
        for config in invalid_configs:
            with self.subTest(config=config):
                with self.assertRaisesRegex(ValueError, "model configuration"):
                    _validate_capacity_growth_manifest_binding(manifest, config)

    def test_legacy_checkpoint_without_manifest_remains_loadable_without_expectation(self):
        source = self.build(808)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-native.pt"
            save_native_checkpoint(path, source)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload.pop("capacity_growth_manifest", None)
            torch.save(payload, path)
            target = self.build(809)
            result = load_native_checkpoint(path, target)
        self.assertIsNone(result["capacity_growth_manifest"])
        for name, value in source.state_dict().items():
            torch.testing.assert_close(value, target.state_dict()[name], rtol=0, atol=0)

    def test_legacy_checkpoint_without_manifest_rejects_explicit_expectation_before_mutation(self):
        source = self.build(810)
        manifest = create_capacity_growth_manifest(32, [8, 16, 24, 32])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-native.pt"
            save_native_checkpoint(path, source)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload.pop("capacity_growth_manifest", None)
            torch.save(payload, path)
            target = self.build(811)
            optimizer = torch.optim.AdamW(target.parameters(), lr=1e-3)
            before = {key: value.detach().clone() for key, value in target.state_dict().items()}
            optimizer_before = copy.deepcopy(optimizer.state_dict())
            rng_before = torch.random.get_rng_state().clone()
            with self.assertRaisesRegex(ValueError, "missing the expected capacity growth manifest"):
                load_native_checkpoint(
                    path,
                    target,
                    optimizer=optimizer,
                    expected_capacity_growth_manifest=manifest,
                )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))
        self.assertEqual(optimizer.state_dict(), optimizer_before)
        for key, value in before.items():
            torch.testing.assert_close(value, target.state_dict()[key], rtol=0, atol=0)

    def test_router_and_basis_are_registered_before_optimizer_creation(self):
        model = self.build(707)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        named = dict(model.named_parameters())
        optimizer_ids = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
        self.assertIn("capacity_router.weight", named)
        self.assertIn("capacity_router.bias", named)
        self.assertIn("capacity_shared_basis.weight", named)
        self.assertEqual(len(optimizer_ids), len(set(optimizer_ids)))
        self.assertEqual(set(optimizer_ids), {id(parameter) for parameter in model.parameters()})


if __name__ == "__main__":
    unittest.main()
