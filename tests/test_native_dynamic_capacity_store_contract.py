"""Durable NativeCheckpointStore tests for registered capacity submodules."""
import tempfile
import unittest
from dataclasses import dataclass

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None

from adgi.checkpoint_store import CheckpointStore, IdempotencyConflict
from adgi.native_checkpoint_store import (
    restore_native_checkpoint_candidate,
    save_native_checkpoint_to_store,
)
from adgi.native_transformer import NativeTransformerConfig, build_model


@dataclass(frozen=True)
class StoreCapacityConfig(NativeTransformerConfig):
    dynamic_capacity_enabled: bool = True
    dynamic_capacity_schema: str = "router-basis-v1"
    dynamic_capacity_width: int = 32
    dynamic_capacity_levels: tuple = (8, 16, 24)
    dynamic_capacity_temperature: float = 1.0
    dynamic_capacity_gradient_estimator: str = "straight_through_v1"

    def to_dict(self):
        values = super().to_dict()
        values["dynamic_capacity_levels"] = list(self.dynamic_capacity_levels)
        return values


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeDynamicCapacityStoreContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = CheckpointStore(self.tmp.name)
        self.lease = self.store.acquire_lease(
            "dynamic-capacity-store-session", "capacity-worker", lease_seconds=300
        )

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, seed, temperature=1.0):
        torch.manual_seed(seed)
        config = StoreCapacityConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
            dynamic_capacity_temperature=temperature,
        )
        model = build_model(config)
        model.capacity_router = nn.Linear(32, 3)
        model.capacity_shared_basis = nn.Linear(32, 32, bias=False)
        return model

    def update(self, model, optimizer):
        hidden = torch.randn(2, 4, 32)
        optimizer.zero_grad(set_to_none=True)
        loss = model.capacity_router(hidden).square().mean()
        loss = loss + model.capacity_shared_basis(hidden).square().mean()
        loss.backward()
        optimizer.step()

    def save(self, model, optimizer, *, key="capacity-epoch-1"):
        return save_native_checkpoint_to_store(
            self.store,
            "dynamic-capacity-store-session",
            self.lease["owner"],
            self.lease["fencing_token"],
            expected_generation=0,
            expected_parent_digest=None,
            idempotency_key=key,
            model=model,
            optimizer=optimizer,
            training_state={"completed_epochs": 1, "global_step": 1},
            tokenizer_metadata={"vocab_size": 260, "tokenizer_fingerprint": "capacity-test-v1"},
        )

    def test_store_commit_restore_preserves_router_basis_optimizer_and_metadata(self):
        model = self.build(11)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        self.update(model, optimizer)
        expected = {k: v.detach().clone() for k, v in model.state_dict().items()}
        committed = self.save(model, optimizer)
        self.assertEqual(committed["generation"], 1)
        metadata = committed["manifest"]["metadata"]
        self.assertEqual(metadata["model_config"]["dynamic_capacity_schema"], "router-basis-v1")
        self.assertEqual(metadata["model_config"]["dynamic_capacity_levels"], [8, 16, 24])
        self.assertEqual(len(metadata["checkpoint_state_sha256"]), 64)

        live_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        optimizer_before = optimizer.state_dict()
        rng_before = torch.random.get_rng_state().clone()
        candidate = restore_native_checkpoint_candidate(
            self.store,
            "dynamic-capacity-store-session",
            model,
            optimizer=optimizer,
            require_rng_state=True,
            require_trainability_state=True,
        )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))
        for name, value in expected.items():
            torch.testing.assert_close(value, candidate.model.state_dict()[name], rtol=0, atol=0)
        for name, value in live_before.items():
            torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
        self.assertIsNot(candidate.model, model)
        self.assertIsNot(candidate.optimizer, optimizer)
        self.assertTrue(candidate.runtime_state)
        self.assertEqual(candidate.training_state["global_step"], 1)
        self.assertEqual(
            {k for k in candidate.model.state_dict() if k.startswith("capacity_")},
            {"capacity_router.weight", "capacity_router.bias", "capacity_shared_basis.weight"},
        )
        candidate_ids = {id(p) for p in candidate.model.parameters()}
        candidate_optimizer_ids = {
            id(p) for group in candidate.optimizer.param_groups for p in group["params"]
        }
        self.assertEqual(candidate_ids, candidate_optimizer_ids)
        self.assertGreater(len(candidate.optimizer.state), 0)
        self.assertGreater(len(optimizer_before["state"]), 0)

    def test_store_idempotency_rejects_changed_router_state(self):
        model = self.build(22)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        first = self.save(model, optimizer)
        with torch.no_grad():
            model.capacity_router.weight[0, 0].add_(1.0)
        with self.assertRaises(IdempotencyConflict):
            self.save(model, optimizer)
        self.assertEqual(self.store.get_head("dynamic-capacity-store-session")["generation"], 1)
        self.assertEqual(first["generation"], 1)

    def test_store_restore_rejects_different_capacity_manifest_without_live_mutation(self):
        source = self.build(33)
        source_optimizer = torch.optim.AdamW(source.parameters(), lr=1e-3)
        self.save(source, source_optimizer)
        target = self.build(44, temperature=0.5)
        target_optimizer = torch.optim.AdamW(target.parameters(), lr=1e-3)
        before = {k: v.detach().clone() for k, v in target.state_dict().items()}
        rng_before = torch.random.get_rng_state().clone()
        with self.assertRaises(ValueError):
            restore_native_checkpoint_candidate(
                self.store,
                "dynamic-capacity-store-session",
                target,
                optimizer=target_optimizer,
                require_rng_state=True,
            )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))
        for name, value in before.items():
            torch.testing.assert_close(value, target.state_dict()[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
