"""Durable NativeCheckpointStore tests for registered capacity submodules."""
import copy
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import dataclass, replace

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
from adgi.experimental_capacity_growth import grow_registered_parameters
from adgi.experimental_capacity_manifest import (
    append_capacity_growth_event,
    create_capacity_growth_manifest,
)


@dataclass(frozen=True)
class StoreCapacityConfig(NativeTransformerConfig):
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
class NativeDynamicCapacityStoreContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = CheckpointStore(self.tmp.name)
        self.lease = self.store.acquire_lease(
            "dynamic-capacity-store-session", "capacity-worker", lease_seconds=300
        )

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, seed, temperature=1.0, width=32):
        torch.manual_seed(seed)
        config = StoreCapacityConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
            dynamic_capacity_temperature=temperature,
            dynamic_capacity_width=width,
            dynamic_capacity_levels=(8, 16, 24, 32) if width == 32 else (8, 16, 24, 32, 40),
        )
        model = build_model(config)
        model.capacity_router = nn.Linear(32, 3)
        model.capacity_shared_basis = nn.Linear(width, 32, bias=False)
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
        self.assertEqual(metadata["model_config"]["dynamic_capacity_levels"], [8, 16, 24, 32])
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

    def test_growth_event_store_round_trip_restores_expanded_shape_optimizer_and_manifest(self):
        model = self.build(55)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        self.update(model, optimizer)
        growth_manifest = create_capacity_growth_manifest(32, [8, 16, 24, 32])
        old_weight = model.capacity_shared_basis.weight
        old_state = {
            key: value.detach().clone() if isinstance(value, torch.Tensor) else value
            for key, value in optimizer.state[old_weight].items()
        }
        grown_weight = nn.Parameter(torch.zeros(32, 40))
        grow_registered_parameters(
            model,
            optimizer,
            {"capacity_shared_basis.weight": (grown_weight, 1)},
        )
        model.config = replace(
            model.config,
            dynamic_capacity_width=40,
            dynamic_capacity_levels=(8, 16, 24, 32, 40),
        )
        growth_manifest = append_capacity_growth_event(growth_manifest, 40)
        training_state = {
            "completed_epochs": 2,
            "global_step": 2,
            "growth_event": {
                "schema": "capacity-growth-event-v1",
                "from_width": 32,
                "to_width": 40,
                "added_coordinates": [32, 33, 34, 35, 36, 37, 38, 39],
                "ewc_policy": "reject_growth_while_active",
            },
        }
        committed = save_native_checkpoint_to_store(
            self.store,
            "dynamic-capacity-store-session",
            self.lease["owner"],
            self.lease["fencing_token"],
            expected_generation=0,
            expected_parent_digest=None,
            idempotency_key="capacity-growth-event-1",
            model=model,
            optimizer=optimizer,
            training_state=training_state,
            tokenizer_metadata={"vocab_size": 260, "tokenizer_fingerprint": "capacity-test-v1"},
            capacity_growth_manifest=growth_manifest,
        )
        self.assertEqual(committed["generation"], 1)
        self.assertEqual(committed["manifest"]["metadata"]["model_config"]["dynamic_capacity_width"], 40)
        self.assertEqual(committed["manifest"]["metadata"]["capacity_growth_manifest"], growth_manifest)
        self.assertEqual(len(committed["manifest"]["metadata"]["capacity_growth_manifest_sha256"]), 64)

        restored_model = self.build(66, width=40)
        restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
        candidate = restore_native_checkpoint_candidate(
            self.store,
            "dynamic-capacity-store-session",
            restored_model,
            optimizer=restored_optimizer,
            require_rng_state=True,
            require_trainability_state=True,
        )
        self.assertEqual(candidate.training_state["growth_event"], training_state["growth_event"])
        self.assertEqual(candidate.capacity_growth_manifest, growth_manifest)
        self.assertEqual(tuple(candidate.model.capacity_shared_basis.weight.shape), (32, 40))
        self.assertTrue(torch.equal(candidate.model.capacity_shared_basis.weight, model.capacity_shared_basis.weight))
        restored_state = candidate.optimizer.state[candidate.model.capacity_shared_basis.weight]
        for key, value in old_state.items():
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                axis_slice = (slice(None), slice(0, 32))
                torch.testing.assert_close(restored_state[key][axis_slice], value, rtol=0, atol=0)
                torch.testing.assert_close(restored_state[key][:, 32:], torch.zeros_like(restored_state[key][:, 32:]), rtol=0, atol=0)
            elif isinstance(value, torch.Tensor):
                torch.testing.assert_close(restored_state[key], value, rtol=0, atol=0)
            else:
                self.assertEqual(restored_state[key], value)

        # One identical post-growth optimizer step must match uninterrupted
        # training exactly after candidate restore.
        router_input = torch.linspace(-0.5, 0.5, 2 * 4 * 32).reshape(2, 4, 32)
        basis_input = torch.linspace(-0.25, 0.25, 2 * 4 * 40).reshape(2, 4, 40)
        for active_model, active_optimizer in (
            (model, optimizer), (candidate.model, candidate.optimizer)
        ):
            active_optimizer.zero_grad(set_to_none=True)
            next_loss = active_model.capacity_router(router_input).square().mean()
            next_loss = next_loss + active_model.capacity_shared_basis(basis_input).square().mean()
            next_loss.backward()
            active_optimizer.step()
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, candidate.model.state_dict()[name], rtol=0, atol=0)
        uninterrupted_optimizer_state = optimizer.state_dict()
        resumed_optimizer_state = candidate.optimizer.state_dict()
        self.assertEqual(uninterrupted_optimizer_state["param_groups"], resumed_optimizer_state["param_groups"])
        self.assertEqual(uninterrupted_optimizer_state["state"].keys(), resumed_optimizer_state["state"].keys())
        for parameter_id, state in uninterrupted_optimizer_state["state"].items():
            for state_name, state_value in state.items():
                resumed_value = resumed_optimizer_state["state"][parameter_id][state_name]
                if isinstance(state_value, torch.Tensor):
                    torch.testing.assert_close(state_value, resumed_value, rtol=0, atol=0)
                else:
                    self.assertEqual(state_value, resumed_value)


    def test_store_restore_rejects_outer_model_config_manifest_type_mismatch(self):
        source = self.build(818)
        optimizer = torch.optim.AdamW(source.parameters(), lr=1e-3)
        manifest = create_capacity_growth_manifest(32, [8, 16, 24, 32])
        committed = save_native_checkpoint_to_store(
            self.store,
            "dynamic-capacity-store-session",
            self.lease["owner"],
            self.lease["fencing_token"],
            expected_generation=0,
            expected_parent_digest=None,
            idempotency_key="outer-config-type-mismatch",
            model=source,
            optimizer=optimizer,
            training_state={"completed_epochs": 1, "global_step": 0},
            capacity_growth_manifest=manifest,
        )
        head = self.store.get_head("dynamic-capacity-store-session")
        forged_head = copy.deepcopy(head)
        forged_head["manifest"]["metadata"]["model_config"]["dynamic_capacity_width"] = True
        live_model = self.build(919)
        live_optimizer = torch.optim.AdamW(live_model.parameters(), lr=1e-3)
        before = {key: value.detach().clone() for key, value in live_model.state_dict().items()}
        rng_before = torch.random.get_rng_state().clone()
        with patch.object(self.store, "get_head", return_value=forged_head):
            with self.assertRaisesRegex(ValueError, "model configuration"):
                restore_native_checkpoint_candidate(
                    self.store,
                    "dynamic-capacity-store-session",
                    live_model,
                    optimizer=live_optimizer,
                )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))
        for key, value in before.items():
            torch.testing.assert_close(value, live_model.state_dict()[key], rtol=0, atol=0)

    def test_store_restore_rejects_different_growth_history_before_live_mutation(self):
        source = self.build(77)
        optimizer = torch.optim.AdamW(source.parameters(), lr=1e-3)
        manifest = create_capacity_growth_manifest(32, [8, 16, 24, 32])
        manifest = append_capacity_growth_event(
            manifest, 40, capacity_levels=[8, 16, 24, 32, 36, 40]
        )
        grown = nn.Parameter(torch.zeros(32, 40))
        grow_registered_parameters(
            source, optimizer, {"capacity_shared_basis.weight": (grown, 1)}
        )
        source.config = replace(
            source.config, dynamic_capacity_width=40,
            dynamic_capacity_levels=(8, 16, 24, 32, 36, 40),
        )
        committed = save_native_checkpoint_to_store(
            self.store, "dynamic-capacity-store-session",
            self.lease["owner"], self.lease["fencing_token"],
            expected_generation=0, expected_parent_digest=None,
            idempotency_key="manifest-history-1", model=source,
            optimizer=optimizer, training_state={"completed_epochs": 1, "global_step": 1},
            tokenizer_metadata={"vocab_size": 260, "tokenizer_fingerprint": "capacity-test-v1"},
            capacity_growth_manifest=manifest,
        )
        self.assertEqual(committed["generation"], 1)

        target = self.build(78, width=40)
        target.config = replace(
            target.config, dynamic_capacity_levels=(8, 16, 24, 32, 36, 40)
        )
        target_optimizer = torch.optim.AdamW(target.parameters(), lr=1e-3)
        before = {name: value.detach().clone() for name, value in target.state_dict().items()}
        rng_before = torch.random.get_rng_state().clone()
        different_history = create_capacity_growth_manifest(32, [8, 16, 24, 32])
        different_history = append_capacity_growth_event(
            different_history, 36
        )
        different_history = append_capacity_growth_event(
            different_history, 40, capacity_levels=[8, 16, 24, 32, 36, 40]
        )
        with self.assertRaises(ValueError):
            restore_native_checkpoint_candidate(
                self.store, "dynamic-capacity-store-session", target,
                optimizer=target_optimizer, require_rng_state=True,
                expected_capacity_growth_manifest=different_history,
            )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))
        for name, value in before.items():
            torch.testing.assert_close(value, target.state_dict()[name], rtol=0, atol=0)



    def test_store_restore_rejects_tampered_outer_manifest_digest_without_live_mutation(self):
        source = self.build(88)
        optimizer = torch.optim.AdamW(source.parameters(), lr=1e-3)
        manifest = create_capacity_growth_manifest(32, [8, 16, 24, 32])
        committed = save_native_checkpoint_to_store(
            self.store, "dynamic-capacity-store-session",
            self.lease["owner"], self.lease["fencing_token"],
            expected_generation=0, expected_parent_digest=None,
            idempotency_key="manifest-digest-1", model=source,
            optimizer=optimizer, training_state={"completed_epochs": 1, "global_step": 1},
            tokenizer_metadata={"vocab_size": 260, "tokenizer_fingerprint": "capacity-test-v1"},
            capacity_growth_manifest=manifest,
        )
        head = self.store.get_head("dynamic-capacity-store-session")
        tampered_metadata = dict(head["manifest"]["metadata"])
        tampered_metadata["capacity_growth_manifest_sha256"] = "0" * 64
        self.store.commit_checkpoint(
            "dynamic-capacity-store-session",
            self.lease["owner"],
            self.lease["fencing_token"],
            expected_generation=1,
            expected_parent_digest=committed["object_digest"],
            idempotency_key="tampered-manifest-digest",
            payload=head["payload"],
            metadata=tampered_metadata,
        )

        target = self.build(89)
        target_optimizer = torch.optim.AdamW(target.parameters(), lr=1e-3)
        before = {name: value.detach().clone() for name, value in target.state_dict().items()}
        rng_before = torch.random.get_rng_state().clone()
        with self.assertRaisesRegex(ValueError, "durable capacity growth manifest digest mismatch"):
            restore_native_checkpoint_candidate(
                self.store, "dynamic-capacity-store-session", target,
                optimizer=target_optimizer, require_rng_state=True,
            )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))
        for name, value in before.items():
            torch.testing.assert_close(value, target.state_dict()[name], rtol=0, atol=0)



    def test_failed_store_commit_keeps_live_model_and_optimizer_unchanged(self):
        live_model = self.build(90)
        live_optimizer = torch.optim.AdamW(live_model.parameters(), lr=1e-3)
        self.update(live_model, live_optimizer)
        live_model_before = {
            name: value.detach().clone() for name, value in live_model.state_dict().items()
        }
        live_optimizer_before = copy.deepcopy(live_optimizer.state_dict())
        rng_before = torch.random.get_rng_state().clone()

        candidate_model, candidate_optimizer = copy.deepcopy((live_model, live_optimizer))
        grown = nn.Parameter(torch.zeros(32, 40))
        grow_registered_parameters(
            candidate_model, candidate_optimizer,
            {"capacity_shared_basis.weight": (grown, 1)},
        )
        candidate_model.config = replace(
            candidate_model.config,
            dynamic_capacity_width=40,
            dynamic_capacity_levels=(8, 16, 24, 32, 40),
        )
        manifest = create_capacity_growth_manifest(32, [8, 16, 24, 32])
        manifest = append_capacity_growth_event(manifest, 40)
        with patch.object(self.store, "commit_checkpoint", side_effect=RuntimeError("injected commit failure")):
            with self.assertRaisesRegex(RuntimeError, "injected commit failure"):
                save_native_checkpoint_to_store(
                    self.store, "dynamic-capacity-store-session",
                    self.lease["owner"], self.lease["fencing_token"],
                    expected_generation=0, expected_parent_digest=None,
                    idempotency_key="failed-growth-commit", model=candidate_model,
                    optimizer=candidate_optimizer,
                    training_state={"completed_epochs": 1, "global_step": 1},
                    tokenizer_metadata={"vocab_size": 260, "tokenizer_fingerprint": "capacity-test-v1"},
                    capacity_growth_manifest=manifest,
                )
        self.assertIsNone(self.store.get_head("dynamic-capacity-store-session"))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))
        for name, value in live_model_before.items():
            torch.testing.assert_close(value, live_model.state_dict()[name], rtol=0, atol=0)
        live_optimizer_after = live_optimizer.state_dict()
        self.assertEqual(live_optimizer_before["param_groups"], live_optimizer_after["param_groups"])
        self.assertEqual(live_optimizer_before["state"].keys(), live_optimizer_after["state"].keys())
        for parameter_id, state in live_optimizer_before["state"].items():
            for state_name, state_value in state.items():
                current = live_optimizer_after["state"][parameter_id][state_name]
                if isinstance(state_value, torch.Tensor):
                    torch.testing.assert_close(state_value, current, rtol=0, atol=0)
                else:
                    self.assertEqual(state_value, current)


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
