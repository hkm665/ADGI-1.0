import tempfile
import unittest
from unittest import mock
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from adgi.checkpoint_store import CheckpointStore
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_checkpoint_store import (
    NativeCheckpointCandidate,
    NativeTrainingStateHandle,
    NativeTrainingStateSnapshot,
    activate_native_checkpoint_candidate,
    restore_native_checkpoint_candidate,
    save_native_checkpoint_to_store,
)
from adgi.native_training import _capture_runtime_state


class _StatefulProvider:
    def __init__(self, *, cursor=0, fail_on_load=False):
        self.epoch = 2
        self.cursor = cursor
        self.fail_on_load = fail_on_load
        self.source_fingerprint = "source-sha256"
        self.sampler_fingerprint = "sampler-sha256"

    def state_dict(self):
        return {
            "schema": "adgi-data-source-state-v1",
            "source_fingerprint": self.source_fingerprint,
            "sampler_fingerprint": self.sampler_fingerprint,
            "epoch": self.epoch,
            "cursor": self.cursor,
        }

    def validate_state_dict(self, state):
        if state["source_fingerprint"] != self.source_fingerprint:
            raise ValueError("source fingerprint mismatch")
        if state["sampler_fingerprint"] != self.sampler_fingerprint:
            raise ValueError("sampler fingerprint mismatch")

    def load_state_dict(self, state):
        self.validate_state_dict(state)
        self.epoch = state["epoch"]
        self.cursor = state["cursor"]
        if self.fail_on_load:
            raise RuntimeError("injected candidate provider restore failure")

    def clone_for_restore(self):
        return _StatefulProvider(
            cursor=self.cursor,
            fail_on_load=self.fail_on_load,
        )


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeCheckpointStoreIntegrationTests(unittest.TestCase):
    def config(self, **overrides):
        values = dict(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        )
        values.update(overrides)
        return NativeTransformerConfig(**values)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = CheckpointStore(self.temporary.name)
        self.lease = self.store.acquire_lease(
            "native-training-session", "worker-a", lease_seconds=300,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def save(self, model, **kwargs):
        return save_native_checkpoint_to_store(
            self.store,
            "native-training-session",
            self.lease["owner"],
            self.lease["fencing_token"],
            expected_generation=0,
            expected_parent_digest=None,
            idempotency_key="native-checkpoint-1",
            model=model,
            training_state={"completed_epochs": 2, "global_step": 17},
            tokenizer_metadata={"vocab_size": 260, "tokenizer_fingerprint": "tok-v1"},
            **kwargs,
        )

    def test_roundtrip_prepares_isolated_candidate_and_preserves_live_model_and_rng(self):
        torch.manual_seed(701)
        model = build_model(self.config())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        saved = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        committed = self.save(model, optimizer=optimizer)
        self.assertEqual(committed["generation"], 1)

        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(0.5)
        live_after_mutation = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        rng_before_restore = torch.random.get_rng_state().clone()

        candidate = restore_native_checkpoint_candidate(
            self.store,
            "native-training-session",
            model,
            optimizer=optimizer,
            require_rng_state=True,
        )

        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before_restore))
        for name, value in saved.items():
            self.assertTrue(torch.equal(candidate.model.state_dict()[name], value))
        for name, value in live_after_mutation.items():
            self.assertTrue(torch.equal(model.state_dict()[name], value))
        self.assertIsNot(candidate.model, model)
        self.assertIsNot(candidate.optimizer, optimizer)
        candidate_parameter_ids = {id(p) for p in candidate.model.parameters()}
        optimizer_parameter_ids = {
            id(p)
            for group in candidate.optimizer.param_groups
            for p in group["params"]
        }
        self.assertSetEqual(candidate_parameter_ids, optimizer_parameter_ids)
        self.assertEqual(candidate.training_state["completed_epochs"], 2)
        self.assertEqual(candidate.store_head["generation"], 1)
        self.assertIsNotNone(candidate.runtime_state)

    def test_incompatible_candidate_rejection_leaves_live_model_and_rng_unchanged(self):
        saved_model = build_model(self.config())
        self.save(saved_model)

        live_model = build_model(self.config(d_model=64))
        live_before = {
            name: value.detach().clone()
            for name, value in live_model.state_dict().items()
        }
        rng_before = torch.random.get_rng_state().clone()
        with self.assertRaises(ValueError):
            restore_native_checkpoint_candidate(
                self.store,
                "native-training-session",
                live_model,
            )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))
        for name, value in live_before.items():
            self.assertTrue(torch.equal(live_model.state_dict()[name], value))

    def test_stateful_provider_restores_only_into_independent_candidate(self):
        model = build_model(self.config())
        provider_at_save = _StatefulProvider(cursor=9)
        self.save(
            model,
            data_source_state=provider_at_save.state_dict(),
        )

        live_provider = _StatefulProvider(cursor=1)
        candidate = restore_native_checkpoint_candidate(
            self.store,
            "native-training-session",
            model,
            data_stateful=live_provider,
            require_data_source_state=True,
            require_data_source_preflight=True,
        )

        self.assertIsNot(candidate.data_stateful, live_provider)
        self.assertEqual(candidate.data_stateful.cursor, 9)
        self.assertEqual(live_provider.cursor, 1)
        self.assertEqual(candidate.data_stateful.epoch, 2)

    def test_provider_restore_failure_discards_candidate_without_mutating_live_state(self):
        model = build_model(self.config())
        provider_at_save = _StatefulProvider(cursor=9)
        self.save(
            model,
            data_source_state=provider_at_save.state_dict(),
        )
        model_before = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        live_provider = _StatefulProvider(cursor=1, fail_on_load=True)
        rng_before = torch.random.get_rng_state().clone()

        with self.assertRaisesRegex(RuntimeError, "injected candidate provider"):
            restore_native_checkpoint_candidate(
                self.store,
                "native-training-session",
                model,
                data_stateful=live_provider,
                require_data_source_state=True,
                require_data_source_preflight=True,
            )

        self.assertEqual(live_provider.cursor, 1)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))
        for name, value in model_before.items():
            self.assertTrue(torch.equal(model.state_dict()[name], value))


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeCheckpointActivationTests(unittest.TestCase):
    def make_candidate(self, runtime_state):
        return NativeCheckpointCandidate(
            model=torch.nn.Linear(2, 2),
            optimizer=None,
            replay_buffer=None,
            data_stateful=None,
            training_state={"global_step": 8},
            tokenizer_metadata={"fingerprint": "tok-v1"},
            runtime_state=runtime_state,
            store_head={"generation": 3},
        )

    def test_activation_swaps_one_complete_bundle_and_restores_checkpoint_rng(self):
        previous = NativeTrainingStateSnapshot(
            model=torch.nn.Linear(2, 2),
            optimizer=None,
            replay_buffer=None,
            data_stateful=None,
            training_state={"global_step": 2},
            tokenizer_metadata={},
            store_head={"generation": 2},
        )
        torch.manual_seed(1234)
        saved_rng = _capture_runtime_state()
        expected_rng = torch.random.get_rng_state().clone()
        torch.manual_seed(9876)

        handle = NativeTrainingStateHandle(previous)
        candidate = self.make_candidate(saved_rng)
        activated = activate_native_checkpoint_candidate(handle, candidate)

        self.assertIs(handle.snapshot(), activated)
        self.assertIs(activated.model, candidate.model)
        self.assertIs(activated.optimizer, candidate.optimizer)
        self.assertIs(activated.replay_buffer, candidate.replay_buffer)
        self.assertEqual(activated.training_state["global_step"], 8)
        self.assertEqual(activated.store_head["generation"], 3)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_rng))

    def test_rng_activation_failure_rolls_back_bundle_and_previous_rng(self):
        previous = NativeTrainingStateSnapshot(
            model=torch.nn.Linear(2, 2),
            optimizer=None,
            replay_buffer=None,
            data_stateful=None,
            training_state={"global_step": 2},
            tokenizer_metadata={},
            store_head={"generation": 2},
        )
        torch.manual_seed(2468)
        previous_rng = torch.random.get_rng_state().clone()
        saved_rng = _capture_runtime_state()
        handle = NativeTrainingStateHandle(previous)
        candidate = self.make_candidate(saved_rng)
        real_restore = _restore_runtime_state
        calls = {"count": 0}

        def fail_once(state):
            calls["count"] += 1
            if calls["count"] == 1:
                torch.manual_seed(1)
                raise RuntimeError("injected RNG activation failure")
            return real_restore(state)

        with mock.patch(
            "adgi.native_checkpoint_store._restore_runtime_state",
            side_effect=fail_once,
        ):
            with self.assertRaisesRegex(RuntimeError, "injected RNG activation"):
                activate_native_checkpoint_candidate(handle, candidate)

        self.assertIs(handle.snapshot(), previous)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), previous_rng))
        self.assertEqual(calls["count"], 2)


if __name__ == "__main__":
    unittest.main()
