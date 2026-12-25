import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
except ImportError:
    torch = None

from adgi.checkpoint_store import CheckpointStore
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_checkpoint_store import (
    _stable_checkpoint_state_digest,
    restore_native_checkpoint_candidate,
    save_native_checkpoint_to_store,
)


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

    def test_state_digest_uses_logical_tensor_bytes_not_backing_storage(self):
        backing = torch.arange(10, dtype=torch.float32)
        sliced_view = backing[2:6]
        standalone = torch.tensor([2.0, 3.0, 4.0, 5.0], dtype=torch.float32)
        self.assertTrue(sliced_view.is_contiguous())
        self.assertEqual(
            _stable_checkpoint_state_digest({"weight": sliced_view}),
            _stable_checkpoint_state_digest({"weight": standalone}),
        )

    def test_state_digest_hashes_large_tensors_in_bounded_chunks(self):
        import adgi.native_checkpoint_store as checkpoint_module

        tensor = torch.arange(600_000, dtype=torch.float32)
        original = checkpoint_module.ctypes.string_at
        requested_sizes = []

        def tracked_string_at(pointer, size):
            requested_sizes.append(size)
            return original(pointer, size)

        checkpoint_module.ctypes.string_at = tracked_string_at
        try:
            digest = _stable_checkpoint_state_digest({"large": tensor})
        finally:
            checkpoint_module.ctypes.string_at = original

        self.assertEqual(len(digest), 64)
        self.assertGreater(len(requested_sizes), 1)
        self.assertLessEqual(max(requested_sizes), 1024 * 1024)
        self.assertEqual(sum(requested_sizes), tensor.numel() * tensor.element_size())

    def test_state_digest_supports_bfloat16_and_empty_tensors(self):
        values = torch.tensor([1.0, -2.0], dtype=torch.bfloat16)
        empty = torch.empty((0, 3), dtype=torch.float32)
        digest = _stable_checkpoint_state_digest({"values": values, "empty": empty})
        self.assertEqual(len(digest), 64)

    def test_native_checkpoint_store_retry_recognizes_same_state_after_lease_release(self):
        model = build_model(self.config())
        first = self.save(model)
        self.store.release_lease(
            self.lease["session_id"], self.lease["owner"], self.lease["fencing_token"]
        )
        retried = self.save(model)
        self.assertEqual(retried["generation"], first["generation"])
        self.assertEqual(retried["object_digest"], first["object_digest"])
        self.assertTrue(retried["replayed"])
        self.assertEqual(self.store.get_head("native-training-session")["generation"], 1)

    def test_native_checkpoint_store_retry_rejects_changed_parent_preconditions(self):
        model = build_model(self.config())
        first = self.save(model)
        from adgi.checkpoint_store import IdempotencyConflict
        with self.assertRaises(IdempotencyConflict):
            save_native_checkpoint_to_store(
                self.store,
                "native-training-session",
                self.lease["owner"],
                self.lease["fencing_token"],
                expected_generation=1,
                expected_parent_digest=first["object_digest"],
                idempotency_key="native-checkpoint-1",
                model=model,
                training_state={"completed_epochs": 2, "global_step": 17},
                tokenizer_metadata={"vocab_size": 260, "tokenizer_fingerprint": "tok-v1"},
            )

    def test_native_restore_streams_checkpoint_without_get_head_payload(self):
        model = build_model(self.config())
        committed = self.save(model)
        with mock.patch.object(
            self.store, "get_head",
            side_effect=AssertionError("restore must not materialize checkpoint bytes"),
        ):
            candidate = restore_native_checkpoint_candidate(
                self.store, "native-training-session", model,
            )
        self.assertEqual(candidate.store_head["object_digest"], committed["object_digest"])
        self.assertNotIn("payload", candidate.store_head)

    def test_native_checkpoint_store_retry_rejects_changed_logical_state(self):
        model = build_model(self.config())
        self.save(model)
        with torch.no_grad():
            model.token_embedding.weight[0, 0].add_(1.0)
        from adgi.checkpoint_store import IdempotencyConflict
        with self.assertRaises(IdempotencyConflict):
            self.save(model)

    def test_roundtrip_prepares_isolated_candidate_and_preserves_live_model_and_rng(self):
        torch.manual_seed(701)
        model = build_model(self.config())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        saved = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        ewc_state = {
            "schema": "adgi-ewc-state-v1",
            "fisher": {"fixture.weight": torch.ones(2, 2)},
            "anchor": {"fixture.weight": torch.zeros(2, 2)},
            "anchor_batch_count": 1,
        }
        committed = self.save(
            model, optimizer=optimizer, continual_learning_state=ewc_state,
        )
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
        self.assertEqual(
            candidate.continual_learning_state["schema"], "adgi-ewc-state-v1"
        )
        self.assertTrue(torch.equal(
            candidate.continual_learning_state["fisher"]["fixture.weight"],
            torch.ones(2, 2),
        ))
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


if __name__ == "__main__":
    unittest.main()
