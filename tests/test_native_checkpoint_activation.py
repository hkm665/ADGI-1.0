import unittest
from unittest import mock

try:
    import torch
except ImportError:
    torch = None

from adgi.native_checkpoint_store import (
    NativeCheckpointCandidate,
    NativeTrainingStateHandle,
    NativeTrainingStateSnapshot,
    activate_native_checkpoint_candidate,
)
from adgi.native_training import _capture_runtime_state, _restore_runtime_state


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
        with handle.training_snapshot() as worker_snapshot:
            self.assertIs(worker_snapshot, activated)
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
