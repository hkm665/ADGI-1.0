import threading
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
            continual_learning_state={"schema": "adgi-ewc-state-v1"},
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
            continual_learning_state=None,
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
        self.assertEqual(
            activated.continual_learning_state["schema"], "adgi-ewc-state-v1"
        )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_rng))

    def test_activation_waits_until_worker_safe_boundary_exits(self):
        previous = NativeTrainingStateSnapshot(
            model=torch.nn.Linear(2, 2),
            optimizer=None,
            replay_buffer=None,
            data_stateful=None,
            training_state={"global_step": 2},
            tokenizer_metadata={},
            store_head={"generation": 2},
            continual_learning_state=None,
        )
        saved_rng = _capture_runtime_state()
        candidate = self.make_candidate(saved_rng)
        handle = NativeTrainingStateHandle(previous)
        worker_entered = threading.Event()
        release_worker = threading.Event()
        activation_started = threading.Event()
        activation_done = threading.Event()
        errors = []

        def worker():
            try:
                with handle.training_snapshot() as active:
                    self.assertIs(active, previous)
                    worker_entered.set()
                    if not release_worker.wait(5):
                        raise TimeoutError("test worker was not released")
            except BaseException as exc:
                errors.append(exc)

        def activate():
            try:
                activation_started.set()
                activate_native_checkpoint_candidate(handle, candidate)
            except BaseException as exc:
                errors.append(exc)
            finally:
                activation_done.set()

        worker_thread = threading.Thread(target=worker)
        worker_thread.start()
        self.assertTrue(worker_entered.wait(5))
        activation_thread = threading.Thread(target=activate)
        activation_thread.start()
        self.assertTrue(activation_started.wait(5))
        # Do not call snapshot() here: it intentionally takes the same lock and
        # would block this test thread until the worker is released.
        self.assertFalse(activation_done.wait(0.1))

        release_worker.set()
        worker_thread.join(5)
        activation_thread.join(5)
        self.assertFalse(worker_thread.is_alive())
        self.assertFalse(activation_thread.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(activation_done.is_set())
        self.assertIs(handle.snapshot().model, candidate.model)

    def test_rng_activation_failure_rolls_back_bundle_and_previous_rng(self):
        previous = NativeTrainingStateSnapshot(
            model=torch.nn.Linear(2, 2),
            optimizer=None,
            replay_buffer=None,
            data_stateful=None,
            training_state={"global_step": 2},
            tokenizer_metadata={},
            store_head={"generation": 2},
            continual_learning_state=None,
        )
        saved_rng = _capture_runtime_state()
        candidate = self.make_candidate(saved_rng)
        # Capture the live stream after candidate construction: constructing a
        # model consumes RNG, and that setup must not be mistaken for activation.
        torch.manual_seed(2468)
        previous_rng = torch.random.get_rng_state().clone()
        handle = NativeTrainingStateHandle(previous)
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
