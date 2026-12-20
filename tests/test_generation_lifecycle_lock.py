import multiprocessing
import os
import tempfile
import unittest
from pathlib import Path

from adgi.generation_lifecycle import exclusive_generation_lock, _process_start_identity


def _acquire_lock_after_release(output_dir, acquired):
    with exclusive_generation_lock(output_dir):
        acquired.set()


def _exit_while_holding_lock(output_dir, acquired):
    with exclusive_generation_lock(output_dir):
        acquired.set()
        os._exit(17)


class GenerationLifecycleLockTests(unittest.TestCase):
    def test_current_process_has_stable_start_identity(self):
        identity = _process_start_identity(os.getpid())
        self.assertIsInstance(identity, str)
        self.assertTrue(identity)

    def test_lock_serializes_processes_and_recovers_after_owner_exit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            acquired = multiprocessing.Event()
            child = multiprocessing.Process(
                target=_acquire_lock_after_release, args=(root, acquired)
            )
            with exclusive_generation_lock(root):
                child.start()
                self.assertFalse(
                    acquired.wait(0.3),
                    "child acquired lock while parent still held it",
                )
            self.assertTrue(acquired.wait(5), "child did not acquire released lock")
            child.join(5)
            self.assertEqual(child.exitcode, 0)

            crashed = multiprocessing.Event()
            child = multiprocessing.Process(
                target=_exit_while_holding_lock, args=(root, crashed)
            )
            child.start()
            self.assertTrue(crashed.wait(5), "child never acquired lock before exit")
            child.join(5)
            self.assertEqual(child.exitcode, 17)
            with exclusive_generation_lock(root):
                self.assertTrue((root / ".publish.lock").is_file())


if __name__ == "__main__":
    unittest.main()
