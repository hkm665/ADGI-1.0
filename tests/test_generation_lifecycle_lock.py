import multiprocessing
import os
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from adgi.generation_lifecycle import exclusive_generation_lock, pin_generation, _process_start_identity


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

    @unittest.skipIf(os.name == "nt", "POSIX flock finalizer behavior")
    def test_lock_descriptor_closes_when_unlock_raises(self):
        import fcntl

        real_flock = fcntl.flock

        def fail_unlock(fd, operation):
            if operation == fcntl.LOCK_UN:
                raise OSError("simulated unlock failure")
            return real_flock(fd, operation)

        with tempfile.TemporaryDirectory() as temp:
            with mock.patch("fcntl.flock", side_effect=fail_unlock):
                with mock.patch("adgi.generation_lifecycle.os.close", wraps=os.close) as close:
                    with self.assertRaisesRegex(OSError, "simulated unlock failure"):
                        with exclusive_generation_lock(Path(temp)):
                            pass
                    close.assert_called_once()

    def test_named_generation_lease_survives_current_pointer_advance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            generation = root / "generations" / "generation-original"
            generation.mkdir(parents=True)
            with pin_generation(root, "generation-original") as pinned:
                self.assertEqual(pinned, generation)
                leases = list((generation / ".leases").glob("*.json"))
                self.assertEqual(len(leases), 1)
                (root / "CURRENT").write_text("generation-new\\n", encoding="utf-8")
            self.assertEqual(list((generation / ".leases").glob("*.json")), [])

    def test_named_generation_lease_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "invalid generation id"):
                with pin_generation(Path(temp), "../generation-escape"):
                    pass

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
