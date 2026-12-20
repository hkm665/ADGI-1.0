import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import shutil

from adgi.generation_lifecycle import collect_old_generations


def _make_generations(root: Path):
    generations = root / "generations"
    generations.mkdir(parents=True)
    old = generations / "generation-old"
    current = generations / "generation-current"
    old.mkdir()
    current.mkdir()
    (old / ".published").write_text("old", encoding="utf-8")
    (current / ".published").write_text("current", encoding="utf-8")
    os.utime(old / ".published", ns=(1_000_000_000, 1_000_000_000))
    os.utime(current / ".published", ns=(2_000_000_000, 2_000_000_000))
    (root / "CURRENT").write_text("generation-current\n", encoding="utf-8")
    return old, current


class GenerationGarbageCollectionTests(unittest.TestCase):
    def test_interrupted_tombstone_delete_is_recovered_on_next_gc(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old, current = _make_generations(root)
            partial_payload = old / "payload.bin"
            partial_payload.write_bytes(b"generation payload")
            real_rmtree = shutil.rmtree

            def fail_tombstone_delete(path, *args, **kwargs):
                if Path(path).name.startswith(".gc-"):
                    # Simulate a crash after one child has already been removed.
                    (Path(path) / "payload.bin").unlink(missing_ok=True)
                    raise OSError("simulated interrupted partial tombstone deletion")
                return real_rmtree(path, *args, **kwargs)

            with mock.patch("shutil.rmtree", side_effect=fail_tombstone_delete):
                first = collect_old_generations(root, keep_last=1)

            self.assertFalse(old.exists())
            self.assertTrue(current.is_dir())
            self.assertEqual((root / "CURRENT").read_text(encoding="utf-8").strip(), current.name)
            self.assertEqual(first["retained"], [current.name])
            self.assertEqual(len(first["pending"]), 1)
            tombstone = root / "generations" / first["pending"][0]
            self.assertTrue(tombstone.is_dir())
            self.assertFalse((tombstone / "payload.bin").exists())

            second = collect_old_generations(root, keep_last=1)
            self.assertEqual(second["pending"], [])
            self.assertFalse(tombstone.exists())
            self.assertTrue(current.is_dir())
            self.assertEqual((root / "CURRENT").read_text(encoding="utf-8").strip(), current.name)

    def test_repeated_gc_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old, current = _make_generations(root)
            first = collect_old_generations(root, keep_last=1)
            second = collect_old_generations(root, keep_last=1)
            third = collect_old_generations(root, keep_last=1)

            self.assertEqual(first["removed"], [old.name])
            self.assertEqual(second["removed"], [])
            self.assertEqual(third["removed"], [])
            self.assertEqual(second["pending"], [])
            self.assertEqual(third["pending"], [])
            self.assertTrue(current.is_dir())
            self.assertEqual((root / "CURRENT").read_text(encoding="utf-8").strip(), current.name)

    def test_gc_removes_stale_non_directory_tombstone_without_touching_neighbors(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old, current = _make_generations(root)
            generations = root / "generations"
            stale_file = generations / ".gc-interrupted-file"
            stale_file.write_text("partial marker", encoding="utf-8")

            result = collect_old_generations(root, keep_last=1)

            self.assertFalse(stale_file.exists())
            self.assertFalse(old.exists())
            self.assertTrue(current.is_dir())
            self.assertEqual(result["pending"], [])
            self.assertEqual(result["removed"], [old.name])

    def test_stale_tombstone_cleanup_does_not_follow_nested_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old, current = _make_generations(root)
            generations = root / "generations"
            outside = root / "outside"
            outside.mkdir()
            protected = outside / "keep.txt"
            protected.write_text("must remain", encoding="utf-8")
            tombstone = generations / ".gc-interrupted-directory"
            tombstone.mkdir()
            try:
                (tombstone / "external").symlink_to(outside, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"directory symlinks unavailable: {exc}")

            result = collect_old_generations(root, keep_last=1)

            self.assertFalse(tombstone.exists())
            self.assertTrue(protected.is_file())
            self.assertEqual(protected.read_text(encoding="utf-8"), "must remain")
            self.assertTrue(current.is_dir())
            self.assertEqual(result["pending"], [])

    def test_current_generation_is_never_moved_to_tombstone(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old, current = _make_generations(root)
            result = collect_old_generations(root, keep_last=1)
            self.assertTrue(current.is_dir())
            self.assertFalse(old.exists())
            self.assertEqual(result["current"], current.name)
            self.assertEqual(result["removed"], [old.name])


if __name__ == "__main__":
    unittest.main()
