import hashlib
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path

from adgi.disk_backed_identity import DiskBackedIdentityIndex


class DiskBackedIdentityIndexTests(unittest.TestCase):
    def test_exact_duplicates_share_split_and_distinct_content_does_not(self):
        with tempfile.TemporaryDirectory() as temp, sqlite3.connect(":memory:") as db:
            index = DiskBackedIdentityIndex(db, Path(temp) / "identities.bin", chunk_size=3)
            try:
                first = b"normalized text with unicode: \xe6\xb1\x89"
                split_a, existed_a = index.resolve(io.BytesIO(first), hashlib.sha256(first).hexdigest(), len(first))
                split_b, existed_b = index.resolve(io.BytesIO(first), hashlib.sha256(first).hexdigest(), len(first))
                other = b"different content"
                split_c, existed_c = index.resolve(io.BytesIO(other), hashlib.sha256(other).hexdigest(), len(other))
                self.assertEqual(split_a, split_b)
                self.assertFalse(existed_a)
                self.assertTrue(existed_b)
                self.assertFalse(existed_c)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM content_identities").fetchone()[0], 2)
            finally:
                index.close()

    def test_hash_collision_is_verified_byte_for_byte(self):
        forced_digest = "a" * 64
        with tempfile.TemporaryDirectory() as temp, sqlite3.connect(":memory:") as db:
            index = DiskBackedIdentityIndex(db, Path(temp) / "identities.bin", chunk_size=2)
            try:
                split_a, existed_a = index.resolve(io.BytesIO(b"aaaa"), forced_digest, 4)
                split_b, existed_b = index.resolve(io.BytesIO(b"bbbb"), forced_digest, 4)
                split_c, existed_c = index.resolve(io.BytesIO(b"aaaa"), forced_digest, 4)
                self.assertFalse(existed_a)
                self.assertFalse(existed_b)
                self.assertTrue(existed_c)
                self.assertEqual(split_a, split_b)  # same digest => same deterministic partition
                self.assertEqual(split_a, split_c)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM content_identities").fetchone()[0], 2)
            finally:
                index.close()

    def test_rejects_spool_length_mismatch(self):
        with tempfile.TemporaryDirectory() as temp, sqlite3.connect(":memory:") as db:
            index = DiskBackedIdentityIndex(db, Path(temp) / "identities.bin")
            try:
                with self.assertRaisesRegex(ValueError, "ended before"):
                    index.resolve(io.BytesIO(b"abc"), hashlib.sha256(b"abc").hexdigest(), 4)
                with self.assertRaisesRegex(ValueError, "more bytes"):
                    index.resolve(io.BytesIO(b"abcd"), hashlib.sha256(b"abc").hexdigest(), 3)
            finally:
                index.close()


if __name__ == "__main__":
    unittest.main()
