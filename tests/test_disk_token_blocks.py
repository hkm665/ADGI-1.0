"""Regression tests for disk-backed token-block storage and loader integration."""
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None

from adgi.disk_token_blocks import DiskBackedTokenBlockDataset
from adgi.native_data import TextDocument, TokenBlockDataset, build_text_dataloaders
from adgi.native_transformer import ByteTokenizer


@unittest.skipIf(torch is None, "PyTorch is required")
class DiskBackedTokenBlockTests(unittest.TestCase):
    def documents(self):
        return [
            TextDocument(
                f"doc-{index}",
                " ".join(f"term{index}_{word}" for word in range(90)),
                f"source-{index}.txt",
                license_status="cc_by",
                license_ref="test-license",
            )
            for index in range(8)
        ]

    def test_disk_dataset_matches_memory_dataset(self):
        docs = self.documents()
        tokenizer = ByteTokenizer()
        with tempfile.TemporaryDirectory() as directory:
            memory = TokenBlockDataset(docs, tokenizer=tokenizer, max_seq_len=37)
            disk = DiskBackedTokenBlockDataset(
                docs, tokenizer=tokenizer, max_seq_len=37, cache_dir=directory,
                corpus_fingerprint="fixture-corpus-v1",
            )
            self.assertEqual(len(disk), len(memory))
            for index in range(len(memory)):
                self.assertTrue(torch.equal(disk[index], memory[index]))
            self.assertEqual(disk.manifest["block_count"], len(memory))

    def test_cache_reopens_without_reencoding_and_detects_corruption(self):
        docs = self.documents()
        with tempfile.TemporaryDirectory() as directory:
            first = DiskBackedTokenBlockDataset(
                docs, tokenizer=ByteTokenizer(), max_seq_len=41, cache_dir=directory,
                corpus_fingerprint="fixture-corpus-v1",
            )
            expected = first[0].clone()

            class NoEncodeTokenizer(ByteTokenizer):
                def encode(self, *args, **kwargs):
                    raise AssertionError("cache hit must not re-encode documents")

            reopened = DiskBackedTokenBlockDataset(
                docs, tokenizer=NoEncodeTokenizer(), max_seq_len=41, cache_dir=directory,
                corpus_fingerprint="fixture-corpus-v1",
            )
            self.assertTrue(torch.equal(expected, reopened[0]))
            with open(reopened.path / "tokens.i32", "r+b") as stream:
                stream.seek(0)
                stream.write(b"BAD!")
            with self.assertRaisesRegex(ValueError, "checksum"):
                DiskBackedTokenBlockDataset(
                    docs, tokenizer=ByteTokenizer(), max_seq_len=41, cache_dir=directory,
                    corpus_fingerprint="fixture-corpus-v1",
                )

    def test_loader_selects_disk_storage_and_fingerprints_it(self):
        docs = self.documents()
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = build_text_dataloaders(
                "unused", batch_size=2, max_seq_len=48, tokenizer=ByteTokenizer(),
                documents=docs, token_cache_dir=directory,
            )
            self.assertEqual(manifest["token_storage"], "disk_mmap_int32_v1")
            self.assertGreater(len(train.dataset), 0)
            self.assertGreater(len(validation.dataset), 0)
            batch = next(iter(train))
            self.assertIn("input_ids", batch)
            self.assertIn("labels", batch)


if __name__ == "__main__":
    unittest.main()
