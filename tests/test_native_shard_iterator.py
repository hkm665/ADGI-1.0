import json, tempfile, unittest
from pathlib import Path
from adgi.natural_language_codec import DICTIONARY_CODE_BASE, FixedWidthNaturalLanguageCodec, InformationUnit
from experiments.adgi_model_output.iter_native_corpus_examples import iter_batches, iter_shard_examples
class NativeShardIteratorTests(unittest.TestCase):
    def setUp(self):
        self.codec = FixedWidthNaturalLanguageCodec([InformationUnit("bank", DICTIONARY_CODE_BASE + 11, language="en", kind="word"), InformationUnit("river", DICTIONARY_CODE_BASE + 12, language="en", kind="word")])
    def _shard(self, root):
        path = root / "train.jsonl"
        rows = [{"document_id": f"d{i}", "text": "bank river " * (i + 1)} for i in range(8)]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path, rows
    def test_streams_examples(self):
        with tempfile.TemporaryDirectory() as temp:
            path, _ = self._shard(Path(temp))
            iterator = iter_shard_examples(path, self.codec, max_input_length=5)
            first = next(iterator); rest = list(iterator)
            self.assertTrue(rest)
            self.assertTrue(all(len(x["input"]) == len(x["target"]) for x in [first, *rest]))
    def test_bounded_shuffle_is_deterministic_and_changes_order(self):
        with tempfile.TemporaryDirectory() as temp:
            path, _ = self._shard(Path(temp))
            kwargs = dict(max_input_length=5, shuffle_buffer_size=3, seed=71)
            first = list(iter_shard_examples(path, self.codec, **kwargs))
            self.assertEqual(first, list(iter_shard_examples(path, self.codec, **kwargs)))
            plain = list(iter_shard_examples(path, self.codec, max_input_length=5))
            self.assertNotEqual([x["document_id"] for x in first], [x["document_id"] for x in plain])
    def test_batches_keep_tail(self):
        self.assertEqual(list(iter_batches(iter(range(7)), 3)), [[0,1,2],[3,4,5],[6]])
    def test_document_chunks_match_reference_encoder(self):
        from experiments.adgi_model_output.iter_native_corpus_examples import iter_encoded_document_chunks
        text = "bank river bank river bank"
        expected = []
        payload = self.codec.encode(text, add_bos=False, add_eos=False)
        for start in range(0, len(payload), 4):
            expected.append((len(expected), [1, *payload[start:start+4], 2]))
        actual = list(iter_encoded_document_chunks(text, self.codec, max_input_length=5))
        self.assertEqual(actual, expected)
    def test_empty_document_produces_one_valid_chunk(self):
        from experiments.adgi_model_output.iter_native_corpus_examples import iter_encoded_document_chunks
        self.assertEqual(list(iter_encoded_document_chunks("", self.codec, max_input_length=5)), [(0, [1, 2])])
if __name__ == "__main__": unittest.main()