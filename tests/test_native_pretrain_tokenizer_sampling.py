import unittest

from adgi.native_data import TextDocument
from adgi.native_pretrain import _build_tokenizer_corpus


def _documents():
    rows = []
    for index in range(18):
        language = "zh" if index % 2 == 0 else "en"
        domain = ("science", "history", "general")[index % 3]
        source_id = f"source-{index % 3}"
        if language == "zh":
            text = (f"中文语料标记 DOC{index} 领域{domain} 来源{source_id}。" * 100)
        else:
            text = (f"English corpus marker DOC{index} domain {domain} source {source_id}. " * 100)
        rows.append(TextDocument(
            document_id=f"doc-{index:02d}",
            text=text,
            source=f"{source_id}/doc-{index}.txt",
            language=language,
            domain=domain,
            source_id=source_id,
        ))
    return rows


class NativePretrainTokenizerSamplingTests(unittest.TestCase):
    def test_tokenizer_sample_is_stratified_across_languages_sources_and_domains(self):
        samples = _build_tokenizer_corpus(
            _documents(), include_context=False, max_bytes=18 * 256
        )
        self.assertEqual(len(samples), 18)
        self.assertTrue(any("中文语料" in sample for sample in samples))
        self.assertTrue(any("English corpus" in sample for sample in samples))
        self.assertLessEqual(
            sum(len(sample.encode("utf-8")) for sample in samples), 18 * 256
        )

    def test_tokenizer_sample_is_deterministic_and_byte_bounded(self):
        documents = _documents()
        first = _build_tokenizer_corpus(documents, include_context=False, max_bytes=4096)
        second = _build_tokenizer_corpus(documents, include_context=False, max_bytes=4096)
        self.assertEqual(first, second)
        self.assertLessEqual(sum(len(sample.encode("utf-8")) for sample in first), 4096)

    def test_tokenizer_sample_does_not_stop_at_the_first_document_prefix(self):
        samples = _build_tokenizer_corpus(
            _documents(), include_context=False, max_bytes=18 * 256
        )
        markers = {f"DOC{index}" for index in range(18)}
        found = {marker for sample in samples for marker in markers if marker in sample}
        self.assertGreaterEqual(len(found), 12)


if __name__ == "__main__":
    unittest.main()
