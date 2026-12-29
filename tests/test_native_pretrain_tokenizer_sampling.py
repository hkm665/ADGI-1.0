import unittest
from types import SimpleNamespace

from adgi.native_pretrain import _build_tokenizer_corpus


class TokenizerCorpusSamplingTests(unittest.TestCase):
    def test_sampling_reaches_documents_beyond_the_corpus_prefix(self):
        docs = [
            SimpleNamespace(text="A" * 1000, context=()),
            SimpleNamespace(text="B" * 1000, context=()),
            SimpleNamespace(text="C" * 1000, context=()),
            SimpleNamespace(text="D" * 1000, context=()),
        ]
        samples = _build_tokenizer_corpus(
            docs, include_context=False, max_bytes=400, seed=19,
        )
        combined = "".join(samples)
        self.assertEqual(len(combined.encode("utf-8")), 400)
        self.assertEqual(set(combined), {"A", "B", "C", "D"})

    def test_sampling_is_deterministic_for_a_fixed_seed(self):
        docs = [
            SimpleNamespace(text="甲乙丙丁" * 100, context=()),
            SimpleNamespace(text="alpha beta gamma " * 100, context=()),
            SimpleNamespace(text="数字123符号!? " * 100, context=()),
        ]
        first = _build_tokenizer_corpus(
            docs, include_context=False, max_bytes=180, seed=23,
        )
        second = _build_tokenizer_corpus(
            docs, include_context=False, max_bytes=180, seed=23,
        )
        self.assertEqual(first, second)

    def test_sampling_budget_is_bounded_and_short_documents_share_samples(self):
        docs = [
            SimpleNamespace(text="短文", context=()),
            SimpleNamespace(text="x" * 500, context=()),
            SimpleNamespace(text="y" * 500, context=()),
        ]
        samples = _build_tokenizer_corpus(
            docs, include_context=False, max_bytes=100, seed=5,
        )
        self.assertLessEqual(sum(len(item.encode("utf-8")) for item in samples), 100)
        self.assertTrue(any("短文" in item for item in samples))

    def test_multibyte_sampling_preserves_utf8_codepoints_within_budget(self):
        docs = [
            SimpleNamespace(text="汉字🙂语言模型" * 100, context=()),
            SimpleNamespace(text="自然语言对话训练" * 100, context=()),
        ]
        samples = _build_tokenizer_corpus(
            docs, include_context=False, max_bytes=137, seed=31,
        )
        combined = "".join(samples)
        self.assertGreater(len(combined), 0)
        self.assertLessEqual(len(combined.encode("utf-8")), 137)
        self.assertNotIn("\ufffd", combined)
        for sample in samples:
            self.assertEqual(sample.encode("utf-8").decode("utf-8"), sample)

    def test_sampling_never_reuses_character_spans_from_a_long_document(self):
        text = "".join(chr(0x400 + index) for index in range(256))
        docs = [SimpleNamespace(text=text, context=())]
        samples = _build_tokenizer_corpus(
            docs, include_context=False, max_bytes=160, seed=37,
        )
        observed = "".join(samples)
        self.assertEqual(len(observed), len(set(observed)))
        self.assertEqual(
            sum(len(item.encode("utf-8")) for item in samples),
            len(observed.encode("utf-8")),
        )

    def test_context_is_included_only_when_requested(self):
        docs = [
            SimpleNamespace(
                text="main text",
                context=(SimpleNamespace(text="context-only"),),
            )
        ]
        without_context = "".join(_build_tokenizer_corpus(
            docs, include_context=False, max_bytes=100, seed=1,
        ))
        with_context = "".join(_build_tokenizer_corpus(
            docs, include_context=True, max_bytes=100, seed=1,
        ))
        self.assertNotIn("context-only", without_context)
        self.assertIn("context-only", with_context)


if __name__ == "__main__":
    unittest.main()
