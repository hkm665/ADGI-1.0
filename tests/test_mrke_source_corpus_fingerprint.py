import unittest

from adgi.cognitive_context import CognitiveContextItem
from adgi.native_data import TextDocument, round_source_corpus_fingerprint


class MRKESourceCorpusFingerprintTests(unittest.TestCase):
    def make_doc(self, document_id, text, *, corpus="corpus-v1", source_ref="source://a"):
        return TextDocument(
            document_id=document_id,
            text=text,
            source="round.jsonl",
            context=(CognitiveContextItem(
                channel="evidence",
                text="untrusted source evidence",
                source_ref=source_ref,
                trust="untrusted",
            ),),
            source_corpus_id=corpus,
        )

    def test_digest_is_order_independent_and_binds_source_content_and_evidence(self):
        first = self.make_doc("doc-a", "candidate A")
        second = self.make_doc("doc-b", "candidate B", source_ref="source://b")
        digest = round_source_corpus_fingerprint([first, second])
        self.assertEqual(digest, round_source_corpus_fingerprint([second, first]))
        self.assertNotEqual(
            digest,
            round_source_corpus_fingerprint([
                self.make_doc("doc-a", "candidate A changed"),
                second,
            ]),
        )
        self.assertNotEqual(
            digest,
            round_source_corpus_fingerprint([
                self.make_doc("doc-a", "candidate A", source_ref="source://changed"),
                second,
            ]),
        )

    def test_rejects_missing_or_mixed_corpus_identity(self):
        with self.assertRaisesRegex(ValueError, "lacks source_corpus_id"):
            round_source_corpus_fingerprint([
                TextDocument("doc-a", "text", "source")
            ])
        with self.assertRaisesRegex(ValueError, "share one source_corpus_id"):
            round_source_corpus_fingerprint([
                self.make_doc("doc-a", "A", corpus="one"),
                self.make_doc("doc-b", "B", corpus="two"),
            ])

    def test_rejects_untrusted_evidence_without_source_reference(self):
        invalid = TextDocument(
            "doc-a", "text", "source",
            context=(CognitiveContextItem(
                channel="evidence", text="evidence", source_ref=None, trust="untrusted"
            ),),
            source_corpus_id="corpus-v1",
        )
        with self.assertRaisesRegex(ValueError, "invalid source evidence binding"):
            round_source_corpus_fingerprint([invalid])


if __name__ == "__main__":
    unittest.main()
