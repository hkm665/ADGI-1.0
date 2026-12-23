import hashlib
import unittest
from dataclasses import replace

import pytest

# This test belongs to the native-pretraining extension, which is not yet
# present on the legacy main baseline. Keep it active when the module lands.
pytest.importorskip("adgi.cognitive_context")

from adgi.cognitive_context import CognitiveContextItem
from adgi.multi_round_extraction import ExtractionRound, build_round_conditioning_context
from adgi.native_data import TextDocument, round_source_corpus_fingerprint
from adgi.native_pretrain import _validate_round_context


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class NativePretrainRoundContextTests(unittest.TestCase):
    def make_round(self):
        evidence = CognitiveContextItem(
            channel="evidence",
            text="The source document states A causes B.",
            source_ref="source://doc-1",
            trust="untrusted",
        )
        source = TextDocument(
            "doc-1", "The source document states A causes B.",
            "corpus/doc-1.txt", (evidence,),
            source_group_id="source-family-1",
            source_corpus_id="corpus-v1",
        )
        digest = round_source_corpus_fingerprint([source])
        spec = ExtractionRound(
            "round-1", 1, "extract causal relations",
            "corpus-v1", digest,
        )
        context = build_round_conditioning_context(
            spec, source_text=source.text, source_ref=evidence.source_ref,
        )
        document = replace(source, context=tuple(
            CognitiveContextItem(**item) for item in context
        ))
        return spec, document

    def test_round_preflight_accepts_exact_source_corpus_binding(self):
        spec, document = self.make_round()
        _validate_round_context([document], spec.to_dict())

    def test_round_preflight_rejects_source_text_tampering(self):
        spec, document = self.make_round()
        tampered = replace(document, text=document.text + " injected")
        with self.assertRaisesRegex(ValueError, "source_digest"):
            _validate_round_context([tampered], spec.to_dict())

    def test_round_preflight_rejects_evidence_text_or_source_ref_tampering(self):
        spec, document = self.make_round()
        evidence = [
            replace(item, text=item.text + " changed")
            if item.channel == "evidence" else item
            for item in document.context
        ]
        with self.assertRaisesRegex(ValueError, "source_digest"):
            _validate_round_context([replace(document, context=tuple(evidence))], spec.to_dict())

        swapped = [
            replace(item, source_ref="source://other")
            if item.channel == "evidence" else item
            for item in document.context
        ]
        with self.assertRaisesRegex(ValueError, "source_digest"):
            _validate_round_context([replace(document, context=tuple(swapped))], spec.to_dict())

    def test_round_preflight_rejects_missing_documents_and_wrong_corpus_id(self):
        spec, document = self.make_round()
        with self.assertRaisesRegex(ValueError, "source_digest"):
            _validate_round_context([], spec.to_dict())
        wrong_id = replace(document, source_corpus_id="another-corpus")
        with self.assertRaisesRegex(ValueError, "source_digest|source_corpus_id"):
            _validate_round_context([wrong_id], spec.to_dict())


if __name__ == "__main__":
    unittest.main()
