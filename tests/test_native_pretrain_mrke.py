import unittest

from adgi.cognitive_context import CognitiveContextItem
from adgi.native_data import TextDocument, round_source_corpus_fingerprint
from adgi.native_pretrain import _validate_round_context, build_parser


class MRKEPretrainCliTests(unittest.TestCase):
    def make_round(self):
        document = TextDocument(
            document_id="doc-1",
            text="The source says the shipment was delayed.",
            source="round.jsonl",
            context=(
                CognitiveContextItem(
                    channel="task",
                    text='{"round_id":"r1","round_index":1,"round_objective":"extract facts"}',
                    source_ref="round://r1",
                    trust="candidate",
                ),
                CognitiveContextItem(
                    channel="evidence",
                    text="Original source passage",
                    source_ref="source://doc-1",
                    trust="untrusted",
                ),
            ),
            source_corpus_id="corpus-main",
        )
        metadata = {
            "schema": "adgi-mrke-round-v1",
            "round_id": "r1",
            "round_index": 1,
            "round_objective": "extract facts",
            "source_corpus_id": "corpus-main",
            "source_digest": round_source_corpus_fingerprint([document]),
            "round_policy_version": "mrke-policy-v1",
        }
        return document, metadata

    def test_round_manifest_cli_flags_are_explicit(self):
        args = build_parser().parse_args([
            "--data", "data.jsonl",
            "--output", "model.pt",
            "--round-manifest", "round.json",
            "--use-cognitive-context",
        ])
        self.assertEqual(args.round_manifest, "round.json")
        self.assertFalse(args.allow_multi_round_transition)

    def test_round_context_requires_exact_source_and_task_identity(self):
        document, metadata = self.make_round()
        _validate_round_context([document], metadata)
        changed = TextDocument(
            document.document_id,
            document.text + " changed",
            document.source,
            document.context,
            source_corpus_id=document.source_corpus_id,
        )
        with self.assertRaisesRegex(ValueError, "source_digest"):
            _validate_round_context([changed], metadata)


if __name__ == "__main__":
    unittest.main()
