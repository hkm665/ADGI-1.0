import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("native ADGI context export tests require PyTorch")

from adgi.natural_language_codec import (
    DICTIONARY_CODE_BASE,
    FixedWidthNaturalLanguageCodec,
    InformationUnit,
)
from adgi.native_code_transformer import ADGINativeContextEncoder
from experiments.adgi_model_output.export_native_context_vectors import (
    export_native_context_vectors,
)


class NativeContextExportTests(unittest.TestCase):
    def setUp(self):
        self.bank_code = DICTIONARY_CODE_BASE + 300
        self.phrase_code = DICTIONARY_CODE_BASE + 301
        self.codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("bank", self.bank_code, language="en", kind="word"),
            InformationUnit("river bank", self.phrase_code, language="en", kind="phrase"),
        ])
        self.model = ADGINativeContextEncoder(
            [self.bank_code, self.phrase_code],
            d_model=8,
            n_heads=2,
            n_layers=1,
            ff_dim=16,
            dropout=0.0,
            max_sequence_length=32,
        )
        self.model.eval()

    def test_export_uses_native_hidden_states_and_preserves_annotations(self):
        records = [
            {
                "document_id": "doc-1",
                "text": "river bank is calm",
                "expression": "river bank",
                "start_char": 0,
                "end_char": 10,
                "code": self.phrase_code,
                "sense_id": "geography",
                "language": "en",
                "split": "test",
            },
            {
                "document_id": "doc-2",
                "text": "bank approved the loan",
                "expression": "bank",
                "start_char": 0,
                "end_char": 4,
                "code": self.bank_code,
                "sense_id": "finance",
                "language": "en",
                "split": "train",
            },
        ]
        exported = export_native_context_vectors(records, self.model, self.codec, batch_size=2)
        self.assertEqual(len(exported), 2)
        self.assertEqual(exported[0]["context_vector"].__len__(), 8)
        self.assertEqual(exported[0]["code"], self.phrase_code)
        self.assertEqual(exported[0]["split"], "test")
        self.assertEqual(exported[1]["sense_id"], "finance")
        self.assertTrue(all(torch.isfinite(torch.tensor(row["context_vector"])).all() for row in exported))

    def test_export_rejects_expression_span_mismatch(self):
        record = {
            "document_id": "doc-1",
            "text": "river bank is calm",
            "expression": "bank",
            "start_char": 0,
            "end_char": 10,
            "code": self.phrase_code,
            "sense_id": "geography",
        }
        with self.assertRaisesRegex(ValueError, "does not match its original-text span"):
            export_native_context_vectors([record], self.model, self.codec)

    def test_export_rejects_span_not_represented_by_one_code(self):
        record = {
            "document_id": "doc-1",
            "text": "bank river",
            "expression": "bank river",
            "start_char": 0,
            "end_char": 10,
            "code": self.bank_code,
            "sense_id": "mixed",
        }
        with self.assertRaisesRegex(ValueError, "does not match the supplied ADGI code"):
            export_native_context_vectors([record], self.model, self.codec)

    def test_export_rejects_invalid_split_types(self):
        record = {
            "document_id": "doc-1",
            "text": "bank",
            "expression": "bank",
            "start_char": 0,
            "end_char": 4,
            "code": self.bank_code,
            "sense_id": "finance",
            "split": ["train"],
        }
        with self.assertRaisesRegex(ValueError, "split must be"):
            export_native_context_vectors([record], self.model, self.codec)


if __name__ == "__main__":
    unittest.main()
