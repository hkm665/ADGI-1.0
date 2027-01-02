import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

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
    main as export_main,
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

    def test_long_document_uses_code_aligned_bounded_context_window(self):
        short_model = ADGINativeContextEncoder(
            [self.bank_code, self.phrase_code],
            d_model=8,
            n_heads=2,
            n_layers=1,
            ff_dim=16,
            dropout=0.0,
            max_sequence_length=8,
        )
        text = "bank bank bank bank bank bank bank bank"
        record = {
            "document_id": "doc-long",
            "text": text,
            "expression": "bank",
            "start_char": 15,
            "end_char": 19,
            "code": self.bank_code,
            "sense_id": "finance",
        }
        exported = export_native_context_vectors([record], short_model, self.codec)
        self.assertEqual(len(exported), 1)
        self.assertGreater(exported[0]["context_window_start_char"], 0)
        self.assertLess(exported[0]["context_window_end_char"], len(text))
        self.assertEqual(
            exported[0]["context_text"],
            text[
                exported[0]["context_window_start_char"]:
                exported[0]["context_window_end_char"]
            ],
        )
        self.assertEqual(len(exported[0]["context_vector"]), 8)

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

    def test_export_rejects_code_not_matching_expression(self):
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

    def test_checkpoint_backed_export_cli_writes_evaluator_jsonl(self):
        from adgi.native_code_transformer import ADGINativeCodeLanguageModel

        config = {
            "d_model": 8,
            "n_heads": 2,
            "n_layers": 1,
            "ff_dim": 16,
            "dropout": 0.0,
            "max_sequence_length": 32,
            "causal": True,
        }
        model = ADGINativeCodeLanguageModel(
            [self.bank_code, self.phrase_code], **config
        )
        checkpoint = {
            "schema": "adgi-native-code-lm-best-v1",
            "codebook_sha256": self.codec.codebook_sha256,
            "codebook_metadata": self.codec.to_metadata(),
            "model_config": config,
            "model_state": model.state_dict(),
            "best_epoch": 1,
            "best_validation": {"nll_per_code": 1.0},
        }
        annotation = {
            "document_id": "doc-cli",
            "text": "bank is calm",
            "expression": "bank",
            "start_char": 0,
            "end_char": 4,
            "code": self.bank_code,
            "sense_id": "finance",
            "language": "en",
            "split": "test",
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            codebook_path = root / "codebook.json"
            checkpoint_path = root / "best.pt"
            annotation_path = root / "annotations.jsonl"
            output_path = root / "vectors.jsonl"
            codebook_path.write_text(
                json.dumps(self.codec.to_metadata(), ensure_ascii=False),
                encoding="utf-8",
            )
            torch.save(checkpoint, checkpoint_path)
            annotation_path.write_text(
                json.dumps(annotation, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                result = export_main([
                    "--annotations", str(annotation_path),
                    "--codebook", str(codebook_path),
                    "--checkpoint", str(checkpoint_path),
                    "--output", str(output_path),
                    "--batch-size", "1",
                    "--device", "cpu",
                ])
            self.assertEqual(result, 0)
            exported = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(exported["document_id"], "doc-cli")
            self.assertEqual(exported["sense_id"], "finance")
            self.assertEqual(len(exported["context_vector"]), 8)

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
