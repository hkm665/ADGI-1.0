import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    raise unittest.SkipTest("paired Unicode ablation tests require PyTorch")

from adgi.natural_language_codec import (
    DICTIONARY_CODE_BASE,
    RAW_UNICODE_BASE,
    FixedWidthNaturalLanguageCodec,
    InformationUnit,
)
from adgi.native_code_transformer import ADGINativeCodeLanguageModel
from adgi.native_code_checkpoint import load_native_code_checkpoint
from experiments.adgi_model_output.run_paired_unicode_conditioning_ablation import (
    _paired_initialization,
    run_paired_experiment,
)


class PairedUnicodeConditioningAblationTests(unittest.TestCase):
    def test_arms_share_identical_initial_weights_and_report_trainable_parameters(self):
        result = _paired_initialization(
            [DICTIONARY_CODE_BASE + 1],
            {
                "d_model": 8,
                "n_heads": 2,
                "n_layers": 1,
                "ff_dim": 16,
                "dropout": 0.0,
                "max_sequence_length": 16,
                "causal": True,
                "share_unicode_context_embeddings": True,
            },
            1729,
        )
        self.assertEqual(len(result["initial_state_sha256"]), 64)
        conditional = result["parameter_counts"]["conditional"]
        independent = result["parameter_counts"]["independent"]
        self.assertEqual(conditional["total"], independent["total"])
        self.assertEqual(conditional["trainable"], independent["trainable"])
        self.assertEqual(conditional["frozen"], independent["frozen"])
        self.assertEqual(conditional["total"] - conditional["trainable"], conditional["frozen"])
        self.assertEqual(independent["total"] - independent["trainable"], independent["frozen"])
        model = ADGINativeCodeLanguageModel(
            dictionary_codes=[DICTIONARY_CODE_BASE + 1],
            d_model=8,
            n_heads=2,
            n_layers=1,
            ff_dim=16,
            dropout=0.0,
            max_sequence_length=16,
            causal=True,
            conditional_unicode=True,
            share_unicode_context_embeddings=True,
        )
        self.assertIs(
            model.objective.high_context,
            model.encoder.code_embedding.unicode_high_embedding,
        )
        self.assertIs(
            model.objective.middle_context,
            model.encoder.code_embedding.unicode_mid_embedding,
        )

    def test_conditioning_gradients_are_confined_to_conditional_prefix_path(self):
        dictionary_codes = [DICTIONARY_CODE_BASE + 1]
        target = torch.tensor([[RAW_UNICODE_BASE + ord("🙂")]], dtype=torch.long)
        hidden = torch.zeros((1, 1, 8), dtype=torch.float32)

        models = {}
        for label, conditional in (("conditional", True), ("independent", False)):
            models[label] = ADGINativeCodeLanguageModel(
                dictionary_codes=dictionary_codes,
                d_model=8,
                n_heads=2,
                n_layers=1,
                ff_dim=16,
                dropout=0.0,
                max_sequence_length=8,
                causal=True,
                conditional_unicode=conditional,
                share_unicode_context_embeddings=True,
            )
            result = models[label].objective(hidden, target)
            result["loss"].backward()

        conditional_embedding = models["conditional"].encoder.code_embedding
        independent_embedding = models["independent"].encoder.code_embedding
        self.assertIsNotNone(conditional_embedding.unicode_high_embedding.weight.grad)
        self.assertIsNotNone(conditional_embedding.unicode_mid_embedding.weight.grad)
        self.assertGreater(
            conditional_embedding.unicode_high_embedding.weight.grad.abs().sum().item(),
            0.0,
        )
        self.assertGreater(
            conditional_embedding.unicode_mid_embedding.weight.grad.abs().sum().item(),
            0.0,
        )
        self.assertIsNone(independent_embedding.unicode_high_embedding.weight.grad)
        self.assertIsNone(independent_embedding.unicode_mid_embedding.weight.grad)

    def test_tiny_paired_run_trains_both_arms_and_replays_test_metrics(self):
        codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("bank", DICTIONARY_CODE_BASE + 1, language="en", kind="word"),
            InformationUnit("river", DICTIONARY_CODE_BASE + 2, language="en", kind="word"),
        ])
        rows = [
            {"document_id": f"doc-{i}", "text": f"bank river 🙂 sample {i}"}
            for i in range(8)
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corpus_path = root / "corpus.jsonl"
            corpus_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            codebook_path = root / "codebook.json"
            codebook_path.write_text(
                json.dumps(codec.to_metadata(), ensure_ascii=False),
                encoding="utf-8",
            )
            report = run_paired_experiment(
                corpus_path,
                codebook_path,
                root / "output",
                seeds=[1729],
                epochs=1,
                batch_size=2,
                d_model=8,
                n_heads=2,
                n_layers=1,
                max_sequence_length=32,
                patience=1,
                device="cpu",
            )
            self.assertEqual(report["schema"], "adgi-paired-unicode-conditioning-ablation-v1")
            arms = report["runs"][0]["arms"]
            self.assertTrue(arms["conditional"]["independent_replay"]["valid"])
            self.assertTrue(arms["independent"]["independent_replay"]["valid"])
            self.assertEqual(
                arms["conditional"]["corpus_sha256"],
                arms["independent"]["corpus_sha256"],
            )
            self.assertEqual(
                arms["conditional"]["split_manifest_sha256"],
                arms["independent"]["split_manifest_sha256"],
            )
            self.assertTrue((root / "output" / "paired_ablation_report.json").is_file())

            # Reconstruct both trained checkpoints independently and verify
            # that shared Unicode context tables remain true parameter aliases.
            for label in ("conditional", "independent"):
                training_report_path = root / "output" / arms[label]["report_path"]
                training_report = json.loads(training_report_path.read_text(encoding="utf-8"))
                best_checkpoint_path = (
                    training_report_path.parent
                    / training_report["artifact_manifest"]["best_checkpoint"]["file"]
                )
                restored, checkpoint_info = load_native_code_checkpoint(
                    best_checkpoint_path, codec, device="cpu"
                )
                self.assertTrue(
                    checkpoint_info["model_config"]["share_unicode_context_embeddings"]
                )
                self.assertIs(
                    restored.objective.high_context,
                    restored.encoder.code_embedding.unicode_high_embedding,
                )
                self.assertIs(
                    restored.objective.middle_context,
                    restored.encoder.code_embedding.unicode_mid_embedding,
                )


if __name__ == "__main__":
    unittest.main()
