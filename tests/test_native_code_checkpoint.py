import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    raise unittest.SkipTest("native ADGI checkpoint tests require PyTorch")

from adgi.natural_language_codec import (
    DICTIONARY_CODE_BASE,
    FixedWidthNaturalLanguageCodec,
    InformationUnit,
)
from adgi.native_code_transformer import ADGINativeCodeLanguageModel
from adgi.native_code_checkpoint import load_native_code_checkpoint
from adgi.codebook_registry import create_root_release, checkpoint_release_binding


class NativeCodeCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.code = DICTIONARY_CODE_BASE + 801
        self.codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("bank", self.code, language="en", kind="word"),
        ])
        self.config = {
            "d_model": 8,
            "n_heads": 2,
            "n_layers": 1,
            "ff_dim": 16,
            "dropout": 0.0,
            "max_sequence_length": 16,
            "causal": True,
        }
        self.model = ADGINativeCodeLanguageModel([self.code], **self.config)

    def _checkpoint(self, schema="adgi-native-code-lm-best-v1", state=None):
        checkpoint = {
            "schema": schema,
            "codebook_sha256": self.codec.codebook_sha256,
            "codebook_metadata": self.codec.to_metadata(),
            "model_config": self.config,
            "model_state": self.model.state_dict() if state is None else state,
        }
        if schema == "adgi-native-code-lm-best-v1":
            checkpoint.update({"best_epoch": 2, "best_validation": {"nll_per_code": 1.2}})
        else:
            checkpoint.update({"epoch": 2, "optimizer_state": {}})
        return checkpoint

    def test_validates_embedded_registry_release_identity(self):
        release = create_root_release("checkpoint-release-v1", self.codec)
        checkpoint = self._checkpoint()
        checkpoint["codebook_release_binding"] = checkpoint_release_binding(
            self.codec, release.to_manifest()
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "best.pt"
            torch.save(checkpoint, path)
            _, info = load_native_code_checkpoint(path, self.codec)
            self.assertEqual(
                info["codebook_release_binding"]["codebook_release_id"],
                "checkpoint-release-v1",
            )

            checkpoint["codebook_release_binding"]["manifest"]["release_id"] = "forged"
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "release identity"):
                load_native_code_checkpoint(path, self.codec)

    def test_loads_best_checkpoint_and_returns_eval_model(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "best.pt"
            torch.save(self._checkpoint(), path)
            model, info = load_native_code_checkpoint(path, self.codec)
            self.assertFalse(model.training)
            self.assertEqual(info["best_epoch"], 2)
            result = model.encode_texts(self.codec, ["bank"])
            self.assertEqual(tuple(result["hidden_states"].shape), (1, 3, 8))

    def test_loads_last_checkpoint_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "last.pt"
            torch.save(self._checkpoint("adgi-native-code-lm-checkpoint-v1"), path)
            _, info = load_native_code_checkpoint(path, self.codec)
            self.assertEqual(info["epoch"], 2)

    def test_rejects_codebook_digest_and_version_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "best.pt"
            torch.save(self._checkpoint(), path)
            other = FixedWidthNaturalLanguageCodec([
                InformationUnit("other", self.code + 1, language="en", kind="word"),
            ])
            with self.assertRaisesRegex(ValueError, "digest does not match"):
                load_native_code_checkpoint(path, other)
            version_two = FixedWidthNaturalLanguageCodec(self.codec.entries, version="2")
            with self.assertRaisesRegex(ValueError, "metadata/version"):
                load_native_code_checkpoint(path, version_two)

    def test_rejects_model_dictionary_identity_mismatch(self):
        state = {key: value.clone() if isinstance(value, torch.Tensor) else value
                 for key, value in self.model.state_dict().items()}
        state["encoder.code_embedding.dictionary_codes"][0] = self.code + 99
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "best.pt"
            torch.save(self._checkpoint(state=state), path)
            with self.assertRaisesRegex(ValueError, "dictionary-code identity"):
                load_native_code_checkpoint(path, self.codec)

    def test_rejects_unsupported_checkpoint_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.pt"
            torch.save(self._checkpoint("unknown-schema"), path)
            with self.assertRaisesRegex(ValueError, "unsupported"):
                load_native_code_checkpoint(path, self.codec)


if __name__ == "__main__":
    unittest.main()
