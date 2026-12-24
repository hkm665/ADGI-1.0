import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    raise unittest.SkipTest("dialogue SFT checkpoint handoff requires PyTorch")

from adgi.native_dialogue_sft_checkpoint import (
    build_dialogue_sft_checkpoint_metadata,
    load_dialogue_sft_base_checkpoint,
)
from adgi.native_fingerprints import (
    build_base_fingerprint_manifest,
    validate_base_fingerprint_manifest,
)
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_training import (
    NativeTrainingConfig,
    load_native_checkpoint,
    save_native_checkpoint,
    train_native_transformer,
)
from adgi.native_transformer import NativeTransformerConfig, build_model


class DialogueSFTBaseCheckpointTests(unittest.TestCase):
    def _write_base(self, path, *, include_manifest=True, include_rights=True):
        tokenizer = ByteBPETokenizer([(101, 102)])
        config = NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=1,
            d_ff=32,
            max_seq_len=16,
            dropout=0.0,
        )
        model = build_model(config)
        corpus = {
            "schema": "adgi-text-corpus-manifest-v2",
            "corpus_fingerprint": "a" * 64,
            "document_count": 1,
            "provenance_complete": True,
        }
        if include_rights:
            full_rights_manifest = {
                "schema": "adgi-corpus-rights-approval-v1",
                "approval_status": "approved",
                "training_rights_approved": True,
                "approved_by": "test reviewer",
                "approval_ref": "test-rights-review-001",
                "approved_at": "2026-12-24T00:00:00Z",
                "jurisdictions": ["global"],
                "permitted_uses": ["model_training"],
                "corpus_fingerprint": "a" * 64,
                "document_approvals": [{
                    "document_id": "doc-1",
                    "approval_status": "approved",
                    "training_rights_approved": True,
                    "reviewer": "file reviewer",
                    "reviewed_at": "2026-12-24T00:00:00Z",
                    "evidence_reference": "RIGHTS-DOC-1",
                    "license_status": "cc0",
                    "license_ref": "https://example.test/license",
                    "content_sha256": "c" * 64,
                }],
            }
            canonical = json.dumps(
                full_rights_manifest, ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), allow_nan=False,
            )
            corpus["rights_approval"] = {
                "schema": full_rights_manifest["schema"],
                "approval_status": full_rights_manifest["approval_status"],
                "training_rights_approved": True,
                "approved_by": full_rights_manifest["approved_by"],
                "approval_ref": full_rights_manifest["approval_ref"],
                "approved_at": full_rights_manifest["approved_at"],
                "jurisdictions": full_rights_manifest["jurisdictions"],
                "permitted_uses": full_rights_manifest["permitted_uses"],
                "corpus_fingerprint": full_rights_manifest["corpus_fingerprint"],
                "document_approval_count": 1,
                "approval_manifest_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                "approval_manifest": full_rights_manifest,
            }
        metadata = {
            **tokenizer.to_metadata(),
            "corpus": corpus,
            "adgi_training_identity": {"data_manifest_sha256": "a" * 64},
        }
        manifest = build_base_fingerprint_manifest(
            config, model=model, tokenizer_metadata=metadata,
        )
        save_native_checkpoint(
            path,
            model,
            tokenizer_metadata=metadata,
            base_fingerprint_manifest=manifest if include_manifest else None,
        )
        return model, tokenizer, metadata, manifest

    def test_loads_exact_model_and_tokenizer_without_optimizer_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            source_model, source_tokenizer, metadata, manifest = self._write_base(path)
            loaded = load_dialogue_sft_base_checkpoint(path)
            self.assertEqual(loaded["initialization"], "base_checkpoint")
            self.assertEqual(loaded["config"], source_model.config)
            self.assertEqual(loaded["tokenizer"].to_metadata(), source_tokenizer.to_metadata())
            self.assertEqual(loaded["tokenizer_metadata"], metadata)
            self.assertEqual(loaded["base_fingerprint_manifest"], manifest)
            self.assertEqual(len(loaded["parent_checkpoint_sha256"]), 64)
            self.assertNotIn("optimizer", loaded)
            for name, value in source_model.state_dict().items():
                self.assertTrue(torch.equal(value, loaded["model"].state_dict()[name]))

    def test_sft_lineage_changes_do_not_change_frozen_base_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            source_model, _tokenizer, metadata, manifest = self._write_base(path)
            updated = build_dialogue_sft_checkpoint_metadata(
                metadata,
                train_jsonl_sha256="b" * 64,
                validation_jsonl_sha256="c" * 64,
                train_tree_ids_sha256="d" * 64,
                validation_tree_ids_sha256="e" * 64,
            )
            validate_base_fingerprint_manifest(
                manifest, source_model.config, model=source_model,
                tokenizer_metadata=updated,
            )
            self.assertEqual(updated["corpus"]["kind"], "dialogue_sft")
            self.assertEqual(updated["adgi_training_identity"]["base_corpus_rights_approval"], metadata["corpus"]["rights_approval"])
            self.assertEqual(updated["adgi_training_identity"]["base_corpus_fingerprint"], metadata["corpus"]["corpus_fingerprint"])
            self.assertEqual(updated["adgi_training_identity"]["base_corpus_rights_manifest"], metadata["corpus"]["rights_approval"]["approval_manifest"])


    def test_base_checkpoint_without_explicit_training_rights_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unapproved.pt"
            self._write_base(path, include_rights=False)
            with self.assertRaisesRegex(PermissionError, "lacks explicit training-rights approval"):
                load_dialogue_sft_base_checkpoint(path)


    def test_rights_manifest_digest_must_match_full_document_approvals(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tampered-rights.pt"
            self._write_base(path)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            rights = payload["tokenizer_metadata"]["corpus"]["rights_approval"]
            rights["approval_manifest"]["document_approvals"][0]["training_rights_approved"] = False
            torch.save(payload, path)
            with self.assertRaisesRegex(PermissionError, "digest does not match full manifest"):
                load_dialogue_sft_base_checkpoint(path)

    def test_rights_summary_without_full_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing-rights-detail.pt"
            self._write_base(path)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            del payload["tokenizer_metadata"]["corpus"]["rights_approval"]["approval_manifest"]
            torch.save(payload, path)
            with self.assertRaisesRegex(PermissionError, "lacks the full per-document"):
                load_dialogue_sft_base_checkpoint(path)

    def test_missing_frozen_fingerprint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            self._write_base(path, include_manifest=False)
            with self.assertRaisesRegex(ValueError, "missing the frozen base fingerprint"):
                load_dialogue_sft_base_checkpoint(path)


    def test_sft_training_updates_inherited_weights_and_preserves_base_lineage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_path = root / "base.pt"
            sft_path = root / "sft.pt"
            _source_model, _tokenizer, metadata, manifest = self._write_base(base_path)
            inherited = load_dialogue_sft_base_checkpoint(base_path)
            updated_metadata = build_dialogue_sft_checkpoint_metadata(
                metadata,
                train_jsonl_sha256="b" * 64,
                validation_jsonl_sha256="c" * 64,
                train_tree_ids_sha256="d" * 64,
                validation_tree_ids_sha256="e" * 64,
            )
            before = {
                name: value.detach().clone()
                for name, value in inherited["model"].state_dict().items()
            }
            batch = {
                "input_ids": torch.tensor([[1, 4, 5, 6], [1, 7, 8, 9]]),
                "labels": torch.tensor([[-100, 4, 5, 6], [-100, 7, 8, 9]]),
            }
            result = train_native_transformer(
                inherited["model"],
                [batch],
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=19),
                checkpoint_path=sft_path,
                tokenizer_metadata=updated_metadata,
                base_fingerprint_manifest=manifest,
                device="cpu",
            )
            self.assertEqual(result["global_step"], 1)
            self.assertTrue(any(
                not torch.equal(before[name], value)
                for name, value in inherited["model"].state_dict().items()
            ))
            restored = load_native_checkpoint(
                sft_path,
                inherited["model"],
                expected_base_fingerprint_manifest=manifest,
                expected_tokenizer_metadata=updated_metadata,
            )
            self.assertEqual(restored["base_fingerprint_manifest"], manifest)
            self.assertEqual(restored["tokenizer_metadata"], updated_metadata)
            next_round = load_dialogue_sft_base_checkpoint(sft_path)
            self.assertEqual(next_round["base_fingerprint_manifest"], manifest)
            self.assertEqual(
                next_round["tokenizer_metadata"]["adgi_training_identity"]["base_corpus_rights_approval"],
                metadata["corpus"]["rights_approval"],
            )
            self.assertEqual(
                next_round["tokenizer_metadata"]["adgi_training_identity"]["base_corpus_rights_manifest"],
                metadata["corpus"]["rights_approval"]["approval_manifest"],
            )

    def test_vocab_config_mismatch_is_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "bad-vocab.pt"
            _base_path = root / "valid-base.pt"
            _source_model, tokenizer, metadata, _manifest = self._write_base(_base_path)
            config = NativeTransformerConfig(
                vocab_size=tokenizer.vocab_size + 1,
                d_model=16, n_layers=1, n_heads=2, n_kv_heads=1,
                d_ff=32, max_seq_len=16, dropout=0.0,
            )
            model = build_model(config)
            manifest = build_base_fingerprint_manifest(
                config, model=model, tokenizer_metadata=metadata,
            )
            save_native_checkpoint(
                path, model, tokenizer_metadata=metadata,
                base_fingerprint_manifest=manifest,
            )
            with self.assertRaisesRegex(ValueError, "vocabulary does not match"):
                load_dialogue_sft_base_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
