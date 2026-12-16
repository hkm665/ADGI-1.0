"""Validation tests for round-aware native checkpoint metadata."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from adgi.native_pretrain import _validate_parent_checkpoint_binding, _validate_round_context

from adgi.native_training import (
    CHECKPOINT_SCHEMA,
    NativeTrainingConfig,
    _validated_multi_round_metadata,
    load_native_checkpoint,
    save_native_checkpoint,
    train_native_transformer,
)
from adgi.native_data import TextDocument, build_text_dataloaders, load_text_documents, round_source_corpus_fingerprint
from adgi.cognitive_context import CognitiveContextItem
from adgi.multi_round_extraction import LEDGER_SCHEMA, ExtractionLedgerEntry, ledger_digest
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model


class MultiRoundTrainingMetadataTests(unittest.TestCase):
    def round_one(self):
        return {
            "schema": "adgi-mrke-round-v1",
            "round_id": "corpus-a-round-1",
            "round_index": 1,
            "round_objective": "extract atomic facts",
            "source_corpus_id": "corpus-a",
            "source_digest": "a" * 64,
            "round_policy_version": "mrke-default-v1",
            "strategy": "progressive",
        }

    def test_legacy_run_is_explicitly_round_unaware(self):
        self.assertEqual(_validated_multi_round_metadata(None), {"round_aware": False})

    def test_round_one_metadata_is_marked_round_aware(self):
        result = _validated_multi_round_metadata(self.round_one())
        self.assertTrue(result["round_aware"])
        self.assertEqual(result["round_index"], 1)

    def test_later_round_requires_parent_and_prior_ledger_reference(self):
        value = self.round_one()
        value.update({
            "round_id": "corpus-a-round-2",
            "round_index": 2,
        })
        with self.assertRaisesRegex(ValueError, "parent_round_id"):
            _validated_multi_round_metadata(value)
        value.update({
            "parent_round_id": "corpus-a-round-1",
            "prior_extractions_ref": "ledger://corpus-a/round-1",
            "prior_ledger_digest": "b" * 64,
            "parent_checkpoint_sha256": "c" * 64,
        })
        self.assertEqual(_validated_multi_round_metadata(value)["round_index"], 2)

    def test_rejects_missing_required_identity(self):
        value = self.round_one()
        del value["source_corpus_id"]
        with self.assertRaisesRegex(ValueError, "missing fields"):
            _validated_multi_round_metadata(value)

    def test_rejects_invalid_source_digest(self):
        value = self.round_one()
        value["source_digest"] = "not-a-digest"
        with self.assertRaisesRegex(ValueError, "source_digest"):
            _validated_multi_round_metadata(value)


    def test_child_round_requires_exact_parent_checkpoint_and_output_ledger(self):
        parent = self.round_one()
        ledger = "b" * 64
        parent_payload = {
            "schema": CHECKPOINT_SCHEMA,
            "training_state": {
                "multi_round": {**parent, "output_ledger_digest": ledger},
            },
        }
        child = {
            **self.round_one(),
            "round_id": "corpus-a-round-2",
            "round_index": 2,
            "parent_round_id": "corpus-a-round-1",
            "prior_extractions_ref": "ledger://corpus-a/round-1",
            "prior_ledger_digest": ledger,
            "parent_checkpoint_sha256": "c" * 64,
        }
        self.assertTrue(
            _validate_parent_checkpoint_binding(child, parent_payload, "c" * 64)
        )
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            _validate_parent_checkpoint_binding(child, parent_payload, "d" * 64)
        wrong_ledger_payload = {
            "schema": CHECKPOINT_SCHEMA,
            "training_state": {
                "multi_round": {**parent, "output_ledger_digest": "e" * 64},
            },
        }
        with self.assertRaisesRegex(ValueError, "output_ledger_digest"):
            _validate_parent_checkpoint_binding(child, wrong_ledger_payload, "c" * 64)

    def test_child_round_cannot_reuse_parent_ledger_from_another_corpus(self):
        parent = self.round_one()
        parent_payload = {
            "schema": CHECKPOINT_SCHEMA,
            "training_state": {
                "multi_round": {**parent, "output_ledger_digest": "b" * 64},
            },
        }
        child = {
            **self.round_one(),
            "round_id": "corpus-other-round-2",
            "round_index": 2,
            "source_corpus_id": "corpus-other",
            "parent_round_id": "corpus-a-round-1",
            "prior_extractions_ref": "ledger://corpus-a/round-1",
            "prior_ledger_digest": "b" * 64,
            "parent_checkpoint_sha256": "c" * 64,
        }
        with self.assertRaisesRegex(ValueError, "source_corpus_id"):
            _validate_parent_checkpoint_binding(child, parent_payload, "c" * 64)

    def test_same_round_resume_is_not_mistaken_for_parent_transition(self):
        child = {
            **self.round_one(),
            "round_id": "corpus-a-round-2",
            "round_index": 2,
            "parent_round_id": "corpus-a-round-1",
            "prior_extractions_ref": "ledger://corpus-a/round-1",
            "prior_ledger_digest": "b" * 64,
            "parent_checkpoint_sha256": "c" * 64,
        }
        same_round_payload = {
            "schema": CHECKPOINT_SCHEMA,
            "training_state": {"multi_round": {**child}},
        }
        self.assertFalse(
            _validate_parent_checkpoint_binding(child, same_round_payload, "f" * 64)
        )

    def test_round_context_requires_task_and_untrusted_evidence(self):
        document = TextDocument(
            document_id="doc-1", text="target text", source="fixture",
            source_corpus_id="corpus-a",
            context=(
                CognitiveContextItem("task", '{"round":{"round_id":"corpus-a-round-1","round_index":1,"round_objective":"extract atomic facts"}}', "manifest://r1", "candidate"),
                CognitiveContextItem("evidence", "source text", "source://doc-1", "untrusted"),
            ),
        )
        metadata = self.round_one()
        metadata["source_digest"] = round_source_corpus_fingerprint([document])
        metadata = _validated_multi_round_metadata(metadata)
        _validate_round_context([document], metadata)

    def test_round_context_rejects_missing_prior_ledger_on_later_round(self):
        value = self.round_one()
        value.update({
            "round_id": "corpus-a-round-2",
            "round_index": 2,
            "parent_round_id": "corpus-a-round-1",
            "prior_extractions_ref": "ledger://corpus-a/round-1",
            "prior_ledger_digest": "b" * 64,
            "parent_checkpoint_sha256": "c" * 64,
        })
        document = TextDocument(
            document_id="doc-2", text="target text", source="fixture",
            source_corpus_id="corpus-a",
            context=(
                CognitiveContextItem("task", '{"round":{"round_id":"corpus-a-round-2","round_index":2,"round_objective":"extract atomic facts"}}', "manifest://r2", "candidate"),
                CognitiveContextItem("evidence", "source text", "source://doc-2", "untrusted"),
            ),
        )
        value["source_digest"] = round_source_corpus_fingerprint([document])
        metadata = _validated_multi_round_metadata(value)
        with self.assertRaisesRegex(ValueError, "candidate prior-ledger"):
            _validate_round_context([document], metadata)

    def test_round_context_rejects_wrong_parent_checkpoint_pin_in_ledger_context(self):
        entry = ExtractionLedgerEntry(
            "fact-parent-pin", "FACT", "A prior fact", "CANDIDATE",
            ("source://prior",), "corpus-a-round-1", evidence_status="OBSERVED",
        ).to_dict()
        digest = ledger_digest([entry])
        task = json.dumps({
            "round": {
                "round_id": "corpus-a-round-2",
                "round_index": 2,
                "round_objective": "extract atomic facts",
            },
        })
        memory = json.dumps({
            "schema": LEDGER_SCHEMA,
            "parent_round_id": "corpus-a-round-1",
            "prior_ledger_digest": digest,
            "parent_checkpoint_sha256": "d" * 64,
            "entries": [entry],
        })
        document = TextDocument(
            document_id="doc-parent-pin", text="target", source="fixture",
            source_corpus_id="corpus-a",
            context=(
                CognitiveContextItem("task", task, "manifest://r2", "candidate"),
                CognitiveContextItem("evidence", "source", "source://current", "untrusted"),
                CognitiveContextItem("memory", memory, "ledger://corpus-a/round-1", "candidate"),
            ),
        )
        metadata = self.round_one()
        metadata.update({
            "round_id": "corpus-a-round-2",
            "round_index": 2,
            "parent_round_id": "corpus-a-round-1",
            "prior_extractions_ref": "ledger://corpus-a/round-1",
            "prior_ledger_digest": digest,
            "parent_checkpoint_sha256": "c" * 64,
        })
        metadata["source_digest"] = round_source_corpus_fingerprint([document])
        metadata = _validated_multi_round_metadata(metadata)
        with self.assertRaisesRegex(ValueError, "candidate prior-ledger"):
            _validate_round_context([document], metadata)

    def test_round_context_rejects_source_digest_mismatch(self):
        document = TextDocument(
            document_id="doc-source-tamper", text="changed target", source="fixture",
            source_corpus_id="corpus-a",
            context=(
                CognitiveContextItem("task", '{"round":{"round_id":"corpus-a-round-1","round_index":1,"round_objective":"extract atomic facts"}}', "manifest://r1", "candidate"),
                CognitiveContextItem("evidence", "changed source", "source://doc", "untrusted"),
            ),
        )
        metadata = self.round_one()
        metadata["source_digest"] = "a" * 64
        metadata = _validated_multi_round_metadata(metadata)
        with self.assertRaisesRegex(ValueError, "source_digest"):
            _validate_round_context([document], metadata)


    def test_round_context_recomputes_actual_prior_ledger_entries(self):
        entry = ExtractionLedgerEntry(
            "fact-1", "FACT", "Original proposition", "CANDIDATE",
            ("source://prior",), "corpus-a-round-1", evidence_status="OBSERVED",
        ).to_dict()
        actual_digest = ledger_digest([entry])
        tampered = {**entry, "proposition": "tampered proposition"}
        task = '{"round":{"round_id":"corpus-a-round-2","round_index":2,"round_objective":"extract atomic facts"}}'
        memory = json.dumps({
            "schema": LEDGER_SCHEMA,
            "parent_round_id": "corpus-a-round-1",
            "prior_ledger_digest": actual_digest,
            "parent_checkpoint_sha256": "c" * 64,
            "entries": [tampered],
        })
        document = TextDocument(
            document_id="doc-ledger-tamper", text="target text", source="fixture",
            source_corpus_id="corpus-a",
            context=(
                CognitiveContextItem("task", task, "manifest://r2", "candidate"),
                CognitiveContextItem("evidence", "source text", "source://current", "untrusted"),
                CognitiveContextItem("memory", memory, "ledger://corpus-a/round-1", "candidate"),
            ),
        )
        metadata = self.round_one()
        metadata.update({
            "round_id": "corpus-a-round-2",
            "round_index": 2,
            "parent_round_id": "corpus-a-round-1",
            "prior_extractions_ref": "ledger://corpus-a/round-1",
            "prior_ledger_digest": actual_digest,
            "parent_checkpoint_sha256": "c" * 64,
        })
        metadata["source_digest"] = round_source_corpus_fingerprint([document])
        metadata = _validated_multi_round_metadata(metadata)
        with self.assertRaisesRegex(ValueError, "candidate prior-ledger"):
            _validate_round_context([document], metadata)


    def test_round_aware_loader_model_checkpoint_resume_end_to_end(self):
        import torch

        entry = ExtractionLedgerEntry(
            "fact-1", "FACT", "A source-supported fact", "CANDIDATE",
            ("source://a",), "corpus-a-round-1", evidence_status="OBSERVED",
        ).to_dict()
        prior_digest = ledger_digest([entry])
        metadata = self.round_one()
        metadata.update({
            "round_id": "corpus-a-round-2",
            "round_index": 2,
            "parent_round_id": "corpus-a-round-1",
            "prior_extractions_ref": "ledger://corpus-a/round-1",
            "prior_ledger_digest": prior_digest,
            "parent_checkpoint_sha256": "c" * 64,
        })
        metadata = _validated_multi_round_metadata(metadata)
        task = json.dumps({
            "task":"multi_round_knowledge_extraction",
            "round":{
                "round_id":metadata["round_id"],
                "round_index":metadata["round_index"],
                "round_objective":metadata["round_objective"],
            },
        })
        context = [
            {"channel":"task","text":task,"source_ref":"manifest://round-2","trust":"candidate"},
            {"channel":"evidence","text":"Untrusted source evidence.","source_ref":"source://a","trust":"untrusted"},
            {"channel":"memory","text":json.dumps({
                "schema":LEDGER_SCHEMA,
                "parent_round_id":"corpus-a-round-1",
                "prior_ledger_digest":prior_digest,
                "parent_checkpoint_sha256":"c" * 64,
                "entries":[entry],
            }),"source_ref":"ledger://corpus-a/round-1","trust":"candidate"},
        ]
        records = [
            {"id":"a-1","source_group_id":"source-A","source_corpus_id":"corpus-a","text":"Extraction target A one.","context":context},
            {"id":"a-2","source_group_id":"source-A","source_corpus_id":"corpus-a","text":"Extraction target A two.","context":context},
            {"id":"b-1","source_group_id":"source-B","source_corpus_id":"corpus-a","text":"Extraction target B one.","context":context},
            {"id":"c-1","source_group_id":"source-C","source_corpus_id":"corpus-a","text":"Extraction target C one.","context":context},
        ]
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "round.jsonl"
            checkpoint = Path(directory) / "round.pt"
            data_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            source_documents = load_text_documents(data_path)
            metadata["source_digest"] = round_source_corpus_fingerprint(source_documents)
            metadata = _validated_multi_round_metadata(metadata)
            _validate_round_context(source_documents, metadata)
            train_loader, validation_loader, corpus_manifest = build_text_dataloaders(
                data_path, batch_size=2, max_seq_len=8,
                validation_fraction=0.34, seed=17,
                tokenizer=ByteTokenizer(), include_cognitive_context=True,
                max_context_tokens=256,
            )
            self.assertGreater(len(train_loader.dataset), 0)
            self.assertGreater(len(validation_loader.dataset), 0)
            batch = next(iter(train_loader))
            # The extraction result is the supervised target; context is prefix-only.
            self.assertEqual(batch["labels"].shape, batch["input_ids"].shape)
            # At least one target token must be supervised; padded positions must remain masked.
            self.assertTrue(torch.any(batch["labels"] != -100))
            self.assertTrue(torch.all(batch["labels"][~batch["attention_mask"].bool()] == -100))
            context_channels = set(batch["context_type_ids"][batch["context_attention_mask"].bool()].tolist())
            self.assertTrue({0, 2, 3}.issubset(context_channels))
            model_config = NativeTransformerConfig(
                vocab_size=ByteTokenizer().vocab_size, d_model=16,
                n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32,
                max_seq_len=264, dropout=0.0,
            )
            model = build_model(model_config)
            forward = model(**batch)
            self.assertTrue(torch.isfinite(forward["loss"]))
            train_native_transformer(
                model, [batch],
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=17),
                checkpoint_path=checkpoint,
                tokenizer_metadata={"corpus":corpus_manifest},
                multi_round_metadata=metadata,
            )
            resumed = build_model(model_config)
            result = train_native_transformer(
                resumed, [batch],
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=17),
                checkpoint_path=checkpoint, resume_from=checkpoint,
                tokenizer_metadata={"corpus":corpus_manifest},
                multi_round_metadata=metadata,
            )
            self.assertEqual(result["multi_round"]["round_id"], "corpus-a-round-2")
            with self.assertRaisesRegex(ValueError, "multi-round identity"):
                load_native_checkpoint(
                    checkpoint, build_model(model_config),
                    expected_multi_round_metadata=self.round_one(),
                )

    def test_schema_bearing_checkpoint_metadata_is_not_downgraded_to_legacy(self):
        config = NativeTransformerConfig(
            vocab_size=ByteTokenizer().vocab_size, d_model=16,
            n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32,
            max_seq_len=16, dropout=0.0,
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "malformed-round.pt"
            model = build_model(config)
            save_native_checkpoint(
                checkpoint, model,
                training_state={"multi_round": {"schema": "unrecognized-mrke-schema"}},
            )
            with self.assertRaisesRegex(ValueError, "schema is unsupported"):
                load_native_checkpoint(checkpoint, build_model(config))

    def test_explicit_cross_round_transition_pins_parent_checkpoint_and_ledger(self):
        import hashlib

        config = NativeTransformerConfig(
            vocab_size=ByteTokenizer().vocab_size, d_model=16,
            n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32,
            max_seq_len=16, dropout=0.0,
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "round-1.pt"
            parent_model = build_model(config)
            output_ledger_digest = "c" * 64
            parent_metadata = self.round_one()
            parent_metadata["output_ledger_digest"] = output_ledger_digest
            save_native_checkpoint(
                checkpoint, parent_model,
                # Persist the normalized round_aware marker; the loader rejects raw unnormalized round metadata.
                training_state={"multi_round": _validated_multi_round_metadata(parent_metadata)},
            )
            parent_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            child_metadata = self.round_one()
            child_metadata.update({
                "round_id": "corpus-a-round-2",
                "round_index": 2,
                "parent_round_id": "corpus-a-round-1",
                "prior_extractions_ref": "ledger://corpus-a/round-1",
                "prior_ledger_digest": output_ledger_digest,
                "parent_checkpoint_sha256": parent_sha,
            })
            restored = build_model(config)
            result = load_native_checkpoint(
                checkpoint, restored,
                expected_multi_round_metadata=child_metadata,
                allow_multi_round_transition=True,
            )
            self.assertEqual(result["training_state"]["multi_round"]["round_id"], "corpus-a-round-1")

            duplicate_round_id = dict(child_metadata)
            duplicate_round_id["round_id"] = "corpus-a-round-1"
            with self.assertRaisesRegex(ValueError, "child round_id must differ"):
                load_native_checkpoint(
                    checkpoint, build_model(config),
                    expected_multi_round_metadata=duplicate_round_id,
                    allow_multi_round_transition=True,
                )

            wrong_sha = dict(child_metadata)
            wrong_sha["parent_checkpoint_sha256"] = "d" * 64
            with self.assertRaisesRegex(ValueError, "parent checkpoint SHA-256"):
                load_native_checkpoint(
                    checkpoint, build_model(config),
                    expected_multi_round_metadata=wrong_sha,
                    allow_multi_round_transition=True,
                )

            wrong_ledger = dict(child_metadata)
            wrong_ledger["prior_ledger_digest"] = "e" * 64
            with self.assertRaisesRegex(ValueError, "parent output ledger"):
                load_native_checkpoint(
                    checkpoint, build_model(config),
                    expected_multi_round_metadata=wrong_ledger,
                    allow_multi_round_transition=True,
                )

            with self.assertRaisesRegex(ValueError, "multi-round identity"):
                load_native_checkpoint(
                    checkpoint, build_model(config),
                    expected_multi_round_metadata=child_metadata,
                    allow_multi_round_transition=False,
                )

    def test_rejects_boolean_round_index(self):
        value = self.round_one()
        value["round_index"] = True
        with self.assertRaisesRegex(ValueError, "round_index"):
            _validated_multi_round_metadata(value)


if __name__ == "__main__":
    unittest.main()
