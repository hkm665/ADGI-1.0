import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from adgi.native_data import (
    TextDocument,
    DeterministicEpochSampler,
    build_text_dataloaders,
    build_stateful_text_dataloaders,
    build_knowledge_candidate_dataloaders,
    collate_token_blocks,
    corpus_fingerprint,
    load_text_documents,
    split_text_documents,
)
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_training import NativeTrainingConfig, train_native_transformer


class NativeTextCorpusTests(unittest.TestCase):
    def test_stateful_loader_reuses_precomputed_document_split(self):
        documents = [
            TextDocument("a", "alpha language training sample", "a"),
            TextDocument("b", "beta language training sample", "b"),
            TextDocument("c", "gamma language training sample", "c"),
            TextDocument("d", "delta language training sample", "d"),
        ]
        train_docs, validation_docs = split_text_documents(documents, seed=17)
        with patch("adgi.native_data.split_text_documents", side_effect=AssertionError("split recomputed")):
            train_source, validation_loader, manifest = build_stateful_text_dataloaders(
                ".",
                batch_size=2,
                max_seq_len=8,
                seed=17,
                tokenizer=ByteTokenizer(),
                documents=documents,
                document_split=(train_docs, validation_docs),
            )
        self.assertEqual(manifest["document_count"], 4)
        self.assertEqual(
            manifest["train_document_count"] + manifest["validation_document_count"],
            4,
        )
        self.assertIsNotNone(validation_loader)
        restored_source = train_source.clone_for_restore()
        self.assertIsNot(restored_source, train_source)

    def test_rights_approval_requires_explicit_scope_and_exact_corpus_fingerprint(self):
        from adgi.native_pretrain import _load_approved_corpus_manifest

        documents = [
            TextDocument("a", "source A", "a.jsonl", license_status="cc_by_nc", license_ref="license-a"),
            TextDocument("b", "source B", "b.jsonl", license_status="cc_by", license_ref="license-b"),
        ]
        approval = {
            "schema": "adgi-corpus-rights-approval-v1",
            "approval_status": "approved",
            "training_rights_approved": True,
            "approved_by": "independent-reviewer",
            "approval_ref": "review-ticket-42",
            "approved_at": "2026-12-23T12:00:00Z",
            "jurisdictions": ["EU", "US"],
            "permitted_uses": ["model_training"],
            "corpus_fingerprint": corpus_fingerprint(documents),
            "document_approvals": [
                {
                    "document_id": document.document_id,
                    "approval_status": "approved",
                    "training_rights_approved": True,
                    "reviewer": "independent-reviewer",
                    "reviewed_at": "2026-12-23T12:00:00Z",
                    "evidence_reference": f"review-ticket-42/{document.document_id}",
                    "license_status": document.license_status,
                    "license_ref": document.license_ref,
                    "content_sha256": hashlib.sha256(document.text.encode("utf-8")).hexdigest(),
                }
                for document in documents
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rights.json"
            path.write_text(json.dumps(approval), encoding="utf-8")
            result = _load_approved_corpus_manifest(path, documents)
            self.assertTrue(result["training_rights_approved"])
            self.assertEqual(result["corpus_fingerprint"], corpus_fingerprint(documents))
            self.assertEqual(result["jurisdictions"], ["EU", "US"])
            self.assertEqual(result["document_approval_count"], 2)
            self.assertEqual(len(result["approval_manifest_sha256"]), 64)

            altered = dict(approval, corpus_fingerprint="0" * 64)
            path.write_text(json.dumps(altered), encoding="utf-8")
            with self.assertRaisesRegex(PermissionError, "fingerprint"):
                _load_approved_corpus_manifest(path, documents)

    def test_rights_approval_rejects_license_label_without_training_scope(self):
        from adgi.native_pretrain import _load_approved_corpus_manifest

        documents = [TextDocument("a", "source A", "a", license_status="cc_by", license_ref="license-a")]
        approval = {
            "schema": "adgi-corpus-rights-approval-v1",
            "approval_status": "approved",
            "training_rights_approved": True,
            "approved_by": "reviewer",
            "approval_ref": "review-1",
            "approved_at": "2026-12-23T12:00:00Z",
            "jurisdictions": ["EU"],
            "permitted_uses": ["redistribution"],
            "corpus_fingerprint": corpus_fingerprint(documents),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rights.json"
            path.write_text(json.dumps(approval), encoding="utf-8")
            with self.assertRaisesRegex(PermissionError, "model_training"):
                _load_approved_corpus_manifest(path, documents)

    def write_jsonl(self, path, rows):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_epoch_sampler_reconstructs_order_from_seed_and_epoch(self):
        sampler = DeterministicEpochSampler(list(range(32)), seed=91)
        epoch_zero = list(iter(sampler))
        self.assertEqual(epoch_zero, list(iter(sampler)))
        sampler.set_epoch(1)
        epoch_one = list(iter(sampler))
        self.assertNotEqual(epoch_zero, epoch_one)
        restored = DeterministicEpochSampler(list(range(32)), seed=91)
        restored.load_state_dict(sampler.state_dict())
        self.assertEqual(epoch_one, list(iter(restored)))
        with self.assertRaisesRegex(ValueError, "seed"):
            DeterministicEpochSampler(list(range(32)), seed=92).load_state_dict(
                sampler.state_dict()
            )

    def test_jsonl_ingestion_and_fingerprint_are_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [{"id": f"d{i}", "text": f"中文样本 {i}"} for i in range(4)]
            self.write_jsonl(path, rows)
            docs = load_text_documents(path)
            self.assertEqual(len(docs), 4)
            self.assertEqual(corpus_fingerprint(docs), corpus_fingerprint(list(reversed(docs))))


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_training_checkpoint_resume_reproduces_uninterrupted_epoch_order(self):
        import copy

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume-corpus.jsonl"
            rows = [{"id": f"resume-{i}", "text": f"ADGI resume sample {i}"} for i in range(12)]
            self.write_jsonl(path, rows)

            def loaders():
                return build_text_dataloaders(
                    path, batch_size=2, max_seq_len=12, seed=29,
                    validation_fraction=0.25,
                )

            config = NativeTransformerConfig(
                vocab_size=260, d_model=16, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=32, max_seq_len=12, dropout=0.0,
            )
            torch.manual_seed(404)
            full_model = build_model(config)
            split_model = build_model(config)
            split_model.load_state_dict(copy.deepcopy(full_model.state_dict()))

            full_train, full_validation, _ = loaders()
            train_native_transformer(
                full_model, full_train,
                config=NativeTrainingConfig(epochs=2, learning_rate=1e-3, seed=7),
                validation_batches=full_validation,
            )

            checkpoint = Path(directory) / "sampler-resume.pt"
            first_train, first_validation, _ = loaders()
            train_native_transformer(
                split_model, first_train,
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=7),
                validation_batches=first_validation,
                checkpoint_path=checkpoint,
            )

            resumed_model = build_model(config)
            resumed_train, resumed_validation, _ = loaders()
            train_native_transformer(
                resumed_model, resumed_train,
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=7),
                validation_batches=resumed_validation,
                checkpoint_path=checkpoint,
                resume_from=checkpoint,
            )
            for name, expected in full_model.state_dict().items():
                self.assertTrue(
                    torch.equal(expected, resumed_model.state_dict()[name]),
                    msg=f"resumed parameter differs from uninterrupted run: {name}",
                )

            wrong_train, wrong_validation, _ = build_text_dataloaders(
                path, batch_size=2, max_seq_len=12, seed=30,
                validation_fraction=0.25,
            )
            guarded_model = build_model(config)
            guarded_state = copy.deepcopy(guarded_model.state_dict())
            guarded_optimizer = torch.optim.AdamW(guarded_model.parameters(), lr=0.25)
            with self.assertRaisesRegex(ValueError, "sampler seed"):
                train_native_transformer(
                    guarded_model, wrong_train,
                    config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=7),
                    validation_batches=wrong_validation,
                    optimizer=guarded_optimizer,
                    resume_from=checkpoint,
                )
            for name, expected in guarded_state.items():
                self.assertTrue(torch.equal(expected, guarded_model.state_dict()[name]))
            self.assertEqual(guarded_optimizer.param_groups[0]["lr"], 0.25)
            self.assertEqual(guarded_optimizer.state, {})


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_stateful_loader_resume_matches_uninterrupted_alpha89_sampler_order(self):
        import copy

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stateful-resume.jsonl"
            self.write_jsonl(path, [
                {"id": f"stateful-{i}", "text": f"ADGI stateful training example {i}"}
                for i in range(16)
            ])
            config = NativeTransformerConfig(
                vocab_size=260, d_model=16, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=32, max_seq_len=12, dropout=0.0,
            )
            def source():
                return build_stateful_text_dataloaders(
                    path, batch_size=2, max_seq_len=12, seed=29,
                    validation_fraction=0.25,
                )

            torch.manual_seed(404)
            full_model = build_model(config)
            split_model = build_model(config)
            split_model.load_state_dict(copy.deepcopy(full_model.state_dict()))

            full_source, full_validation, _ = source()
            full_result = train_native_transformer(
                full_model, None,
                train_batch_factory=lambda provider: provider.iter_batches(),
                data_stateful=full_source,
                require_data_source_state=True,
                require_data_source_preflight=True,
                config=NativeTrainingConfig(epochs=2, learning_rate=1e-3, seed=7),
                validation_batches=full_validation,
            )
            self.assertEqual(full_result["completed_epochs"], 2)

            checkpoint = Path(directory) / "stateful-checkpoint.pt"
            first_source, first_validation, _ = source()
            train_native_transformer(
                split_model, None,
                train_batch_factory=lambda provider: provider.iter_batches(),
                data_stateful=first_source,
                require_data_source_state=True,
                require_data_source_preflight=True,
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=7),
                validation_batches=first_validation,
                checkpoint_path=checkpoint,
            )

            resumed_model = build_model(config)
            resumed_source, resumed_validation, _ = source()
            resumed_result = train_native_transformer(
                resumed_model, None,
                train_batch_factory=lambda provider: provider.iter_batches(),
                data_stateful=resumed_source,
                require_data_source_state=True,
                require_data_source_preflight=True,
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=7),
                validation_batches=resumed_validation,
                checkpoint_path=checkpoint,
                resume_from=checkpoint,
            )
            self.assertTrue(resumed_result["data_source_state_restored"])
            self.assertTrue(resumed_result["data_source_preflight_performed"])
            self.assertEqual(resumed_source.epoch, 2)
            for name, expected in full_model.state_dict().items():
                self.assertTrue(
                    torch.equal(expected, resumed_model.state_dict()[name]),
                    msg=f"stateful resume diverged from uninterrupted run: {name}",
                )

    def test_jsonl_ingestion_preserves_leading_trailing_whitespace(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "whitespace.jsonl"
            original = "  第一行\\n第二行  "
            self.write_jsonl(path, [{"id": "exact", "text": original}])
            docs = load_text_documents(path)
            self.assertEqual(docs[0].text, original)

    def test_corpus_fingerprint_includes_source_provenance(self):
        first = [TextDocument("doc", "same text", "source-a")]
        second = [TextDocument("doc", "same text", "source-b")]
        self.assertNotEqual(corpus_fingerprint(first), corpus_fingerprint(second))

    def test_corpus_fingerprint_includes_source_corpus_identity(self):
        first = [TextDocument(
            "doc", "same text", "source",
            source_corpus_id="corpus-a",
        )]
        second = [TextDocument(
            "doc", "same text", "source",
            source_corpus_id="corpus-b",
        )]
        self.assertNotEqual(corpus_fingerprint(first), corpus_fingerprint(second))

    def test_pretraining_can_fail_closed_without_license_evidence(self):
        from adgi.native_pretrain import main as pretrain_main

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unlicensed.jsonl"
            self.write_jsonl(path, [
                {"id": "doc-a", "text": "first source"},
                {"id": "doc-b", "text": "second source"},
            ])
            with self.assertRaisesRegex(PermissionError, "missing license evidence"):
                pretrain_main([
                    "--data", str(path), "--output", str(Path(directory) / "out.pt"),
                    "--require-provenance",
                ])

    def test_jsonl_ingestion_preserves_provenance_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "provenance.jsonl"
            row = {
                "id": "licensed-doc",
                "text": "Licensed source text.",
                "acquisition_ref": "https://example.test/dataset/1",
                "license_status": "cc_by",
                "license_ref": "https://creativecommons.org/licenses/by/4.0/",
                "collected_at": "2026-12-17T10:00:00Z",
                "language": "en",
                "domain": "software",
                "quality_score": 0.93,
                "split_family_id": "source-family-1",
            }
            self.write_jsonl(path, [row])
            doc = load_text_documents(path)[0]
            self.assertEqual(doc.license_status, "cc_by")
            self.assertEqual(doc.license_ref, row["license_ref"])
            self.assertEqual(doc.acquisition_ref, row["acquisition_ref"])
            self.assertEqual(doc.collected_at, row["collected_at"])
            self.assertEqual(doc.language, "en")
            self.assertEqual(doc.domain, "software")
            self.assertEqual(doc.quality_score, 0.93)
            self.assertEqual(doc.split_family_id, "source-family-1")

    def test_jsonl_rejects_invalid_quality_score_and_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad-metadata.jsonl"
            self.write_jsonl(path, [{"id": "bad-score", "text": "text", "quality_score": 1.5}])
            with self.assertRaisesRegex(ValueError, "quality_score"):
                load_text_documents(path)
            self.write_jsonl(path, [{"id": "bad-time", "text": "text", "collected_at": "yesterday"}])
            with self.assertRaisesRegex(ValueError, "ISO-8601"):
                load_text_documents(path)
            self.write_jsonl(path, [{"id": "bad-license", "text": "text", "license_status": "not-a-license-class"}])
            with self.assertRaisesRegex(ValueError, "license_status"):
                load_text_documents(path)

    def test_unicode_canonical_equivalents_are_grouped_before_split(self):
        composed = ("Café transaction integrity and distributed recovery semantics. " * 3)
        decomposed = composed.replace("é", "e\u0301")
        docs = [
            TextDocument("unicode-a", composed, "source-a"),
            TextDocument("unicode-b", decomposed, "source-b"),
            TextDocument("independent-c", "A different long document about astronomy and telescopes. " * 2, "source-c"),
            TextDocument("independent-d", "Another unrelated document about database indexing. " * 2, "source-d"),
        ]
        train, validation = split_text_documents(
            docs, seed=43, validation_fraction=0.25,
        )
        train_ids = {doc.document_id for doc in train}
        validation_ids = {doc.document_id for doc in validation}
        self.assertTrue(
            ({"unicode-a", "unicode-b"} <= train_ids)
            or ({"unicode-a", "unicode-b"} <= validation_ids)
        )
        self.assertFalse(train_ids & validation_ids)

    def test_near_duplicate_documents_never_cross_partitions(self):
        base = ("The distributed transaction coordinator must preserve atomicity "
                "across service boundaries while handling retries and partial failure. " * 4)
        near = base.replace("coordinator", "controller", 1)
        docs = [
            TextDocument("near-a", base, "source-a"),
            TextDocument("near-b", near, "source-b"),
            TextDocument("independent-c", "A completely unrelated short note.", "source-c"),
            TextDocument("independent-d", "Another distinct document about astronomy.", "source-d"),
        ]
        train, validation = split_text_documents(
            docs, seed=29, validation_fraction=0.25, near_duplicate_threshold=0.90,
        )
        train_ids = {doc.document_id for doc in train}
        validation_ids = {doc.document_id for doc in validation}
        self.assertTrue(
            ({"near-a", "near-b"} <= train_ids)
            or ({"near-a", "near-b"} <= validation_ids)
        )
        self.assertFalse(train_ids & validation_ids)

    def test_shared_boilerplate_does_not_merge_independent_training_documents(self):
        boilerplate = (
            "Independent ADGI training record {index}. "
            "This fixture represents a separate source document for split validation. "
        )
        topics = [
            "Astronomy observations compare stellar spectra, orbital periods, and telescope calibration.",
            "Database indexing evaluates query plans, transaction isolation, and recovery checkpoints.",
            "Network routing studies packet loss, congestion windows, and redundant path selection.",
            "Compiler analysis examines type inference, control flow, and optimization boundaries.",
            "Distributed storage checks replica consistency, quorum reads, and partition recovery.",
            "Robotics planning combines sensor calibration, obstacle maps, and actuator constraints.",
            "Numerical analysis compares matrix conditioning, iterative solvers, and error bounds.",
            "Operating systems coordinate process scheduling, virtual memory, and device interrupts.",
            "Security engineering reviews authentication protocols, key rotation, and audit evidence.",
            "Data engineering validates schema evolution, columnar layouts, and incremental ingestion.",
        ]
        docs = [
            TextDocument(
                f"template-{index}",
                boilerplate.format(index=index) + topic,
                f"source-{index}",
            )
            for index, topic in enumerate(topics)
        ]
        train, validation = split_text_documents(
            docs, seed=29, validation_fraction=0.2,
        )
        self.assertTrue(train)
        self.assertTrue(validation)
        self.assertEqual(len(train) + len(validation), len(docs))
        self.assertFalse({doc.document_id for doc in train} & {
            doc.document_id for doc in validation
        })

    def test_exact_duplicate_heavy_corpus_uses_one_near_duplicate_representative(self):
        repeated = "This exact document is intentionally repeated across source records. " * 3
        docs = [TextDocument(f"copy-{i}", repeated, f"source-{i}") for i in range(260)]
        docs.extend([
            TextDocument("independent-a", "An independent source with different content.", "a"),
            TextDocument("independent-b", "A second independent source on another topic.", "b"),
        ])
        train, validation = split_text_documents(docs, seed=41, validation_fraction=0.25)
        train_ids = {doc.document_id for doc in train}
        validation_ids = {doc.document_id for doc in validation}
        copies = {f"copy-{i}" for i in range(260)}
        self.assertTrue(copies <= train_ids or copies <= validation_ids)
        self.assertFalse(train_ids & validation_ids)

    def test_near_duplicate_index_fails_closed_on_pathological_common_shingle(self):
        common = "shared boilerplate " * 8
        docs = [
            TextDocument(f"doc-{i}", common + f" unique tail {i} " + ("x" * 100), f"src-{i}")
            for i in range(260)
        ]
        with self.assertRaisesRegex(ValueError, "overly common character shingle"):
            split_text_documents(docs)

    def test_near_duplicate_threshold_is_validated(self):
        docs = [
            TextDocument("a", "a" * 100, "a"),
            TextDocument("b", "b" * 100, "b"),
        ]
        with self.assertRaisesRegex(ValueError, "near_duplicate_threshold"):
            split_text_documents(docs, near_duplicate_threshold=1.5)

    def test_source_family_groups_never_cross_train_validation(self):
        docs = [
            TextDocument("a1", "related source one", "src-a", split_family_id="family-a"),
            TextDocument("a2", "related source two", "src-a", split_family_id="family-a"),
            TextDocument("b1", "independent source b", "src-b", split_family_id="family-b"),
            TextDocument("c1", "independent source c", "src-c", split_family_id="family-c"),
        ]
        train, validation = split_text_documents(docs, seed=29, validation_fraction=0.25)
        train_ids = {doc.document_id for doc in train}
        validation_ids = {doc.document_id for doc in validation}
        self.assertFalse(train_ids & validation_ids)
        self.assertTrue(({"a1", "a2"} <= train_ids) or ({"a1", "a2"} <= validation_ids))

    def test_corpus_fingerprint_includes_license_and_family_metadata(self):
        first = [TextDocument("doc", "same text", "source", license_status="cc_by", license_ref="license-a", split_family_id="family-a")]
        second = [TextDocument("doc", "same text", "source", license_status="cc_by", license_ref="license-b", split_family_id="family-a")]
        self.assertNotEqual(corpus_fingerprint(first), corpus_fingerprint(second))

    def test_document_split_is_deterministic_and_disjoint(self):
        docs = [TextDocument(f"d{i}", f"text {i}", "fixture") for i in range(10)]
        train_a, validation_a = split_text_documents(docs, seed=31)
        train_b, validation_b = split_text_documents(docs, seed=31)
        self.assertEqual([x.document_id for x in train_a], [x.document_id for x in train_b])
        self.assertEqual([x.document_id for x in validation_a], [x.document_id for x in validation_b])
        self.assertFalse({x.document_id for x in train_a} & {x.document_id for x in validation_a})
        self.assertEqual(len(train_a) + len(validation_a), len(docs))

    def test_normalized_duplicate_documents_never_cross_partitions(self):
        docs = [
            TextDocument("duplicate-a", "Repeated   Chinese sample", "fixture"),
            TextDocument("duplicate-b", " repeated Chinese sample ", "fixture"),
            TextDocument("unique-c", "different sample c", "fixture"),
            TextDocument("unique-d", "different sample d", "fixture"),
            TextDocument("unique-e", "different sample e", "fixture"),
        ]
        train, validation = split_text_documents(docs, seed=19)
        train_ids = {doc.document_id for doc in train}
        validation_ids = {doc.document_id for doc in validation}
        self.assertTrue(
            ("duplicate-a" in train_ids and "duplicate-b" in train_ids)
            or ("duplicate-a" in validation_ids and "duplicate-b" in validation_ids)
        )
        self.assertFalse(train_ids & validation_ids)

    def test_single_unique_content_group_cannot_be_split(self):
        docs = [
            TextDocument("copy-a", "same text", "fixture"),
            TextDocument("copy-b", " SAME   TEXT ", "fixture"),
        ]
        with self.assertRaisesRegex(ValueError, "unique content groups"):
            split_text_documents(docs)

    def test_malformed_jsonl_and_duplicate_ids_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text('{"id":"a","text":"ok"}\n{bad json}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid JSONL"):
                load_text_documents(path)
            self.write_jsonl(path, [{"id": "same", "text": "a"}, {"id": "same", "text": "b"}])
            with self.assertRaisesRegex(ValueError, "unique"):
                load_text_documents(path)

    def test_single_document_cannot_be_split(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            split_text_documents([TextDocument("only", "one", "fixture")])

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_collation_masks_padding_from_loss_and_attention(self):
        batch = collate_token_blocks([
            torch.tensor([1, 8, 9, 2]),
            torch.tensor([1, 7, 2]),
        ])
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 4))
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 1], [1, 1, 1, 0]])
        self.assertEqual(batch["labels"][1, 3].item(), -100)

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_data_loaders_feed_native_training_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [
                {"id": f"doc-{i}", "text": ("ADGI 理解语言并进行推理。" * 4) + str(i)}
                for i in range(8)
            ]
            self.write_jsonl(path, rows)
            train_loader, validation_loader, manifest = build_text_dataloaders(
                path, batch_size=2, max_seq_len=16, seed=9
            )
            self.assertEqual(manifest["document_count"], 8)
            self.assertGreater(manifest["train_block_count"], 0)
            self.assertFalse(manifest["provenance_complete"])
            self.assertEqual(len(manifest["missing_license_evidence_document_ids"]), 8)
            self.assertEqual(len(manifest["document_provenance"]), 8)
            model = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
            ))
            result = train_native_transformer(
                model, train_loader,
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=9),
                validation_batches=validation_loader,
            )
            self.assertGreater(result["global_step"], 0)
            self.assertTrue(result["history"][0]["validation"]["loss"] > 0)


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_bpe_tokenizer_is_used_consistently_by_pretraining_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            rows = [
                {"id": f"doc-{i}", "text": ("ADGI 理解语言并进行推理。" * 5) + str(i)}
                for i in range(8)
            ]
            self.write_jsonl(path, rows)
            tokenizer = ByteBPETokenizer.train(
                [row["text"] for row in rows[:6]],
                vocab_size=300,
            )
            train_loader, validation_loader, manifest = build_text_dataloaders(
                path, batch_size=2, max_seq_len=32, seed=9, tokenizer=tokenizer
            )
            self.assertEqual(manifest["tokenizer"], ByteBPETokenizer.tokenizer_id)
            self.assertEqual(manifest["vocab_size"], tokenizer.vocab_size)
            model = build_model(NativeTransformerConfig(
                vocab_size=tokenizer.vocab_size, d_model=32, n_layers=1,
                n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=32,
            ))
            result = train_native_transformer(
                model, train_loader,
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=9),
                validation_batches=validation_loader,
            )
            self.assertGreater(result["global_step"], 0)
            self.assertGreater(result["history"][0]["validation"]["loss"], 0)


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_reviewed_knowledge_atoms_feed_native_training_with_sealed_split(self):
        from adgi.knowledge_assimilation import KnowledgeAtom
        from adgi.native_training import evaluate_native_transformer
        atoms = []
        for i in range(10):
            atoms.append(KnowledgeAtom(
                atom_id=f"knowledge-{i}",
                content=f"Reusable semantic principle {i}: language concepts compose into structured meaning.",
                knowledge_kind="semantic_foundation",
                source_ref=f"reviewed-source:{i}",
                confidence=0.99,
                verification_status="verified",
                domain="language",
                generalizability=0.95,
                update_frequency="low",
                privacy_class="public",
                human_reviewed=True,
                split_family_id="family-shared" if i in (0, 1) else f"family-{i}",
                license_status="cc_by",
                license_ref=f"license-record:{i}",
            ))
        with self.assertRaises(PermissionError):
            build_knowledge_candidate_dataloaders(
                atoms, batch_size=2, max_seq_len=48
            )
        train, validation, sealed_test, manifest = build_knowledge_candidate_dataloaders(
            atoms, batch_size=2, max_seq_len=48, authorize_training=True, seed=41
        )
        self.assertEqual(manifest["atom_count"], 10)
        self.assertFalse(set(manifest["train_atom_ids"]) & set(manifest["validation_atom_ids"]))
        self.assertFalse(set(manifest["train_atom_ids"]) & set(manifest["sealed_test_atom_ids"]))
        self.assertFalse(set(manifest["validation_atom_ids"]) & set(manifest["sealed_test_atom_ids"]))
        locations = {
            name: set(manifest[f"{name}_atom_ids"])
            for name in ("train", "validation", "sealed_test")
        }
        family_locations = [name for name, ids in locations.items()
                            if {"knowledge-0", "knowledge-1"} <= ids]
        self.assertEqual(len(family_locations), 1)
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=48, dropout=0.0,
        ))
        result = train_native_transformer(
            model, train,
            config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=41),
            validation_batches=validation,
        )
        sealed = evaluate_native_transformer(model, sealed_test)
        self.assertGreater(result["global_step"], 0)
        self.assertGreater(result["history"][0]["validation"]["loss"], 0)
        self.assertGreater(sealed["loss"], 0)
        self.assertFalse(manifest["weights_updated"])

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_six_channel_context_is_loaded_batched_and_trained(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "context.jsonl"
            rows = []
            channels = ["task", "constraint", "memory", "evidence", "expert_result", "review"]
            for i in range(8):
                rows.append({
                    "id": f"ctx-{i}",
                    "text": ("ADGI 通过证据和约束完成任务。" * 3) + str(i),
                    "context": [
                        {"channel": channel, "text": f"{channel} 内容 {i}",
                         "source_ref": f"source:{channel}:{i}",
                         "trust": "verified" if channel == "evidence" else "candidate"}
                        for channel in channels[:(i % 6) + 1]
                    ],
                })
            self.write_jsonl(path, rows)
            train_loader, validation_loader, manifest = build_text_dataloaders(
                path, batch_size=2, max_seq_len=24, seed=13,
                include_cognitive_context=True, max_context_tokens=96,
            )
            self.assertTrue(manifest["cognitive_context_enabled"])
            self.assertEqual(set(manifest["context_channels"]), set(channels))
            batch = next(iter(train_loader))
            self.assertIn("context_attention_mask", batch)
            self.assertTrue(torch.all(batch["context_attention_mask"].sum(dim=1) > 0).item())
            model = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=120, dropout=0.0,
            ))
            result = train_native_transformer(
                model, train_loader,
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=13),
                validation_batches=validation_loader,
            )
            self.assertGreater(result["global_step"], 0)
            self.assertGreater(result["history"][0]["validation"]["loss"], 0)

    def test_context_changes_corpus_fingerprint(self):
        plain = [TextDocument("doc", "same text", "fixture")]
        contextual = [TextDocument("doc", "same text", "fixture", (
            __import__("adgi.cognitive_context", fromlist=["CognitiveContextItem"]).CognitiveContextItem(
                "memory", "prior fact", "memory:1", "candidate"
            ),
        ))]
        self.assertNotEqual(corpus_fingerprint(plain), corpus_fingerprint(contextual))


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_context_batch_uses_context_collator_for_validation_and_masks_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mixed-context.jsonl"
            rows = [
                {"id": f"doc-{i}", "text": ("语言模型学习上下文。" * 5) + str(i),
                 "context": [{"channel": "task", "text": "任务" + ("扩展" * i),
                              "source_ref": f"task:{i}"}]}
                for i in range(10)
            ]
            self.write_jsonl(path, rows)
            train_loader, validation_loader, _ = build_text_dataloaders(
                path, batch_size=10, max_seq_len=24, seed=3,
                validation_fraction=0.3, include_cognitive_context=True,
                max_context_tokens=128,
            )
            for loader in (train_loader, validation_loader):
                batch = next(iter(loader))
                self.assertIn("context_attention_mask", batch)
                self.assertTrue(torch.any(batch["context_attention_mask"] == 0).item())
                model = build_model(NativeTransformerConfig(
                    vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                    n_kv_heads=2, d_ff=64, max_seq_len=152, dropout=0.0,
                ))
                result = model(**batch)
                self.assertTrue(torch.isfinite(result["loss"]).item())


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_masked_context_padding_cannot_change_text_logits(self):
        torch.manual_seed(7)
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.0,
        ))
        model.eval()
        text = torch.tensor([[1, 21, 22, 2]])
        context = torch.tensor([[1, 31, 0]])
        types = torch.tensor([[0, 3, 0]])
        mask = torch.tensor([[1, 1, 0]])
        changed_padding = torch.tensor([[1, 31, 177]])
        with torch.no_grad():
            first = model(text, context_input_ids=context, context_type_ids=types,
                          context_attention_mask=mask)["logits"]
            second = model(text, context_input_ids=changed_padding, context_type_ids=types,
                           context_attention_mask=mask)["logits"]
        self.assertTrue(torch.allclose(first[:, 3:, :], second[:, 3:, :], atol=1e-6, rtol=1e-6))


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_packed_loader_preserves_segment_boundaries_and_exact_target_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "short-docs.jsonl"
            rows = [{"id": f"p{i}", "text": f"文{i}"} for i in range(11)] + [
                {"id": "long-packed", "text": "跨窗口长文档内容" * 12},
            ]
            self.write_jsonl(path, rows)
            train_loader, validation_loader, manifest = build_text_dataloaders(
                path, batch_size=3, max_seq_len=16, seed=37,
                validation_fraction=0.25, packing=True,
            )
            self.assertTrue(manifest["packing_enabled"])
            self.assertEqual(manifest["packing_attention_contract"], "segment_isolated_causal_v1")
            plain_train_loader, _, _ = build_text_dataloaders(
                path, batch_size=3, max_seq_len=16, seed=37,
                validation_fraction=0.25, packing=False,
            )
            self.assertLess(len(train_loader.dataset), len(plain_train_loader.dataset))
            docs = load_text_documents(path)
            train_docs, _ = split_text_documents(
                docs, validation_fraction=0.25, seed=37
            )
            expected_targets = sum(len(ByteTokenizer().encode(doc.text, add_bos=True, add_eos=True)) - 1
                                   for doc in train_docs)
            observed_targets = 0
            packed_samples = 0
            for batch in train_loader:
                self.assertEqual(set(batch), {
                    "input_ids", "labels", "attention_mask", "segment_ids", "position_ids"
                })
                observed_targets += int((batch["labels"][:, 1:] != -100).sum().item())
                for row in range(batch["input_ids"].shape[0]):
                    segments = batch["segment_ids"][row]
                    positions = batch["position_ids"][row]
                    labels = batch["labels"][row]
                    valid = batch["attention_mask"][row].bool()
                    active_ids = segments[valid]
                    unique_ids = torch.unique_consecutive(active_ids)
                    for segment_id in unique_ids.tolist():
                        indices = torch.nonzero((segments == segment_id) & valid).flatten()
                        self.assertEqual(int(positions[indices[0]].item()), 0)
                        self.assertEqual(labels[indices[0]].item(), -100)
                        self.assertEqual(
                            positions[indices].tolist(),
                            list(range(int(indices.numel()))),
                        )
                    packed_samples += 1
            self.assertEqual(observed_targets, expected_targets)
            self.assertGreater(packed_samples, 0)
            self.assertGreater(len(validation_loader), 0)

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_segment_attention_prevents_cross_document_information_leakage(self):
        torch.manual_seed(101)
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0,
        ))
        model.eval()
        packed = torch.tensor([[1, 8, 9, 1, 7, 2]])
        changed_first_segment = torch.tensor([[1, 31, 32, 1, 7, 2]])
        segments = torch.tensor([[0, 0, 0, 1, 1, 1]])
        positions = torch.tensor([[0, 1, 2, 0, 1, 2]])
        mask = torch.ones_like(packed)
        standalone_second = torch.tensor([[1, 7, 2]])
        with torch.no_grad():
            first = model(
                packed, attention_mask=mask, segment_ids=segments,
                position_ids=positions,
            )["logits"][:, 3:, :]
            second = model(
                changed_first_segment, attention_mask=mask, segment_ids=segments,
                position_ids=positions,
            )["logits"][:, 3:, :]
            standalone = model(
                standalone_second,
                attention_mask=torch.ones_like(standalone_second),
                position_ids=torch.tensor([[0, 1, 2]]),
            )["logits"]
        self.assertTrue(torch.allclose(first, second, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(first, standalone, atol=1e-6, rtol=1e-6))

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_packed_batches_execute_through_native_optimizer(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train-packed.jsonl"
            self.write_jsonl(path, [
                {"id": f"train-{i}", "text": f"ADGI packed sample {i}"}
                for i in range(12)
            ])
            train_loader, validation_loader, _ = build_text_dataloaders(
                path, batch_size=2, max_seq_len=24, seed=23,
                validation_fraction=0.25, packing=True,
            )
            model = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=24, dropout=0.0,
            ))
            result = train_native_transformer(
                model, train_loader,
                config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=23),
                validation_batches=validation_loader,
            )
            self.assertGreater(result["global_step"], 0)
            self.assertTrue(torch.isfinite(torch.tensor(result["history"][0]["train_loss"])).item())
            self.assertTrue(torch.isfinite(torch.tensor(result["history"][0]["validation"]["loss"])).item())


    def test_sqlite_backed_duplicate_split_keeps_related_documents_together(self):
        near_duplicate_base = " ".join(
            f"training-record-token-{index:04d}" for index in range(120)
        )
        documents = [
            TextDocument("a1", near_duplicate_base, "a1"),
            TextDocument("a2", near_duplicate_base, "a2"),
            TextDocument("a3", near_duplicate_base + " additional ending", "a3"),
            TextDocument("b1", "An unrelated discussion of coastal weather patterns and ocean currents. " * 5, "b1"),
            TextDocument("b2", "A separate document about botanical classification and forest ecology. " * 5, "b2"),
            TextDocument("c1", "short item one", "c1", split_family_id="family-c"),
            TextDocument("c2", "short item two", "c2", split_family_id="family-c"),
        ]
        train, validation = split_text_documents(
            documents, validation_fraction=0.34, seed=71
        )
        train_ids = {document.document_id for document in train}
        validation_ids = {document.document_id for document in validation}
        self.assertFalse(train_ids & validation_ids)
        self.assertEqual(train_ids | validation_ids, {d.document_id for d in documents})
        self.assertEqual(("a1" in train_ids), ("a2" in train_ids))
        self.assertEqual(("a1" in train_ids), ("a3" in train_ids))
        self.assertEqual(("c1" in train_ids), ("c2" in train_ids))


if __name__ == "__main__":
    unittest.main()


class NativePreloadedCorpusTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "PyTorch is required")
    def test_build_text_dataloaders_reuses_preloaded_documents(self):
        documents = [
            TextDocument(
                f"doc-{index}",
                (f"unique document {index} " + " ".join(
                    f"token{index}_{word}" for word in range(40)
                )),
                f"source-{index}.txt",
                license_status="cc_by",
                license_ref="test-license",
            )
            for index in range(4)
        ]
        with patch(
            "adgi.native_data.load_text_documents",
            side_effect=AssertionError("preloaded documents must avoid a second corpus read"),
        ):
            train_loader, validation_loader, manifest = build_text_dataloaders(
                "unused-corpus-path",
                batch_size=1,
                max_seq_len=16,
                tokenizer=ByteTokenizer(),
                documents=documents,
            )
        self.assertEqual(manifest["document_count"], 4)
        self.assertGreater(len(train_loader.dataset), 0)
        self.assertGreater(len(validation_loader.dataset), 0)
