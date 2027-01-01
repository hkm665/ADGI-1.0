import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

try:
    import torch
except ImportError:
    raise unittest.SkipTest("native ADGI training tests require PyTorch")

from adgi.codebook_registry import create_root_release
from adgi.natural_language_codec import (
    DICTIONARY_CODE_BASE,
    FixedWidthNaturalLanguageCodec,
    InformationUnit,
)
import experiments.adgi_model_output.train_native_code_lm as trainer_module
from experiments.adgi_model_output.replay_native_code_test_evaluation import replay_test_evaluation
from experiments.adgi_model_output.verify_native_code_training_report import verify_training_report
from experiments.adgi_model_output.native_code_evaluation_contract import evaluation_source_identity
from experiments.adgi_model_output.train_native_code_lm import (
    build_examples,
    encode_document_chunks,
    load_corpus,
    split_documents,
    train,
)


class NativeCodeTrainingTests(unittest.TestCase):
    def test_natural_language_training_defaults_to_twelve_layers(self):
        from experiments.adgi_model_output.train_native_code_lm import (
            DEFAULT_NATURAL_LANGUAGE_PROTOTYPE_LAYERS,
            train,
        )
        self.assertEqual(DEFAULT_NATURAL_LANGUAGE_PROTOTYPE_LAYERS, 12)
        self.assertEqual(train.__kwdefaults__["n_layers"], 12)


    def setUp(self):
        self.code_bank = DICTIONARY_CODE_BASE + 401
        self.code_river = DICTIONARY_CODE_BASE + 402
        self.codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("bank", self.code_bank, language="en", kind="word"),
            InformationUnit("river", self.code_river, language="en", kind="word"),
        ])
        self.corpus = [
            {"document_id": f"doc-{i}", "text": f"context {i} " + (("river bank ") if i % 2 else ("bank river ")) * 2}
            for i in range(8)
        ]

    def test_document_split_is_deterministic_and_disjoint(self):
        first = split_documents(self.corpus)
        second = split_documents(self.corpus)
        self.assertEqual(
            {key: [row["document_id"] for row in value] for key, value in first.items()},
            {key: [row["document_id"] for row in value] for key, value in second.items()},
        )
        sets = [{row["document_id"] for row in first[key]} for key in ("train", "validation", "test")]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])
        self.assertEqual(set.union(*sets), {row["document_id"] for row in self.corpus})

    def test_normalized_duplicate_documents_stay_in_one_partition(self):
        rows = list(self.corpus[:3]) + [
            {"document_id": "doc-duplicate", "text": "  " + self.corpus[0]["text"] + "  "}
        ]
        split = split_documents(rows)
        assignments = {}
        for partition, docs in split.items():
            for row in docs:
                assignments[row["document_id"]] = partition
        self.assertEqual(assignments["doc-0"], assignments["doc-duplicate"])

    def test_document_split_rejects_duplicate_ids_and_too_few_documents(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            split_documents([self.corpus[0], self.corpus[0], self.corpus[1]])
        with self.assertRaisesRegex(ValueError, "at least three"):
            split_documents(self.corpus[:2])
        duplicate_texts = [
            {"document_id": "a", "text": "same text"},
            {"document_id": "b", "text": " same   text "},
            {"document_id": "c", "text": "same text"},
        ]
        with self.assertRaisesRegex(ValueError, "distinct normalized"):
            split_documents(duplicate_texts)

    def test_chunking_resets_context_and_respects_input_limit(self):
        chunks = encode_document_chunks("bank river bank river bank", self.codec, max_input_length=3)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertEqual(chunk[0], 1)
            self.assertEqual(chunk[-1], 2)
            self.assertLessEqual(len(chunk) - 1, 3)

    def test_build_examples_uses_original_text_codec_codes(self):
        examples = build_examples(self.corpus[:2], self.codec, max_input_length=16)
        self.assertTrue(examples)
        self.assertTrue(any(self.code_bank in row["input"] or self.code_bank in row["target"] for row in examples))
        self.assertTrue(all(len(row["input"]) == len(row["target"]) for row in examples))

    def test_load_corpus_validates_jsonl_and_unique_document_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "corpus.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in self.corpus[:3]),
                encoding="utf-8",
            )
            loaded = load_corpus(path)
            self.assertEqual(len(loaded), 3)
            path.write_text(
                json.dumps(self.corpus[0]) + "\n" + json.dumps(self.corpus[0]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate document_id"):
                load_corpus(path)

    def test_native_training_can_opt_into_interaction_embedding_and_reload(self):
        from adgi.native_code_checkpoint import load_native_code_checkpoint
        with tempfile.TemporaryDirectory() as temp:
            report = train(
                self.corpus, self.codec, temp,
                d_model=8, n_heads=2, n_layers=1, ff_dim=16,
                dropout=0.0, max_sequence_length=16, batch_size=2,
                epochs=1, patience=1, learning_rate=1e-3,
                seed=23, device="cpu",
                unicode_interaction_mode="full",
                unicode_interaction_rank=2,
            )
            self.assertEqual(report["model_config"]["unicode_interaction_mode"], "full")
            self.assertEqual(report["model_config"]["unicode_interaction_rank"], 2)
            restored, info = load_native_code_checkpoint(
                Path(temp) / "best.pt", self.codec, device="cpu"
            )
            self.assertEqual(info["model_config"]["unicode_interaction_mode"], "full")
            self.assertEqual(
                restored.encoder.code_embedding.unicode_interaction.interaction_mode,
                "full",
            )

    def test_tiny_native_training_saves_best_last_and_test_report(self):
        release_manifest = create_root_release("native-training-release-v1", self.codec).to_manifest()
        with tempfile.TemporaryDirectory() as temp:
            report = train(
                self.corpus,
                self.codec,
                temp,
                d_model=8,
                n_heads=2,
                n_layers=1,
                ff_dim=16,
                dropout=0.0,
                max_sequence_length=16,
                batch_size=2,
                epochs=2,
                patience=2,
                learning_rate=1e-3,
                seed=19,
                device="cpu",
                codebook_release_manifest=release_manifest,
            )
            self.assertTrue((Path(temp) / "best.pt").is_file())
            self.assertTrue((Path(temp) / "last.pt").is_file())
            report_path = Path(temp) / "training_report.json"
            self.assertTrue(report_path.is_file())
            artifacts = report["artifact_manifest"]
            for key, filename in (("last_checkpoint", "last.pt"), ("best_checkpoint", "best.pt")):
                artifact_path = Path(temp) / filename
                self.assertEqual(artifacts[key]["file"], filename)
                self.assertEqual(artifacts[key]["sha256"], hashlib.sha256(artifact_path.read_bytes()).hexdigest())
            self.assertEqual(artifacts["last_checkpoint"]["epoch"], len(report["history"]))
            self.assertEqual(artifacts["best_checkpoint"]["epoch"], report["best_epoch"])
            self.assertGreater(report["test"]["active_codes"], 0)
            self.assertGreater(report["test"]["unicode_codepoints"], 0)
            self.assertGreater(report["test"]["unicode_nll_per_byte"], 0.0)
            self.assertGreaterEqual(report["test"]["unicode_byte_accuracy"], 0.0)
            self.assertLessEqual(report["test"]["unicode_byte_accuracy"], 1.0)
            self.assertGreaterEqual(report["test"]["unicode_codepoint_accuracy"], 0.0)
            self.assertLessEqual(report["test"]["unicode_codepoint_accuracy"], 1.0)
            self.assertEqual(report["test"]["unicode_greedy_valid_rate"], 1.0)
            for field in ("validation_unicode_nll_per_byte", "validation_unicode_byte_accuracy", "validation_unicode_codepoint_accuracy", "validation_unicode_greedy_valid_rate"):
                self.assertIn(field, report["history"][0])
            self.assertEqual(report["codebook_sha256"], self.codec.codebook_sha256)
            self.assertEqual(report["codebook_release_binding"]["codebook_release_id"], "native-training-release-v1")
            saved_last = torch.load(Path(temp) / "last.pt", map_location="cpu", weights_only=False)
            saved_best = torch.load(Path(temp) / "best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(saved_last["codebook_release_binding"], report["codebook_release_binding"])
            self.assertEqual(saved_best["codebook_release_binding"], report["codebook_release_binding"])
            tampered_binding_report = json.loads(report_path.read_text(encoding="utf-8"))
            tampered_binding_report["codebook_release_binding"]["manifest"]["release_id"] = "forged-release"
            report_path.write_text(json.dumps(tampered_binding_report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "release binding|release identity"):
                verify_training_report(report_path)
            report_path.write_text(json.dumps(report), encoding="utf-8")
            wrong_release = create_root_release("different-native-training-release", self.codec).to_manifest()
            with self.assertRaisesRegex(ValueError, "codebook release identity"):
                train(
                    self.corpus, self.codec, temp, d_model=8, n_heads=2, n_layers=1,
                    ff_dim=16, dropout=0.0, max_sequence_length=16, batch_size=2,
                    epochs=3, patience=2, learning_rate=1e-3, seed=19, device="cpu",
                    resume_from=Path(temp) / "last.pt", codebook_release_manifest=wrong_release,
                )
            self.assertEqual(report["model_config"]["d_model"], 8)
            self.assertEqual(report["training_config"]["epochs"], 2)
            replay = replay_test_evaluation(report_path, device="cpu")
            self.assertTrue(verify_training_report(report_path)["valid"])
            last_path = Path(temp) / "last.pt"
            original_last_bytes = last_path.read_bytes()
            forged_last = torch.load(last_path, map_location="cpu", weights_only=False)
            forged_last["codebook_release_binding"]["manifest"]["release_id"] = "forged-last-release"
            torch.save(forged_last, last_path)
            forged_report = json.loads(report_path.read_text(encoding="utf-8"))
            forged_report["artifact_manifest"]["last_checkpoint"]["sha256"] = hashlib.sha256(last_path.read_bytes()).hexdigest()
            report_path.write_text(json.dumps(forged_report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "last checkpoint"):
                verify_training_report(report_path)
            last_path.write_bytes(original_last_bytes)
            report_path.write_text(json.dumps(report), encoding="utf-8")
            self.assertTrue(replay["valid"])
            self.assertEqual(replay["mode"], "independent-test-evaluation-replay")
            runtime_tampered = json.loads(report_path.read_text(encoding="utf-8"))
            runtime_tampered["test_evaluation_evidence"]["runtime"]["torch_version"] = "0.0"
            report_path.write_text(json.dumps(runtime_tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "PyTorch version does not match"):
                replay_test_evaluation(report_path, device="cpu")
            report_path.write_text(json.dumps(report), encoding="utf-8")
            source_tampered = json.loads(report_path.read_text(encoding="utf-8"))
            source_tampered["test_evaluation_evidence"]["evaluator_source"]["sha256"] = "0" * 64
            report_path.write_text(json.dumps(source_tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "evaluator source identity"):
                replay_test_evaluation(report_path, device="cpu")
            report_path.write_text(json.dumps(report), encoding="utf-8")
            unicode_tampered_report = json.loads(report_path.read_text(encoding="utf-8"))
            unicode_tampered_report["test"]["unicode_nll_per_byte"] += 1.0
            report_path.write_text(json.dumps(unicode_tampered_report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "replayed test metric mismatch: unicode_nll_per_byte"):
                replay_test_evaluation(report_path, device="cpu")
            report_path.write_text(json.dumps(report), encoding="utf-8")
            tampered_report = json.loads(report_path.read_text(encoding="utf-8"))
            tampered_report["test"]["nll_per_code"] += 1.0
            report_path.write_text(json.dumps(tampered_report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "replayed test metric mismatch: nll_per_code"):
                replay_test_evaluation(report_path, device="cpu")
            split_ids = report["split_document_ids"]
            self.assertFalse(set(split_ids["train"]) & set(split_ids["validation"]))
            self.assertFalse(set(split_ids["train"]) & set(split_ids["test"]))
            self.assertFalse(set(split_ids["validation"]) & set(split_ids["test"]))
            self.assertEqual(len(report["split_manifest_sha256"]), 64)
            self.assertEqual(len(report["corpus_sha256"]), 64)
            self.assertEqual(set(report["split_document_counts"]), {"train", "validation", "test"})


    def test_resume_can_extend_total_epochs_without_changing_other_training_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            common = dict(
                d_model=8, n_heads=2, n_layers=1, ff_dim=16,
                dropout=0.0, max_sequence_length=16, batch_size=2,
                patience=3, learning_rate=1e-3, seed=19, device="cpu",
            )
            first = train(self.corpus, self.codec, temp, epochs=1, **common)
            self.assertEqual(len(first["history"]), 1)
            legacy_checkpoint = torch.load(Path(temp) / "last.pt", map_location="cpu", weights_only=False)
            legacy_checkpoint["training_config"].pop("codebook_release_binding", None)
            legacy_checkpoint.pop("codebook_release_binding", None)
            for entry in legacy_checkpoint["history"]:
                entry.pop("learning_rate_used", None)
            legacy_path = Path(temp) / "legacy.pt"
            torch.save(legacy_checkpoint, legacy_path)
            resumed = train(
                self.corpus, self.codec, temp, epochs=2,
                resume_from=legacy_path, **common,
            )
            self.assertEqual(len(resumed["history"]), 2)
            self.assertEqual(resumed["history"][-1]["epoch"], 2)
            self.assertNotIn("learning_rate_used", resumed["history"][0])
            self.assertIn("learning_rate_used", resumed["history"][-1])
            resumed_checkpoint = torch.load(Path(temp) / "last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(resumed_checkpoint["scheduler_state"]["T_max"], 2)
            self.assertAlmostEqual(
                resumed["history"][-1]["learning_rate_used"],
                resumed_checkpoint["scheduler_state"]["base_lrs"][0] * 0.5,
                places=7,
            )

    def test_atomic_training_report_write_preserves_previous_file_on_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "training_report.json"
            original = b"previous complete report\\n"
            path.write_bytes(original)
            with patch.object(trainer_module.os, "fsync", side_effect=OSError("simulated report fsync failure")):
                with self.assertRaisesRegex(OSError, "simulated report fsync failure"):
                    trainer_module._atomic_write_text('{"epoch": 2}\n', path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(temp).glob("training_report.json.*.tmp")), [])
            with patch.object(trainer_module.os, "replace", side_effect=OSError("simulated report replace failure")):
                with self.assertRaisesRegex(OSError, "simulated report replace failure"):
                    trainer_module._atomic_write_text('{"epoch": 2}\n', path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(temp).glob("training_report.json.*.tmp")), [])
            trainer_module._atomic_write_text('{"epoch": 2}\n', path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"epoch": 2})

    def test_atomic_checkpoint_save_preserves_previous_file_on_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "last.pt"
            original = b"previous valid checkpoint"
            path.write_bytes(original)
            with patch.object(trainer_module.torch, "save", side_effect=OSError("simulated serialization failure")):
                with self.assertRaisesRegex(OSError, "simulated serialization failure"):
                    trainer_module._atomic_torch_save({"epoch": 2}, path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(temp).glob("last.pt.*.tmp")), [])

            with patch.object(trainer_module.os, "replace", side_effect=OSError("simulated replace failure")):
                with self.assertRaisesRegex(OSError, "simulated replace failure"):
                    trainer_module._atomic_torch_save({"epoch": 2}, path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(temp).glob("last.pt.*.tmp")), [])

            with patch.object(trainer_module.os, "fsync", side_effect=OSError("simulated fsync failure")):
                with self.assertRaisesRegex(OSError, "simulated fsync failure"):
                    trainer_module._atomic_torch_save({"epoch": 2}, path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(temp).glob("last.pt.*.tmp")), [])

            trainer_module._atomic_torch_save({"epoch": 2}, path)
            self.assertEqual(torch.load(path, map_location="cpu", weights_only=False), {"epoch": 2})
            self.assertEqual(list(Path(temp).glob("last.pt.*.tmp")), [])

    def test_migrated_checkpoint_resumes_under_child_release(self):
        from adgi.codebook_registry import extend_release
        from adgi.native_code_checkpoint_migration import migrate_native_checkpoint_file
        from adgi.native_code_transformer import ADGINativeCodeLanguageModel

        parent = create_root_release("resume-migration-parent-v1", self.codec)
        child = extend_release(
            parent,
            release_id="resume-migration-child-v2",
            version="v2",
            additions=[
                InformationUnit("bank river", DICTIONARY_CODE_BASE + 403, language="en", kind="phrase")
            ],
        )
        common = dict(
            d_model=8, n_heads=2, n_layers=1, ff_dim=16,
            dropout=0.2, max_sequence_length=16, batch_size=2,
            patience=5, learning_rate=1e-3, weight_decay=0.01,
            seed=29, device="cpu",
        )
        with tempfile.TemporaryDirectory() as temp:
            parent_dir = Path(temp) / "parent-training"
            train(
                self.corpus, self.codec, parent_dir, epochs=1,
                codebook_release_manifest=parent.to_manifest(), **common,
            )
            source_path = parent_dir / "last.pt"
            source = torch.load(source_path, map_location="cpu", weights_only=False)
            old_model = ADGINativeCodeLanguageModel(
                [entry.code for entry in parent.codec.entries],
                **source["model_config"],
            )
            old_model.load_state_dict(source["model_state"], strict=True)
            old_optimizer = torch.optim.AdamW(
                old_model.parameters(), lr=common["learning_rate"],
                weight_decay=common["weight_decay"],
            )
            old_optimizer.load_state_dict(source["optimizer_state"])

            bundle_root = Path(temp) / "migrated-bundle"
            migrate_native_checkpoint_file(
                source_path, parent, child, old_model, old_optimizer,
                bundle_root, generation_id="resume-child-generation",
            )
            migrated_path = (
                bundle_root / "generations" / "resume-child-generation" / "checkpoint.pt"
            )
            migrated = torch.load(migrated_path, map_location="cpu", weights_only=False)
            self.assertEqual(
                migrated["training_config"]["codebook_release_binding"],
                migrated["codebook_release_binding"],
            )

            child_dir = Path(temp) / "child-resumed-training"
            report = train(
                self.corpus, child.codec, child_dir, epochs=2,
                resume_from=migrated_path,
                codebook_release_manifest=child.to_manifest(),
                activate_dictionary_codes=[DICTIONARY_CODE_BASE + 403],
                **common,
            )
            resumed = torch.load(child_dir / "last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(resumed["epoch"], 2)
            self.assertEqual(resumed["codebook_sha256"], child.digest)
            self.assertEqual(resumed["training_config"]["activation_request_dictionary_codes"], [DICTIONARY_CODE_BASE + 403])
            active_mask = resumed["model_state"]["objective.active_dictionary_mask"].tolist()
            dictionary_codes = resumed["model_state"]["objective.dictionary_codes"].tolist()
            new_code_index = dictionary_codes.index(DICTIONARY_CODE_BASE + 403)
            self.assertTrue(active_mask[new_code_index])
            best_checkpoint = torch.load(child_dir / "best.pt", map_location="cpu", weights_only=False)
            self.assertTrue(best_checkpoint["model_state"]["objective.active_dictionary_mask"][new_code_index])
            self.assertTrue(resumed["best_checkpoint"]["model_state"]["objective.active_dictionary_mask"][new_code_index])
            with self.assertRaisesRegex(ValueError, "activation requires at least one remaining training epoch"):
                train(
                    self.corpus, child.codec, Path(temp) / "no-epoch-activation",
                    epochs=2, resume_from=child_dir / "last.pt",
                    codebook_release_manifest=child.to_manifest(),
                    activate_dictionary_codes=[DICTIONARY_CODE_BASE + 403],
                    **common,
                )
            self.assertEqual(
                resumed["codebook_release_binding"],
                resumed["training_config"]["codebook_release_binding"],
            )
            self.assertGreaterEqual(report["best_epoch"], 1)
    
    def test_epoch_boundary_resume_matches_uninterrupted_training(self):
        common = dict(
            d_model=8, n_heads=2, n_layers=1, ff_dim=16,
            dropout=0.2, max_sequence_length=16, batch_size=2,
            patience=5, learning_rate=1e-3, seed=29, device="cpu",
        )
        with tempfile.TemporaryDirectory() as temp:
            continuous_dir = Path(temp) / "continuous"
            resumed_dir = Path(temp) / "resumed"
            train(self.corpus, self.codec, continuous_dir, epochs=2, **common)
            original_save = trainer_module._atomic_torch_save
            def save_then_interrupt(payload, path):
                original_save(payload, path)
                if Path(path).name == "last.pt" and payload["epoch"] == 1:
                    raise RuntimeError("simulated interruption after epoch checkpoint")
            with patch.object(trainer_module, "_atomic_torch_save", side_effect=save_then_interrupt):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    train(self.corpus, self.codec, resumed_dir, epochs=2, **common)
            train(
                self.corpus, self.codec, resumed_dir, epochs=2,
                resume_from=resumed_dir / "last.pt", **common,
            )
            continuous = torch.load(continuous_dir / "last.pt", map_location="cpu", weights_only=False)
            resumed = torch.load(resumed_dir / "last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(continuous["epoch"], resumed["epoch"])
            self.assertEqual(continuous["history"], resumed["history"])
            self.assertTrue(torch.equal(continuous["torch_rng_state"], resumed["torch_rng_state"]))
            self.assertEqual(continuous["python_rng_state"], resumed["python_rng_state"])
            self.assertEqual(continuous["scheduler_state"], resumed["scheduler_state"])
            self.assertEqual(continuous["optimizer_state"]["param_groups"], resumed["optimizer_state"]["param_groups"])
            self.assertEqual(continuous["optimizer_state"]["state"].keys(), resumed["optimizer_state"]["state"].keys())
            for key, value in continuous["model_state"].items():
                self.assertTrue(torch.equal(value, resumed["model_state"][key]), key)
            for parameter_id, state in continuous["optimizer_state"]["state"].items():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        self.assertTrue(torch.equal(value, resumed["optimizer_state"]["state"][parameter_id][key]), key)
                    else:
                        self.assertEqual(value, resumed["optimizer_state"]["state"][parameter_id][key])
            continuous_best = torch.load(continuous_dir / "best.pt", map_location="cpu", weights_only=False)
            resumed_best = torch.load(resumed_dir / "best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(continuous_best["best_epoch"], resumed_best["best_epoch"])
            self.assertEqual(continuous_best["best_validation"], resumed_best["best_validation"])
            for key, value in continuous_best["model_state"].items():
                self.assertTrue(torch.equal(value, resumed_best["model_state"][key]), key)

    def test_resume_rejects_incomplete_and_cross_device_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            common = dict(
                d_model=8, n_heads=2, n_layers=1, ff_dim=16,
                dropout=0.0, max_sequence_length=16, batch_size=2,
                epochs=1, patience=3, learning_rate=1e-3, seed=19,
                device="cpu",
            )
            train(self.corpus, self.codec, temp, **common)
            checkpoint_path = Path(temp) / "last.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            early_stop = dict(checkpoint)
            early_stop["stale_epochs"] = common["patience"]
            early_stop["epoch"] = common["patience"] + 1
            early_stop["history"] = [dict(checkpoint["history"][0])]
            for epoch in range(2, early_stop["epoch"] + 1):
                entry = dict(early_stop["history"][0])
                entry["epoch"] = epoch
                entry["validation_nll_per_code"] += 1.0
                entry["validation_perplexity"] += 1.0
                early_stop["history"].append(entry)
            early_stop["scheduler_state"] = dict(checkpoint["scheduler_state"])
            early_stop["scheduler_state"]["last_epoch"] = early_stop["epoch"]
            early_stop["scheduler_state"]["_step_count"] = early_stop["epoch"] + 1
            early_stop_path = Path(temp) / "early_stop.pt"
            torch.save(early_stop, early_stop_path)
            early_stop_report = train(
                self.corpus, self.codec, temp,
                **{**common, "epochs": early_stop["epoch"]}, resume_from=early_stop_path,
            )
            self.assertEqual(len(early_stop_report["history"]), early_stop["epoch"])
            invalid_model = dict(checkpoint)
            invalid_model["model_state"] = dict(checkpoint["model_state"])
            model_key = next(iter(invalid_model["model_state"]))
            invalid_model["model_state"][model_key] = torch.zeros(1)
            invalid_model_path = Path(temp) / "invalid_model.pt"
            torch.save(invalid_model, invalid_model_path)
            with self.assertRaisesRegex(ValueError, "model/optimizer/scheduler state is incompatible"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=invalid_model_path)
            invalid_optimizer = dict(checkpoint)
            invalid_optimizer["optimizer_state"] = dict(checkpoint["optimizer_state"])
            invalid_optimizer["optimizer_state"]["state"] = {
                key: dict(value) for key, value in checkpoint["optimizer_state"]["state"].items()
            }
            optimizer_parameter_id = next(iter(invalid_optimizer["optimizer_state"]["state"]))
            invalid_optimizer["optimizer_state"]["state"][optimizer_parameter_id]["exp_avg"] = torch.zeros(1)
            invalid_optimizer_path = Path(temp) / "invalid_optimizer.pt"
            torch.save(invalid_optimizer, invalid_optimizer_path)
            with self.assertRaisesRegex(ValueError, "optimizer tensor shape mismatch"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=invalid_optimizer_path)
            best_path = Path(temp) / "best.pt"
            best_path.write_bytes(b"preserve existing artifact on rejected resume")
            rejected_artifact = best_path.read_bytes()
            with self.assertRaisesRegex(ValueError, "optimizer tensor shape mismatch"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=invalid_optimizer_path)
            self.assertEqual(best_path.read_bytes(), rejected_artifact)
            torch.save(checkpoint["best_checkpoint"], best_path)
            invalid_scheduler = dict(checkpoint)
            invalid_scheduler["scheduler_state"] = dict(checkpoint["scheduler_state"])
            invalid_scheduler["scheduler_state"]["last_epoch"] = True
            invalid_scheduler_path = Path(temp) / "invalid_scheduler.pt"
            torch.save(invalid_scheduler, invalid_scheduler_path)
            with self.assertRaisesRegex(ValueError, "scheduler last_epoch must be an integer"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=invalid_scheduler_path)
            invalid_scheduler_progress = dict(checkpoint)
            invalid_scheduler_progress["scheduler_state"] = dict(checkpoint["scheduler_state"])
            invalid_scheduler_progress["scheduler_state"]["last_epoch"] -= 1
            invalid_scheduler_progress_path = Path(temp) / "invalid_scheduler_progress.pt"
            torch.save(invalid_scheduler_progress, invalid_scheduler_progress_path)
            with self.assertRaisesRegex(ValueError, "scheduler progress does not match completed epoch"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=invalid_scheduler_progress_path)
            invalid_lr = dict(checkpoint)
            invalid_lr["optimizer_state"] = dict(checkpoint["optimizer_state"])
            invalid_lr["optimizer_state"]["param_groups"] = [dict(group) for group in checkpoint["optimizer_state"]["param_groups"]]
            invalid_lr["optimizer_state"]["param_groups"][0]["lr"] += 0.123
            invalid_lr_path = Path(temp) / "invalid_lr.pt"
            torch.save(invalid_lr, invalid_lr_path)
            with self.assertRaisesRegex(ValueError, "optimizer/scheduler learning rate mismatch"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=invalid_lr_path)
            best_path = Path(temp) / "best.pt"
            saved_best = torch.load(best_path, map_location="cpu", weights_only=False)
            best_path.write_bytes(b"interrupted best artifact")
            train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=Path(temp) / "last.pt")
            repaired_best = torch.load(best_path, map_location="cpu", weights_only=False)
            self.assertEqual(repaired_best["schema"], "adgi-native-code-lm-best-v1")
            invalid_best = dict(checkpoint)
            invalid_best["best_checkpoint"] = dict(saved_best)
            invalid_best["best_checkpoint"]["best_epoch"] = int(saved_best["best_epoch"]) + 1
            invalid_best_path = Path(temp) / "invalid_best_epoch.pt"
            torch.save(invalid_best, invalid_best_path)
            with self.assertRaisesRegex(ValueError, "best checkpoint epoch does not match training history"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=invalid_best_path)
            invalid_best_weights = dict(checkpoint)
            invalid_best_weights["best_checkpoint"] = dict(saved_best)
            invalid_best_weights["best_checkpoint"]["model_state"] = dict(saved_best["model_state"])
            first_weight = next(iter(invalid_best_weights["best_checkpoint"]["model_state"]))
            invalid_best_weights["best_checkpoint"]["model_state"][first_weight] = invalid_best_weights["best_checkpoint"]["model_state"][first_weight].reshape(-1)[:1]
            invalid_best_weights_path = Path(temp) / "invalid_best_weights.pt"
            torch.save(invalid_best_weights, invalid_best_weights_path)
            with self.assertRaisesRegex(ValueError, "best checkpoint model state is incompatible"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=invalid_best_weights_path)
            invalid_best_metric = dict(checkpoint)
            invalid_best_metric["best_checkpoint"] = dict(saved_best)
            invalid_best_metric["best_checkpoint"]["best_validation"] = dict(saved_best["best_validation"])
            invalid_best_metric["best_checkpoint"]["best_validation"]["nll_per_code"] = float("nan")
            invalid_best_metric_path = Path(temp) / "invalid_best_metric.pt"
            torch.save(invalid_best_metric, invalid_best_metric_path)
            with self.assertRaisesRegex(ValueError, "best checkpoint validation loss must be finite"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=invalid_best_metric_path)
            invalid_history = dict(checkpoint)
            invalid_history["history"] = [dict(item) for item in checkpoint["history"]]
            invalid_history["history"][0]["epoch"] = 2
            invalid_history_path = Path(temp) / "invalid_history.pt"
            torch.save(invalid_history, invalid_history_path)
            with self.assertRaisesRegex(ValueError, "history epochs must be contiguous"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=invalid_history_path)
            invalid_stale = dict(checkpoint)
            invalid_stale["stale_epochs"] = checkpoint["stale_epochs"] + 1
            invalid_stale_path = Path(temp) / "invalid_stale.pt"
            torch.save(invalid_stale, invalid_stale_path)
            with self.assertRaisesRegex(ValueError, "stale_epochs does not match history"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=invalid_stale_path)
            missing_adam_moment = dict(checkpoint)
            missing_adam_moment["optimizer_state"] = dict(checkpoint["optimizer_state"])
            missing_adam_moment["optimizer_state"]["state"] = {
                key: dict(value) for key, value in checkpoint["optimizer_state"]["state"].items()
            }
            moment_id = next(iter(missing_adam_moment["optimizer_state"]["state"]))
            missing_adam_moment["optimizer_state"]["state"][moment_id].pop("exp_avg")
            missing_adam_moment_path = Path(temp) / "missing_adam_moment.pt"
            torch.save(missing_adam_moment, missing_adam_moment_path)
            with self.assertRaisesRegex(ValueError, "AdamW parameter state is missing required fields"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=missing_adam_moment_path)
            invalid_rng = dict(checkpoint)
            invalid_rng["python_rng_state"] = None
            invalid_rng_path = Path(temp) / "invalid_rng.pt"
            torch.save(invalid_rng, invalid_rng_path)
            with self.assertRaisesRegex(ValueError, "python_rng_state is invalid"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=invalid_rng_path)
            invalid_stale = dict(checkpoint)
            invalid_stale["stale_epochs"] = True
            invalid_stale_path = Path(temp) / "invalid_stale.pt"
            torch.save(invalid_stale, invalid_stale_path)
            with self.assertRaisesRegex(ValueError, "stale_epochs must be a non-negative integer"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=invalid_stale_path)
            invalid_epoch = dict(checkpoint)
            invalid_epoch["epoch"] = 0
            invalid_epoch_path = Path(temp) / "invalid_epoch.pt"
            torch.save(invalid_epoch, invalid_epoch_path)
            with self.assertRaisesRegex(ValueError, "epoch must be a positive integer"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=invalid_epoch_path)
            incomplete = dict(checkpoint)
            incomplete.pop("history")
            incomplete_path = Path(temp) / "incomplete.pt"
            torch.save(incomplete, incomplete_path)
            with self.assertRaisesRegex(ValueError, "missing required fields: history"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=incomplete_path)
            wrong_device = dict(checkpoint)
            wrong_device["device_type"] = "cuda"
            wrong_device_path = Path(temp) / "wrong_device.pt"
            torch.save(wrong_device, wrong_device_path)
            with self.assertRaisesRegex(ValueError, "cannot resume cuda checkpoint on cpu"):
                train(self.corpus, self.codec, temp, **{**common, "epochs": 2}, resume_from=wrong_device_path)

    def test_resume_rejects_changed_training_corpus(self):
        with tempfile.TemporaryDirectory() as temp:
            common = dict(
                d_model=8, n_heads=2, n_layers=1, ff_dim=16,
                dropout=0.0, max_sequence_length=16, batch_size=2,
                epochs=1, patience=3, learning_rate=1e-3, seed=19,
                device="cpu",
            )
            train(self.corpus, self.codec, temp, **common)
            changed = [dict(row) for row in self.corpus]
            changed[0]["text"] += " changed"
            with self.assertRaisesRegex(ValueError, "corpus digest"):
                train(
                    changed, self.codec, temp, epochs=2,
                    resume_from=Path(temp) / "last.pt",
                    **{key: value for key, value in common.items() if key != "epochs"},
                )

    def test_resume_rejects_changed_codebook(self):
        with tempfile.TemporaryDirectory() as temp:
            train(
                self.corpus,
                self.codec,
                temp,
                d_model=8,
                n_heads=2,
                n_layers=1,
                ff_dim=16,
                dropout=0.0,
                max_sequence_length=16,
                batch_size=2,
                epochs=1,
                patience=1,
                learning_rate=1e-3,
                seed=19,
                device="cpu",
            )
            changed = FixedWidthNaturalLanguageCodec([
                InformationUnit("bank", self.code_bank + 1, language="en", kind="word"),
                InformationUnit("river", self.code_river + 1, language="en", kind="word"),
            ])
            with self.assertRaisesRegex(ValueError, "codebook digest"):
                train(
                    self.corpus,
                    changed,
                    temp,
                    d_model=8,
                    n_heads=2,
                    n_layers=1,
                    ff_dim=16,
                    dropout=0.0,
                    max_sequence_length=16,
                    batch_size=2,
                    epochs=1,
                    patience=1,
                    learning_rate=1e-3,
                    seed=19,
                    device="cpu",
                    resume_from=Path(temp) / "last.pt",
                )

    
class NativeCodeTrainingReportVerifierTests(unittest.TestCase):
    def setUp(self):
        self.code_bank = DICTIONARY_CODE_BASE + 401
        self.code_river = DICTIONARY_CODE_BASE + 402
        self.codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("bank", self.code_bank, language="en", kind="word"),
            InformationUnit("river", self.code_river, language="en", kind="word"),
        ])
        self.corpus = [
            {"document_id": f"doc-{i}", "text": f"context {i} " + (("river bank ") if i % 2 else ("bank river ")) * 2}
            for i in range(8)
        ]

    def test_verifies_ordinary_and_streaming_artifact_manifests(self):
        from experiments.adgi_model_output.verify_native_code_training_report import verify_training_report

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cases = (
                ("training_report.json", "adgi-native-code-lm-training-report-v1",
                 {"schema": "ordinary", "best_epoch": 1}),
                ("stream_training_report.json", "adgi-native-code-lm-stream-report-v1",
                 {"schema": "stream", "best_epoch": 1}),
            )
            for report_name, schema, details in cases:
                last_name = "last.pt" if "stream" not in schema else "last_stream.pt"
                best_name = "best.pt"
                model_config = {"max_sequence_length": 16}
                training_config = {"batch_size": 2, "seed": 19}
                torch.save({"epoch": 2, "best_validation_nll": 0.4, "history": [{"epoch": 1, "validation_nll_per_code": 0.4}, {"epoch": 2, "validation_nll_per_code": 0.5}], "model_config": model_config}, root / last_name)
                torch.save({"best_epoch": 1, "best_validation": {"nll_per_code": 0.4}, "model_config": model_config}, root / best_name)
                artifacts = {}
                for key, filename, epoch in (
                    ("last_checkpoint", last_name, 2),
                    ("best_checkpoint", best_name, 1),
                ):
                    artifacts[key] = {
                        "file": filename,
                        "sha256": hashlib.sha256((root / filename).read_bytes()).hexdigest(),
                        "epoch": epoch,
                    }
                report = {
                    "schema": schema,
                    "model_config": model_config,
                    "training_config": training_config,
                    "history": [{"epoch": 1, "validation_nll_per_code": 0.4}, {"epoch": 2, "validation_nll_per_code": 0.5}],
                    "artifact_manifest": artifacts,
                    "test": {"nll_per_code": 0.5},
                    "test_evaluated_checkpoint": {
                        "file": best_name,
                        "sha256": artifacts["best_checkpoint"]["sha256"],
                        "epoch": 1,
                    },
                }
                if schema == "adgi-native-code-lm-training-report-v1":
                    report["best_epoch"] = details["best_epoch"]
                    report["best_validation"] = {"nll_per_code": 0.4}
                else:
                    report["best_checkpoint"] = {
                        "best_epoch": details["best_epoch"],
                        "best_validation": {"nll_per_code": 0.4},
                    }
                codec = FixedWidthNaturalLanguageCodec([
                    InformationUnit("alpha", DICTIONARY_CODE_BASE + 501, language="en", kind="word")
                ])
                evidence_rows = [{"document_id": "test-1", "text": "alpha"}]
                evidence_data_path = root / "test_evaluation_data.jsonl"
                evidence_data_path.write_text(
                    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in evidence_rows),
                    encoding="utf-8",
                )
                evidence_codebook_path = root / "test_evaluation_codebook.json"
                evidence_codebook_path.write_text(
                    json.dumps(codec.to_metadata(), ensure_ascii=False), encoding="utf-8"
                )
                report["codebook_sha256"] = codec.codebook_sha256
                if schema == "adgi-native-code-lm-training-report-v1":
                    report["corpus_sha256"] = "source-corpus-digest"
                if schema == "adgi-native-code-lm-stream-report-v1":
                    test_shard_digest = hashlib.sha256(evidence_data_path.read_bytes()).hexdigest()
                    source_manifest = {"schema": "adgi-native-corpus-shards-v1", "shard_sha256": {"train": "train-digest", "validation": "validation-digest", "test": test_shard_digest}}
                    source_manifest_path = root / "test_evaluation_source_manifest.json"
                    source_manifest_path.write_text(json.dumps(source_manifest), encoding="utf-8")
                    source_manifest_digest = hashlib.sha256(source_manifest_path.read_bytes()).hexdigest()
                    report["shard_manifest_sha256"] = source_manifest_digest
                    report["shard_sha256"] = {"test": test_shard_digest}
                    source_identity = {
                        "source_manifest": {"file": source_manifest_path.name, "sha256": source_manifest_digest},
                        "source_shard_manifest_sha256": source_manifest_digest,
                        "source_test_shard_sha256": test_shard_digest,
                    }
                else:
                    source_identity = {
                        "source_corpus_sha256": "source-corpus-digest",
                        "test_split_sha256": hashlib.sha256(
                            json.dumps(
                                evidence_rows, ensure_ascii=False, separators=(",", ":")
                            ).encode("utf-8")
                        ).hexdigest(),
                    }
                report["test_evaluation_evidence"] = {
                    "schema": "adgi-native-code-test-evidence-v3",
                    "evaluator_version": "native-code-test-evaluator-v3",
                    "runtime": {"device_type": "cpu", "torch_version": str(torch.__version__)},
                    "evaluator_source": evaluation_source_identity(
                        trainer_module.__file__ if schema == "adgi-native-code-lm-training-report-v1"
                        else __import__("experiments.adgi_model_output.train_native_code_lm_streaming", fromlist=["__file__"]).__file__
                    ),
                    "status": "inputs-preserved-replay-pending",
                    "split": "test",
                    "data": {
                        "file": evidence_data_path.name,
                        "sha256": hashlib.sha256(evidence_data_path.read_bytes()).hexdigest(),
                        "records": len(evidence_rows),
                        "bytes": evidence_data_path.stat().st_size,
                    },
                    "codebook": {
                        "file": evidence_codebook_path.name,
                        "sha256": hashlib.sha256(evidence_codebook_path.read_bytes()).hexdigest(),
                    },
                    "max_sequence_length": 16,
                    "batch_size": 2,
                    "evaluation_config": {"schema": "adgi-native-code-evaluation-config-v1", "batch_size": 2, "max_sequence_length": 16, "seed": 19, "record_order": "source", "drop_last": False, "shuffle_buffer_size": 0},
                    **source_identity,
                }
                report_path = root / report_name
                report_path.write_text(json.dumps(report), encoding="utf-8")
                self.assertTrue(verify_training_report(report_path)["valid"])

    def test_rejects_artifact_hash_and_epoch_mismatches(self):
        from experiments.adgi_model_output.verify_native_code_training_report import verify_training_report

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            torch.save({"epoch": 2, "best_validation_nll": 0.4, "history": [{"epoch": 1, "validation_nll_per_code": 0.4}, {"epoch": 2, "validation_nll_per_code": 0.5}]}, root / "last.pt")
            torch.save({"best_epoch": 1, "best_validation": {"nll_per_code": 0.4}}, root / "best.pt")
            report = {
                "schema": "adgi-native-code-lm-training-report-v1",
                "history": [{"epoch": 1, "validation_nll_per_code": 0.4}, {"epoch": 2, "validation_nll_per_code": 0.5}],
                "best_epoch": 1,
                "test": {"nll_per_code": 0.5},
                "test_evaluated_checkpoint": {
                    "file": "best.pt",
                    "sha256": hashlib.sha256((root / "best.pt").read_bytes()).hexdigest(),
                    "epoch": 1,
                },
                "artifact_manifest": {
                    "last_checkpoint": {"file": "last.pt", "sha256": "0" * 64, "epoch": 2},
                    "best_checkpoint": {
                        "file": "best.pt",
                        "sha256": hashlib.sha256((root / "best.pt").read_bytes()).hexdigest(),
                        "epoch": 1,
                    },
                },
            }
            report_path = root / "training_report.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_training_report(report_path)
            report["artifact_manifest"]["last_checkpoint"]["sha256"] = hashlib.sha256(
                (root / "last.pt").read_bytes()
            ).hexdigest()
            report["artifact_manifest"]["best_checkpoint"]["epoch"] = 2
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifact epoch mismatch"):
                verify_training_report(report_path)


    def test_regular_training_records_tied_embedding_architecture(self):
        with tempfile.TemporaryDirectory() as temp:
            report = train(
                self.corpus, self.codec, temp,
                d_model=8, n_heads=2, n_layers=1, ff_dim=16,
                dropout=0.0, max_sequence_length=32,
                batch_size=2, epochs=1, patience=1,
                learning_rate=1e-3, device="cpu", seed=19,
                tie_embeddings=True,
            )
            self.assertTrue(report["model_config"]["tie_embeddings"])
            best = torch.load(Path(temp) / "best.pt", map_location="cpu", weights_only=False)
            last = torch.load(Path(temp) / "last.pt", map_location="cpu", weights_only=False)
            self.assertTrue(best["model_config"]["tie_embeddings"])
            self.assertTrue(last["model_config"]["tie_embeddings"])
            with self.assertRaisesRegex(ValueError, "model configuration does not match"):
                train(
                    self.corpus, self.codec, temp,
                    d_model=8, n_heads=2, n_layers=1, ff_dim=16,
                    dropout=0.0, max_sequence_length=32,
                    batch_size=2, epochs=1, patience=1,
                    learning_rate=1e-3, device="cpu", seed=19,
                    tie_embeddings=False, resume_from=Path(temp) / "last.pt",
                )

    def test_regular_trainer_rejects_non_boolean_tie_embeddings(self):
        with self.assertRaisesRegex(TypeError, "tie_embeddings must be a bool"):
            train(self.corpus, self.codec, "unused", tie_embeddings="false")


if __name__ == "__main__":
    unittest.main()
