import hashlib, json, shutil, tempfile, unittest
import torch
from unittest.mock import patch
import experiments.adgi_model_output.train_native_code_lm_streaming as streaming_module
from pathlib import Path
from adgi.natural_language_codec import DICTIONARY_CODE_BASE, FixedWidthNaturalLanguageCodec, InformationUnit
from adgi.codebook_registry import create_root_release
from experiments.adgi_model_output.train_native_code_lm_streaming import train_streaming
from experiments.adgi_model_output.replay_native_code_test_evaluation import replay_test_evaluation
from experiments.adgi_model_output.verify_native_code_training_report import verify_training_report
class NativeStreamingTrainerTests(unittest.TestCase):
    def test_streaming_training_dispatches_to_twelve_layer_default(self):
        self.assertEqual(streaming_module._train_streaming_pinned.__kwdefaults__["n_layers"], 12)


    def test_streaming_natural_language_training_defaults_to_twelve_layers(self):
        self.assertEqual(streaming_module._train_streaming_pinned.__kwdefaults__["n_layers"], 12)

    def test_atomic_byte_write_preserves_exact_source_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test_evidence.jsonl"
            payload = b'{"document_id":"one","text":"alpha"}\r\n{"document_id":"two","text":"beta"}\n'
            streaming_module._atomic_write_bytes(payload, path)
            self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(list(Path(temp).glob("test_evidence.jsonl.*.tmp")), [])

    def test_atomic_stream_report_write_preserves_previous_file_on_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "stream_training_report.json"
            original = b"previous complete report\\n"
            path.write_bytes(original)
            with patch.object(streaming_module.os, "fsync", side_effect=OSError("simulated report fsync failure")):
                with self.assertRaisesRegex(OSError, "simulated report fsync failure"):
                    streaming_module._atomic_write_text('{"epoch": 2}\n', path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(temp).glob("stream_training_report.json.*.tmp")), [])
            with patch.object(streaming_module.os, "replace", side_effect=OSError("simulated report replace failure")):
                with self.assertRaisesRegex(OSError, "simulated report replace failure"):
                    streaming_module._atomic_write_text('{"epoch": 2}\n', path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(temp).glob("stream_training_report.json.*.tmp")), [])
            streaming_module._atomic_write_text('{"epoch": 2}\n', path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"epoch": 2})

    def test_atomic_stream_checkpoint_save_preserves_previous_file_on_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "last_stream.pt"
            original = b"previous valid streaming checkpoint"
            path.write_bytes(original)
            with patch.object(streaming_module.torch, "save", side_effect=OSError("simulated serialization failure")):
                with self.assertRaisesRegex(OSError, "simulated serialization failure"):
                    streaming_module._atomic_save({"epoch": 2}, path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(temp).glob("last_stream.pt.*.tmp")), [])

            with patch.object(streaming_module.os, "replace", side_effect=OSError("simulated replace failure")):
                with self.assertRaisesRegex(OSError, "simulated replace failure"):
                    streaming_module._atomic_save({"epoch": 2}, path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(temp).glob("last_stream.pt.*.tmp")), [])

            with patch.object(streaming_module.os, "fsync", side_effect=OSError("simulated fsync failure")):
                with self.assertRaisesRegex(OSError, "simulated fsync failure"):
                    streaming_module._atomic_save({"epoch": 2}, path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(temp).glob("last_stream.pt.*.tmp")), [])

            streaming_module._atomic_save({"epoch": 2}, path)
            self.assertEqual(torch.load(path, map_location="cpu", weights_only=False), {"epoch": 2})
            self.assertEqual(list(Path(temp).glob("last_stream.pt.*.tmp")), [])

    def test_tiny_streaming_train_and_epoch_resume(self):
        codec = FixedWidthNaturalLanguageCodec([InformationUnit("alpha", DICTIONARY_CODE_BASE + 10, language="en", kind="word"), InformationUnit("beta", DICTIONARY_CODE_BASE + 11, language="en", kind="word")])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); shard_dir = root / "shards"; shard_dir.mkdir()
            texts = {"train": [("t1","alpha🙂 beta alpha"),("t2","beta alpha beta🙂"),("t3","alpha alpha beta"),("t4","beta beta alpha")], "validation":[("v1","alpha🙂 beta"),("v2","beta alpha")], "test":[("e1","alpha beta🙂 beta"),("e2","beta alpha alpha")]}
            hashes = {}; counts = {}
            for split, rows in texts.items():
                shard = shard_dir / f"{split}.jsonl"
                payload = "".join(json.dumps({"document_id":doc_id,"text":text},separators=(",",":")) + "\n" for doc_id,text in rows)
                shard.write_text(payload,encoding="utf-8"); hashes[split]=hashlib.sha256(shard.read_bytes()).hexdigest(); counts[split]=len(rows)
            manifest={"schema":"adgi-native-corpus-shards-v1","shard_sha256":hashes,"document_counts":counts}
            (shard_dir/"manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
            common=dict(d_model=16,n_heads=2,n_layers=1,ff_dim=32,dropout=0.2,max_sequence_length=16,batch_size=2,epochs=2,patience=1,shuffle_buffer_size=2,device="cpu",seed=41,codebook_release_manifest=create_root_release("stream-training-release-v1",codec).to_manifest())
            continuous_dir=root/"continuous"; resumed_dir=root/"resumed"
            continuous_report=train_streaming(shard_dir,codec,continuous_dir,**common)
            replay = replay_test_evaluation(continuous_dir / "stream_training_report.json", device="cpu")
            self.assertTrue(verify_training_report(continuous_dir / "stream_training_report.json")["valid"])
            self.assertEqual(continuous_report["codebook_release_binding"]["codebook_release_id"], "stream-training-release-v1")
            self.assertGreater(continuous_report["test"]["unicode_codepoints"], 0)
            self.assertGreater(continuous_report["test"]["unicode_nll_per_byte"], 0.0)
            self.assertGreaterEqual(continuous_report["test"]["unicode_byte_accuracy"], 0.0)
            self.assertLessEqual(continuous_report["test"]["unicode_byte_accuracy"], 1.0)
            self.assertGreaterEqual(continuous_report["test"]["unicode_codepoint_accuracy"], 0.0)
            self.assertLessEqual(continuous_report["test"]["unicode_codepoint_accuracy"], 1.0)
            self.assertEqual(continuous_report["test"]["unicode_greedy_valid_rate"], 1.0)
            for field in ("validation_unicode_nll_per_byte", "validation_unicode_byte_accuracy", "validation_unicode_codepoint_accuracy", "validation_unicode_greedy_valid_rate"):
                self.assertIn(field, continuous_report["history"][0])
            saved_stream_last = torch.load(continuous_dir / "last_stream.pt", map_location="cpu", weights_only=False)
            saved_stream_best = torch.load(continuous_dir / "best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(saved_stream_last["codebook_release_binding"], continuous_report["codebook_release_binding"])
            self.assertEqual(saved_stream_best["codebook_release_binding"], continuous_report["codebook_release_binding"])
            tampered_release_report = dict(continuous_report)
            tampered_release_report["codebook_release_binding"] = dict(continuous_report["codebook_release_binding"])
            tampered_release_report["codebook_release_binding"]["manifest"] = dict(continuous_report["codebook_release_binding"]["manifest"])
            tampered_release_report["codebook_release_binding"]["manifest"]["release_id"] = "forged-stream-release"
            (continuous_dir / "stream_training_report.json").write_text(json.dumps(tampered_release_report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "release binding"):
                verify_training_report(continuous_dir / "stream_training_report.json")
            (continuous_dir / "stream_training_report.json").write_text(json.dumps(continuous_report), encoding="utf-8")
            self.assertTrue(replay["valid"])
            self.assertTrue(replay["test_metrics_replay_verified"])
            tampered_report_path = continuous_dir / "stream_training_report.json"
            source_tampered = json.loads(tampered_report_path.read_text(encoding="utf-8"))
            source_tampered["test_evaluation_evidence"]["evaluator_source"]["sha256"] = "0" * 64
            tampered_report_path.write_text(json.dumps(source_tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "evaluator source identity"):
                replay_test_evaluation(tampered_report_path, device="cpu")
            tampered_report_path.write_text(json.dumps(continuous_report), encoding="utf-8")
            tampered_report = json.loads(tampered_report_path.read_text(encoding="utf-8"))
            tampered_report["test"]["nll_per_code"] += 1.0
            tampered_report_path.write_text(json.dumps(tampered_report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "replayed test metric mismatch: nll_per_code"):
                replay_test_evaluation(tampered_report_path, device="cpu")
            tampered_report = dict(continuous_report)
            tampered_report["test"] = dict(continuous_report["test"])
            tampered_report["test"]["nll_sum"] += 1.0
            tampered_report_path.write_text(json.dumps(tampered_report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "replayed test metric mismatch: nll_sum"):
                replay_test_evaluation(tampered_report_path, device="cpu")
            original_save=streaming_module._atomic_save
            def save_then_interrupt(payload,path):
                original_save(payload,path)
                if Path(path).name=="last_stream.pt" and payload["epoch"]==1:
                    raise RuntimeError("simulated streaming interruption after epoch checkpoint")
            with patch.object(streaming_module,"_atomic_save",side_effect=save_then_interrupt):
                with self.assertRaisesRegex(RuntimeError,"simulated streaming interruption"):
                    train_streaming(shard_dir,codec,resumed_dir,**common)
            early_stop_dir=root/"early_stop"; early_stop_dir.mkdir()
            shutil.copy2(resumed_dir/"best.pt",early_stop_dir/"best.pt")
            stale_last_checkpoint = early_stop_dir/"last_stream.pt"
            stale_last_checkpoint.write_bytes(b"stale artifact must not be reported")
            early_stop_checkpoint=torch.load(resumed_dir/"last_stream.pt",map_location="cpu",weights_only=False)
            early_stop_checkpoint["stale_epochs"]=1
            early_stop_checkpoint["epoch"]=2
            next_entry=dict(early_stop_checkpoint["history"][0]); next_entry["epoch"]=2
            next_entry["validation_nll_per_code"]+=1.0; next_entry["validation_perplexity"]+=1.0
            early_stop_checkpoint["history"].append(next_entry)
            early_stop_checkpoint["scheduler_state"]=dict(early_stop_checkpoint["scheduler_state"])
            early_stop_checkpoint["scheduler_state"]["last_epoch"]=2
            early_stop_checkpoint["scheduler_state"]["_step_count"]=3
            torch.save(early_stop_checkpoint,early_stop_dir/"early_stop.pt")
            early_stop_report=train_streaming(shard_dir,codec,early_stop_dir,resume_from=early_stop_dir/"early_stop.pt",**common)
            self.assertEqual(len(early_stop_report["history"]),2)
            self.assertTrue(stale_last_checkpoint.is_file())
            self.assertEqual(early_stop_report["artifact_manifest"]["last_checkpoint"]["file"], "early_stop.pt")
            self.assertNotEqual(early_stop_report["artifact_manifest"]["last_checkpoint"]["sha256"], hashlib.sha256(stale_last_checkpoint.read_bytes()).hexdigest())
            self.assertEqual(early_stop_report["artifact_manifest"]["last_checkpoint"]["sha256"], hashlib.sha256((early_stop_dir/"early_stop.pt").read_bytes()).hexdigest())
            resumed_report=train_streaming(shard_dir,codec,resumed_dir,resume_from=resumed_dir/"last_stream.pt",**common)
            wrong_release = create_root_release("different-stream-release-v1", codec).to_manifest()
            with self.assertRaisesRegex(ValueError, "resume codebook release identity mismatch"):
                train_streaming(shard_dir, codec, resumed_dir, **{**common, "codebook_release_manifest": wrong_release}, resume_from=resumed_dir/"last_stream.pt")
            self.assertFalse(continuous_report["memory_contract"]["corpus_materialized"])
            self.assertEqual(continuous_report["history"],resumed_report["history"])
            self.assertTrue(all("learning_rate_used" in item for item in resumed_report["history"]))
            extended_dir=root/"extended"
            legacy_common = {key: value for key, value in common.items() if key != "codebook_release_manifest"}
            train_streaming(shard_dir,codec,extended_dir,**{**legacy_common,"epochs":1,"patience":5})
            legacy_checkpoint=torch.load(extended_dir/"last_stream.pt",map_location="cpu",weights_only=False)
            legacy_checkpoint["training_config"].pop("codebook_release_binding",None)
            legacy_checkpoint.pop("codebook_release_binding",None)
            for entry in legacy_checkpoint["history"]:
                entry.pop("learning_rate_used",None)
            legacy_path=extended_dir/"legacy_stream.pt"
            torch.save(legacy_checkpoint,legacy_path)
            extended_report=train_streaming(shard_dir,codec,extended_dir,**{**legacy_common,"epochs":2,"patience":5},resume_from=legacy_path)
            self.assertNotIn("learning_rate_used",extended_report["history"][0])
            self.assertIn("learning_rate_used",extended_report["history"][1])
            extended_checkpoint=torch.load(extended_dir/"last_stream.pt",map_location="cpu",weights_only=False)
            self.assertEqual(extended_checkpoint["scheduler_state"]["T_max"],2)
            self.assertEqual(extended_report["history"][-1]["epoch"],2)
            self.assertAlmostEqual(extended_report["history"][-1]["learning_rate_used"],extended_checkpoint["scheduler_state"]["base_lrs"][0]*0.5,places=7)
            changed_shards=root/"changed_shards"
            shutil.copytree(shard_dir,changed_shards)
            changed_train=changed_shards/"train.jsonl"
            changed_train.write_text(changed_train.read_text(encoding="utf-8")+"\\n",encoding="utf-8")
            changed_manifest=json.loads((changed_shards/"manifest.json").read_text(encoding="utf-8"))
            changed_manifest["shard_sha256"]["train"]=hashlib.sha256(changed_train.read_bytes()).hexdigest()
            (changed_shards/"manifest.json").write_text(json.dumps(changed_manifest),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"resume training_config mismatch"):
                train_streaming(changed_shards,codec,extended_dir,**{**common,"epochs":2,"patience":5},resume_from=extended_dir/"last_stream.pt")
            continuous=torch.load(continuous_dir/"last_stream.pt",map_location="cpu",weights_only=False)
            resumed=torch.load(resumed_dir/"last_stream.pt",map_location="cpu",weights_only=False)
            self.assertEqual(continuous["epoch"],resumed["epoch"])
            self.assertEqual(continuous["scheduler_state"],resumed["scheduler_state"])
            self.assertTrue(torch.equal(continuous["torch_rng_state"],resumed["torch_rng_state"]))
            self.assertEqual(continuous["python_rng_state"],resumed["python_rng_state"])
            self.assertEqual(continuous["optimizer_state"]["param_groups"],resumed["optimizer_state"]["param_groups"])
            self.assertEqual(continuous["optimizer_state"]["state"].keys(),resumed["optimizer_state"]["state"].keys())
            for key,value in continuous["model_state"].items():
                self.assertTrue(torch.equal(value,resumed["model_state"][key]),key)
            for parameter_id,state in continuous["optimizer_state"]["state"].items():
                for key,value in state.items():
                    other=resumed["optimizer_state"]["state"][parameter_id][key]
                    self.assertTrue(torch.equal(value,other),key) if torch.is_tensor(value) else self.assertEqual(value,other)
            self.assertTrue((continuous_dir/"best.pt").is_file())
            for report, directory in ((continuous_report, continuous_dir), (resumed_report, resumed_dir)):
                artifacts = report["artifact_manifest"]
                for key, filename in (("last_checkpoint", "last_stream.pt"), ("best_checkpoint", "best.pt")):
                    artifact_path = directory / filename
                    self.assertEqual(artifacts[key]["file"], filename)
                    self.assertEqual(artifacts[key]["sha256"], hashlib.sha256(artifact_path.read_bytes()).hexdigest())
                self.assertEqual(artifacts["last_checkpoint"]["epoch"], len(report["history"]))
                self.assertEqual(artifacts["best_checkpoint"]["epoch"], report["best_checkpoint"]["best_epoch"])
            self.assertTrue((resumed_dir/"best.pt").is_file())
            continuous_best=torch.load(continuous_dir/"best.pt",map_location="cpu",weights_only=False)
            resumed_best=torch.load(resumed_dir/"best.pt",map_location="cpu",weights_only=False)
            self.assertEqual(continuous_best["best_epoch"],resumed_best["best_epoch"])
            self.assertEqual(continuous_best["best_validation"],resumed_best["best_validation"])
            for key,value in continuous_best["model_state"].items():
                self.assertTrue(torch.equal(value,resumed_best["model_state"][key]),key)
            with self.assertRaisesRegex(ValueError,"less than the checkpoint epoch"):
                train_streaming(shard_dir,codec,resumed_dir,**{**common,"epochs":1},resume_from=resumed_dir/"last_stream.pt")
            invalid=dict(resumed); invalid["epoch"]=True
            torch.save(invalid,resumed_dir/"invalid_epoch.pt")
            with self.assertRaisesRegex(ValueError,"epoch must be a positive integer"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"invalid_epoch.pt")
            invalid_model=dict(resumed); invalid_model["model_state"]=dict(resumed["model_state"])
            model_key=next(iter(invalid_model["model_state"]))
            invalid_model["model_state"][model_key]=torch.zeros(1)
            torch.save(invalid_model,resumed_dir/"invalid_model.pt")
            with self.assertRaisesRegex(ValueError,"model/optimizer/scheduler state is incompatible"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"invalid_model.pt")
            invalid_optimizer=dict(resumed); invalid_optimizer["optimizer_state"]=dict(resumed["optimizer_state"])
            invalid_optimizer["optimizer_state"]["state"]={key:dict(value) for key,value in resumed["optimizer_state"]["state"].items()}
            optimizer_parameter_id=next(iter(invalid_optimizer["optimizer_state"]["state"]))
            invalid_optimizer["optimizer_state"]["state"][optimizer_parameter_id]["exp_avg"]=torch.zeros(1)
            torch.save(invalid_optimizer,resumed_dir/"invalid_optimizer.pt")
            with self.assertRaisesRegex(ValueError,"optimizer tensor shape mismatch"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"invalid_optimizer.pt")
            best_path=resumed_dir/"best.pt"
            saved_best=torch.load(best_path,map_location="cpu",weights_only=False)
            best_path.write_bytes(b"preserve existing artifact on rejected resume")
            rejected_artifact=best_path.read_bytes()
            with self.assertRaisesRegex(ValueError,"optimizer tensor shape mismatch"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"invalid_optimizer.pt")
            self.assertEqual(best_path.read_bytes(),rejected_artifact)
            torch.save(saved_best,best_path)
            invalid_scheduler=dict(resumed); invalid_scheduler["scheduler_state"]=dict(resumed["scheduler_state"])
            invalid_scheduler["scheduler_state"]["last_epoch"]=True
            torch.save(invalid_scheduler,resumed_dir/"invalid_scheduler.pt")
            with self.assertRaisesRegex(ValueError,"scheduler last_epoch must be an integer"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"invalid_scheduler.pt")
            invalid_scheduler_progress=dict(resumed); invalid_scheduler_progress["scheduler_state"]=dict(resumed["scheduler_state"])
            invalid_scheduler_progress["scheduler_state"]["last_epoch"]-=1
            torch.save(invalid_scheduler_progress,resumed_dir/"invalid_scheduler_progress.pt")
            with self.assertRaisesRegex(ValueError,"scheduler progress does not match completed epoch"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"invalid_scheduler_progress.pt")
            invalid_lr=dict(resumed); invalid_lr["optimizer_state"]=dict(resumed["optimizer_state"])
            invalid_lr["optimizer_state"]["param_groups"]=[dict(group) for group in resumed["optimizer_state"]["param_groups"]]
            invalid_lr["optimizer_state"]["param_groups"][0]["lr"]+=0.123
            torch.save(invalid_lr,resumed_dir/"invalid_lr.pt")
            with self.assertRaisesRegex(ValueError,"optimizer/scheduler learning rate mismatch"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"invalid_lr.pt")
            best_path=resumed_dir/"best.pt"
            saved_best=torch.load(best_path,map_location="cpu",weights_only=False)
            best_path.write_bytes(b"interrupted best artifact")
            train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"last_stream.pt")
            repaired_best=torch.load(best_path,map_location="cpu",weights_only=False)
            self.assertEqual(repaired_best["schema"],"adgi-native-code-lm-best-v1")
            invalid_best=dict(resumed); invalid_best["best_checkpoint"]=dict(saved_best); invalid_best["best_checkpoint"]["best_epoch"]=int(saved_best["best_epoch"])+1
            torch.save(invalid_best,resumed_dir/"invalid_best_epoch.pt")
            with self.assertRaisesRegex(ValueError,"best checkpoint epoch does not match training history"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"invalid_best_epoch.pt")
            invalid_best_weights=dict(resumed); invalid_best_weights["best_checkpoint"]=dict(saved_best); invalid_best_weights["best_checkpoint"]["model_state"]=dict(saved_best["model_state"])
            first_weight=next(iter(invalid_best_weights["best_checkpoint"]["model_state"]))
            invalid_best_weights["best_checkpoint"]["model_state"][first_weight]=invalid_best_weights["best_checkpoint"]["model_state"][first_weight].reshape(-1)[:1]
            torch.save(invalid_best_weights,resumed_dir/"invalid_best_weights.pt")
            with self.assertRaisesRegex(ValueError,"best checkpoint model state is incompatible"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"invalid_best_weights.pt")
            invalid_best_metric=dict(resumed); invalid_best_metric["best_checkpoint"]=dict(saved_best); invalid_best_metric["best_checkpoint"]["best_validation"]=dict(saved_best["best_validation"]); invalid_best_metric["best_checkpoint"]["best_validation"]["nll_per_code"]=float("nan")
            torch.save(invalid_best_metric,resumed_dir/"invalid_best_metric.pt")
            with self.assertRaisesRegex(ValueError,"best checkpoint validation loss must be finite"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"invalid_best_metric.pt")
            invalid_history=dict(resumed); invalid_history["history"]=[dict(item) for item in resumed["history"]]
            invalid_history["history"][0]["epoch"]=2
            torch.save(invalid_history,resumed_dir/"invalid_history.pt")
            with self.assertRaisesRegex(ValueError,"history epochs must be contiguous"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"invalid_history.pt")
            invalid_stale=dict(resumed); invalid_stale["stale_epochs"]=resumed["stale_epochs"]+1
            torch.save(invalid_stale,resumed_dir/"invalid_stale.pt")
            with self.assertRaisesRegex(ValueError,"stale_epochs does not match history"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"invalid_stale.pt")
            missing_adam_moment=dict(resumed); missing_adam_moment["optimizer_state"]=dict(resumed["optimizer_state"])
            missing_adam_moment["optimizer_state"]["state"]={key:dict(value) for key,value in resumed["optimizer_state"]["state"].items()}
            moment_id=next(iter(missing_adam_moment["optimizer_state"]["state"]))
            missing_adam_moment["optimizer_state"]["state"][moment_id].pop("exp_avg")
            torch.save(missing_adam_moment,resumed_dir/"missing_adam_moment.pt")
            with self.assertRaisesRegex(ValueError,"AdamW parameter state is missing required fields"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"missing_adam_moment.pt")
            invalid_rng=dict(resumed); invalid_rng["python_rng_state"]=None
            torch.save(invalid_rng,resumed_dir/"invalid_rng.pt")
            with self.assertRaisesRegex(ValueError,"python_rng_state is invalid"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"invalid_rng.pt")
            missing=dict(resumed); missing.pop("history")
            torch.save(missing,resumed_dir/"missing_field.pt")
            with self.assertRaisesRegex(ValueError,"missing required fields: history"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"missing_field.pt")
            wrong_device=dict(resumed); wrong_device["device_type"]="cuda"
            torch.save(wrong_device,resumed_dir/"wrong_device.pt")
            with self.assertRaisesRegex(ValueError,"cannot resume cuda checkpoint on cpu"):
                train_streaming(shard_dir,codec,resumed_dir,**common,resume_from=resumed_dir/"wrong_device.pt")

    def test_streaming_unicode_ablation_is_configured_and_checkpointed(self):
        codec = FixedWidthNaturalLanguageCodec([])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); shard_dir = root / "shards"; shard_dir.mkdir()
            hashes = {}; counts = {}
            for split, rows in {
                "train": [("t1", "alpha beta"), ("t2", "beta alpha")],
                "validation": [("v1", "alpha beta")],
                "test": [("e1", "beta alpha")],
            }.items():
                path = shard_dir / f"{split}.jsonl"
                path.write_text("".join(json.dumps({"document_id": key, "text": value}) + "\n" for key, value in rows), encoding="utf-8")
                hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest(); counts[split] = len(rows)
            (shard_dir / "manifest.json").write_text(json.dumps({"schema": "adgi-native-corpus-shards-v1", "shard_sha256": hashes, "document_counts": counts}), encoding="utf-8")
            common = dict(d_model=8, n_heads=2, n_layers=1, ff_dim=16, dropout=0.0, max_sequence_length=8, batch_size=1, epochs=1, patience=1, shuffle_buffer_size=0, device="cpu", seed=17)
            out = root / "independent"
            report = train_streaming(shard_dir, codec, out, **common, conditional_unicode=False)
            self.assertFalse(report["model_config"]["conditional_unicode"])
            self.assertFalse(report["training_config"]["conditional_unicode"])
            self.assertEqual(report["parameter_counts"]["total"], report["parameter_counts"]["trainable"] + report["parameter_counts"]["frozen"])
            self.assertGreater(report["parameter_counts"]["frozen"], 0)
            last = torch.load(out / "last_stream.pt", map_location="cpu", weights_only=False)
            best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
            self.assertFalse(last["model_config"]["conditional_unicode"])
            self.assertFalse(best["model_config"]["conditional_unicode"])
            self.assertEqual(last["parameter_counts"], report["parameter_counts"])
            with self.assertRaisesRegex(ValueError, "resume model_config mismatch"):
                train_streaming(shard_dir, codec, out, **common, conditional_unicode=True, resume_from=out / "last_stream.pt")
            with self.assertRaisesRegex(TypeError, "conditional_unicode must be a bool"):
                train_streaming(shard_dir, codec, root / "bad", **common, conditional_unicode="false")


    def test_streaming_training_records_tied_embedding_architecture(self):
        codec = FixedWidthNaturalLanguageCodec([])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); shard_dir = root / "shards"; shard_dir.mkdir()
            hashes = {}; counts = {}
            for split, rows in {
                "train": [("t1", "alpha beta"), ("t2", "beta alpha")],
                "validation": [("v1", "alpha beta")],
                "test": [("e1", "beta alpha")],
            }.items():
                path = shard_dir / f"{split}.jsonl"
                path.write_text("".join(json.dumps({"document_id": key, "text": value}) + "\n" for key, value in rows), encoding="utf-8")
                hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest(); counts[split] = len(rows)
            (shard_dir / "manifest.json").write_text(json.dumps({"schema": "adgi-native-corpus-shards-v1", "shard_sha256": hashes, "document_counts": counts}), encoding="utf-8")
            common = dict(d_model=8, n_heads=2, n_layers=1, ff_dim=16, dropout=0.0, max_sequence_length=8, batch_size=1, epochs=1, patience=1, shuffle_buffer_size=0, device="cpu", seed=29)
            out = root / "tied"
            report = train_streaming(shard_dir, codec, out, **common, tie_embeddings=True)
            self.assertTrue(report["model_config"]["tie_embeddings"])
            self.assertTrue(report["training_config"]["tie_embeddings"])
            last = torch.load(out / "last_stream.pt", map_location="cpu", weights_only=False)
            best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
            self.assertTrue(last["model_config"]["tie_embeddings"])
            self.assertTrue(best["model_config"]["tie_embeddings"])
            with self.assertRaisesRegex(ValueError, "resume model_config mismatch"):
                train_streaming(shard_dir, codec, out, **common, tie_embeddings=False, resume_from=out / "last_stream.pt")
            with self.assertRaisesRegex(TypeError, "tie_embeddings must be a bool"):
                train_streaming(shard_dir, codec, root / "bad", **common, tie_embeddings="false")


    def test_manifest_hash_mismatch_fails_closed(self):
        codec=FixedWidthNaturalLanguageCodec([])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); hashes={}; counts={}
            for split in ("train","validation","test"):
                path=root/f"{split}.jsonl"; path.write_text("{}\n",encoding="utf-8"); hashes[split]="bad"; counts[split]=1
            (root/"manifest.json").write_text(json.dumps({"schema":"adgi-native-corpus-shards-v1","shard_sha256":hashes,"document_counts":counts}),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                train_streaming(root,codec,root/"out",d_model=16,n_heads=2,n_layers=1,epochs=1,device="cpu")
if __name__ == "__main__": unittest.main()