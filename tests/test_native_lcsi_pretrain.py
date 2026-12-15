import io, json, tempfile, unittest
from contextlib import redirect_stdout
from pathlib import Path
import torch
from adgi.native_lcsi_data import load_lcsi_documents, build_lcsi_dataloaders, split_lcsi_documents, collate_typed_lcsi
from adgi.native_lcsi_pretrain import main, _build_tokenizer_samples, _resolve_moe_options, _validate_corpus_snapshot, build_parser
from adgi.native_tokenizer import ByteBPETokenizer


class NativeLCSIPretrainingTests(unittest.TestCase):
    def make_corpus(self, root):
        path=Path(root)/"lcsi.jsonl"
        rows=[]
        for i in range(10):
            rows.append({"id":f"doc-{i}","text":f"Question target document {i} explains a useful rule.",
                "cognitive_state":[
                    {"type_id":0,"text":f"Fact record for document {i}."},
                    {"type_id":2,"text":f"Constraint record {i} must be retained."}]})
        path.write_text("".join(json.dumps(x)+"\n" for x in rows),encoding="utf-8")
        return path

    def test_duplicate_target_documents_never_cross_train_validation(self):
        docs = [
            {"id":"a","text":"duplicate target","records":[{"type_id":0,"text":"state alpha"}]},
            {"id":"b","text":"  DUPLICATE   target ","records":[{"type_id":2,"text":"state beta"}]},
            {"id":"c","text":"target gamma","records":[{"type_id":0,"text":"unique gamma"}]},
            {"id":"d","text":"target delta","records":[{"type_id":1,"text":"unique delta"}]},
        ]
        train, validation = split_lcsi_documents(
            docs, validation_fraction=0.34, seed=17
        )
        train_ids = {item["id"] for item in train}
        validation_ids = {item["id"] for item in validation}
        self.assertEqual(len(train_ids & validation_ids), 0)
        self.assertEqual("a" in train_ids, "b" in train_ids)
        self.assertEqual("a" in validation_ids, "b" in validation_ids)

    def test_cross_role_target_state_duplicates_never_cross_splits(self):
        docs = [
            {"id":"target-owner","text":"Shared policy target", "records":[{"type_id":0,"text":"private fact"}]},
            {"id":"state-owner","text":"Different target", "records":[{"type_id":2,"text":"Ｓｈａｒｅｄ　ｐｏｌｉｃｙ　ｔａｒｇｅｔ"}]},
            {"id":"independent-a","text":"independent alpha", "records":[{"type_id":1,"text":"shared standing policy"}]},
            {"id":"independent-b","text":"independent beta", "records":[{"type_id":1,"text":"shared standing policy"}]},
        ]
        train, validation = split_lcsi_documents(
            docs, validation_fraction=0.5, seed=31
        )
        train_ids = {item["id"] for item in train}
        validation_ids = {item["id"] for item in validation}
        self.assertEqual("target-owner" in train_ids, "state-owner" in train_ids)
        self.assertEqual("target-owner" in validation_ids, "state-owner" in validation_ids)
        self.assertTrue(train_ids)
        self.assertTrue(validation_ids)


    def test_repeated_shared_state_fact_does_not_collapse_all_documents(self):
        docs = [
            {"id":f"doc-{i}","text":f"independent target {i}",
             "records":[{"type_id":0,"text":"standing policy applies to every case"}]}
            for i in range(8)
        ]
        train, validation = split_lcsi_documents(
            docs, validation_fraction=0.25, seed=17
        )
        self.assertTrue(train)
        self.assertTrue(validation)
        self.assertEqual(len(train) + len(validation), len(docs))

    def test_tokenizer_sampler_keeps_complete_short_document_pool(self):
        docs = [{
            "id":"short",
            "text":"target",
            "records":[{"type_id":0,"text":"state"}],
        }]
        samples, sampled_ids = _build_tokenizer_samples(
            docs, max_bytes=64, seed=5
        )
        self.assertEqual(samples, ["target\\nstate"])
        self.assertEqual(sampled_ids, ["short"])

    def test_tokenizer_sample_is_a_contiguous_utf8_window(self):
        documents = [{"id":"one","text":"abcdefghij","records":[]}]
        samples, ids = _build_tokenizer_samples(documents,max_bytes=4,seed=3)
        self.assertEqual(ids,["one"])
        self.assertEqual(len(samples),1)
        self.assertEqual(len(samples[0].encode("utf-8")),4)
        self.assertIn(samples[0],"abcdefghij")

    def test_moe_options_distinguish_omitted_from_explicit_defaults(self):
        parser = build_parser()
        args = parser.parse_args(["--data","x.jsonl","--output","x.pt"])
        self.assertEqual(_resolve_moe_options(args),{
            "moe_num_experts":4,"moe_top_k":2,
            "moe_aux_loss_coefficient":0.01,"moe_max_routed_tokens":16384,
        })
        explicit_default = parser.parse_args([
            "--data","x.jsonl","--output","x.pt","--moe-num-experts","4"
        ])
        with self.assertRaisesRegex(ValueError,"require --ffn-type moe"):
            _resolve_moe_options(explicit_default)
        moe_defaults = parser.parse_args([
            "--data","x.jsonl","--output","x.pt","--ffn-type","moe"
        ])
        self.assertEqual(_resolve_moe_options(moe_defaults),{
            "moe_num_experts":4,"moe_top_k":2,
            "moe_aux_loss_coefficient":0.01,"moe_max_routed_tokens":16384,
        })

    def test_tokenizer_sample_is_seeded_and_respects_byte_budget(self):
        docs = [
            {"id":str(i),"text":chr(65+i)*100,
             "records":[{"type_id":0,"text":chr(97+i)*100}]}
            for i in range(10)
        ]
        first, first_ids = _build_tokenizer_samples(docs,max_bytes=160,seed=23)
        second, second_ids = _build_tokenizer_samples(docs,max_bytes=160,seed=23)
        self.assertEqual(first,second)
        self.assertEqual(first_ids,second_ids)
        self.assertLessEqual(sum(len(item.encode("utf-8")) for item in first),160)
        self.assertTrue(set(first_ids).issubset({item["id"] for item in docs}))

    def test_tokenizer_sampling_is_document_balanced_not_record_count_weighted(self):
        docs = [
            {"id": "many", "text": "M" * 100,
             "records": [{"type_id": 0, "text": "m" * 100} for _ in range(20)]},
            {"id": "plain-a", "text": "A" * 100, "records": []},
            {"id": "plain-b", "text": "B" * 100, "records": []},
        ]
        samples, sampled_ids = _build_tokenizer_samples(docs, max_bytes=300, seed=19)
        self.assertEqual(set(sampled_ids), {"many", "plain-a", "plain-b"})
        self.assertLessEqual(sum(len(value.encode("utf-8")) for value in samples), 300)
        # Equal document quotas prevent the record-heavy document taking most of
        # the tokenizer sample merely because it contains many typed records.
        self.assertEqual([len(value.encode("utf-8")) for value in samples], [100, 100, 100])

    def test_tokenizer_sampling_keeps_utf8_codepoints_and_rejects_tiny_unicode_budget(self):
        docs = [
            {"id": "zh-a", "text": "中文内容" * 20, "records": []},
            {"id": "zh-b", "text": "认知状态" * 20, "records": []},
        ]
        samples, ids = _build_tokenizer_samples(docs, max_bytes=24, seed=3)
        self.assertEqual(set(ids), {"zh-a", "zh-b"})
        self.assertLessEqual(sum(len(value.encode("utf-8")) for value in samples), 24)
        self.assertTrue(all(value for sample in samples for value in sample))

    def test_tokenizer_sample_windows_remain_contiguous(self):
        pool = "abcdefghij" * 20 + "\n" + "klmnopqrst" * 20
        docs = [{"id":"one","text":"abcdefghij"*20,
                 "records":[{"type_id":0,"text":"klmnopqrst"*20}]}]
        samples, sampled_ids = _build_tokenizer_samples(docs,max_bytes=16,seed=13)
        self.assertEqual(sampled_ids, ["one"])
        self.assertEqual(len(samples), 1)
        self.assertIn(samples[0], pool)
        self.assertLessEqual(len(samples[0].encode("utf-8")),16)

    def test_tokenizer_samples_use_training_partition_only(self):
        docs = [
            {"id":"a","text":"train target alpha","records":[{"type_id":0,"text":"train state alpha"}]},
            {"id":"b","text":"train target beta","records":[{"type_id":0,"text":"train state beta"}]},
            {"id":"c","text":"validation target gamma","records":[{"type_id":0,"text":"validation-only state"}]},
            {"id":"d","text":"validation target delta","records":[{"type_id":0,"text":"validation-only other"}]},
        ]
        train, validation = split_lcsi_documents(
            docs, validation_fraction=0.5, seed=11
        )
        samples, sampled_ids = _build_tokenizer_samples(train)
        train_ids = {document["id"] for document in train}
        validation_ids = {document["id"] for document in validation}
        self.assertTrue(train)
        self.assertTrue(validation)
        self.assertTrue(set(sampled_ids).issubset(train_ids))
        self.assertFalse(set(sampled_ids) & validation_ids)
        for document in validation:
            self.assertNotIn(document["text"], samples)
            for record in document["records"]:
                self.assertNotIn(record["text"], samples)
        for document in train:
            self.assertIn(document["text"], samples)

    def test_collate_can_include_document_ids_for_ablation_traceability(self):
        sample = {
            "document_id":"doc-17",
            "input_ids":torch.tensor([1,5,2],dtype=torch.long),
            "records":[(0,[1,7,2])],
        }
        batch = collate_typed_lcsi([sample],include_document_ids=True)
        self.assertEqual(batch["document_ids"],["doc-17"])
        training_batch = collate_typed_lcsi([sample])
        self.assertNotIn("document_ids",training_batch)

    def test_loader_emits_typed_record_tensors_not_context_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=self.make_corpus(tmp)
            docs,_=load_lcsi_documents(path,context_types=8)
            tok=ByteBPETokenizer.train([d["text"] for d in docs]+[r["text"] for d in docs for r in d["records"]],vocab_size=260)
            train,_,manifest=build_lcsi_dataloaders(path,tokenizer=tok,batch_size=2,
                max_seq_len=32,max_state_records=4,max_state_tokens=24,seed=7)
            batch=next(iter(train))
            self.assertEqual(tuple(batch["cognitive_state_input_ids"].shape[:2]),(2,2))
            self.assertEqual(batch["cognitive_state_input_ids"].ndim,3)
            self.assertEqual(batch["cognitive_state_type_ids"].shape,batch["cognitive_state_input_ids"].shape)
            self.assertEqual(batch["cognitive_state_attention_mask"].shape,batch["cognitive_state_input_ids"].shape)
            self.assertEqual(batch["cognitive_state_mode"],"cross_attention")
            self.assertTrue(manifest["typed_state_records"])

    def test_loader_rejects_context_type_capacity_below_native_minimum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_corpus(tmp)
            with self.assertRaisesRegex(ValueError, "minimum 6"):
                load_lcsi_documents(path, context_types=5)

    def test_loader_rejects_invalid_type_id_and_missing_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"bad.jsonl"
            rows=[{"id":"a","text":"alpha","cognitive_state":[{"type_id":99,"text":"fact"}]},
                  {"id":"b","text":"beta","cognitive_state":[{"type_id":0,"text":"fact"}]}]
            path.write_text("".join(json.dumps(x)+"\n" for x in rows),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"invalid type_id"):
                load_lcsi_documents(path,context_types=8)
            rows[0]["cognitive_state"]=[{"type_id":0,"text":"fact"}]
            rows[1].pop("cognitive_state")
            path.write_text("".join(json.dumps(x)+"\n" for x in rows),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"non-empty cognitive_state"):
                load_lcsi_documents(path,context_types=8)

    def test_corpus_snapshot_rejects_changed_source_between_tokenizer_and_loader(self):
        docs = [{"id":"train-a"},{"id":"train-b"}]
        manifest = {"corpus_fingerprint":"a"*64,"train_document_ids":["train-a","train-b"]}
        _validate_corpus_snapshot("a"*64,docs,manifest)
        with self.assertRaisesRegex(ValueError,"corpus changed"):
            _validate_corpus_snapshot("b"*64,docs,manifest)
        with self.assertRaisesRegex(ValueError,"training split changed"):
            _validate_corpus_snapshot("a"*64,docs,{
                "corpus_fingerprint":"a"*64,"train_document_ids":["train-a"]
            })

    def test_cli_runs_one_real_lcsi_optimizer_step_and_saves_typed_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=self.make_corpus(tmp); checkpoint=Path(tmp)/"lcsi.pt"; output=io.StringIO()
            with redirect_stdout(output):
                status=main(["--data",str(path),"--output",str(checkpoint),
                    "--epochs","1","--batch-size","128",
                    "--max-seq-len","24","--max-state-records","2","--max-state-tokens","16",
                    "--validation-fraction","0.2","--tokenizer-vocab-size","260",
                    "--d-model","16","--layers","1","--heads","2","--kv-heads","1",
                    "--d-ff","32","--ffn-type","moe","--moe-num-experts","3","--moe-top-k","2","--device","cpu"])
            self.assertEqual(status,0); self.assertTrue(checkpoint.exists())
            payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
            self.assertTrue(payload["model_config"]["enable_lcsi"])
            self.assertEqual(payload["model_config"]["ffn_type"],"moe")
            self.assertEqual(payload["model_config"]["moe_num_experts"],3)
            self.assertTrue(any("feed_forward.router.weight" in key for key in payload["model_state"]))
            self.assertEqual(payload["training_state"]["training_config"]["cognitive_state_mode"],"cross_attention")
            self.assertEqual(payload["tokenizer_metadata"]["tokenizer_training_split"],"train_only")
            self.assertEqual(
                payload["tokenizer_metadata"]["tokenizer_sample_sha256"],
                json.loads(output.getvalue())["tokenizer_sample_sha256"],
            )
            self.assertEqual(len(payload["tokenizer_metadata"]["tokenizer_sample_sha256"]),64)
            report=json.loads(output.getvalue())
            self.assertTrue(report["corpus"]["typed_state_records"])
            self.assertEqual(report["tokenizer_training_split"],"train_only")
            self.assertEqual(
                sorted(report["tokenizer_training_document_ids"]),
                sorted(set(report["tokenizer_training_document_ids"]) & set(report["corpus"]["train_document_ids"])),
            )
            self.assertFalse(
                set(report["tokenizer_training_document_ids"])
                & set(report["corpus"]["validation_document_ids"])
            )
            self.assertEqual(report["status"],"training_completed")
            self.assertEqual(report["global_step"],1)
            self.assertGreater(report["history"][-1]["moe_aux_loss"],0.0)


if __name__=="__main__": unittest.main()
