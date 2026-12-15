import io, json, tempfile, unittest
from contextlib import redirect_stdout
from pathlib import Path
import torch
from adgi.native_lcsi_data import load_lcsi_documents, build_lcsi_dataloaders, split_lcsi_documents
from adgi.native_lcsi_pretrain import main, _build_tokenizer_samples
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

    def test_shared_typed_state_records_never_cross_train_validation(self):
        docs = [
            {"id":"a","text":"target alpha","records":[{"type_id":0,"text":"shared state fact"}]},
            {"id":"b","text":"target beta","records":[{"type_id":2,"text":"shared state fact"}]},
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

    def test_cross_role_duplicate_text_never_crosses_train_validation(self):
        docs = [
            {"id":"target-owner","text":"shared semantic content","records":[{"type_id":0,"text":"private fact"}]},
            {"id":"state-owner","text":"different target","records":[{"type_id":2,"text":"shared semantic content"}]},
            {"id":"independent-a","text":"independent alpha","records":[{"type_id":1,"text":"alpha fact"}]},
            {"id":"independent-b","text":"independent beta","records":[{"type_id":1,"text":"beta fact"}]},
        ]
        train, validation = split_lcsi_documents(
            docs, validation_fraction=0.5, seed=23
        )
        train_ids = {item["id"] for item in train}
        validation_ids = {item["id"] for item in validation}
        self.assertEqual("target-owner" in train_ids, "state-owner" in train_ids)
        self.assertEqual("target-owner" in validation_ids, "state-owner" in validation_ids)

    def test_nfkc_equivalent_text_is_grouped_across_target_and_state_roles(self):
        docs = [
            {"id":"fullwidth-target","text":"ＡＤＧＩ shared rule","records":[{"type_id":0,"text":"fact one"}]},
            {"id":"ascii-state","text":"different target","records":[{"type_id":2,"text":"ADGI shared rule"}]},
            {"id":"independent-a","text":"independent alpha","records":[{"type_id":1,"text":"alpha fact"}]},
            {"id":"independent-b","text":"independent beta","records":[{"type_id":1,"text":"beta fact"}]},
        ]
        train, validation = split_lcsi_documents(
            docs, validation_fraction=0.5, seed=29
        )
        train_ids = {item["id"] for item in train}
        validation_ids = {item["id"] for item in validation}
        self.assertEqual("fullwidth-target" in train_ids, "ascii-state" in train_ids)
        self.assertEqual("fullwidth-target" in validation_ids, "ascii-state" in validation_ids)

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
        samples = _build_tokenizer_samples(train)
        self.assertTrue(train)
        self.assertTrue(validation)
        for document in validation:
            self.assertNotIn(document["text"], samples)
            for record in document["records"]:
                self.assertNotIn(record["text"], samples)
        for document in train:
            self.assertIn(document["text"], samples)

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

    def test_cli_runs_one_real_lcsi_optimizer_step_and_saves_typed_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=self.make_corpus(tmp); checkpoint=Path(tmp)/"lcsi.pt"; output=io.StringIO()
            with redirect_stdout(output):
                status=main(["--data",str(path),"--output",str(checkpoint),
                    "--epochs","1","--batch-size","128",
                    "--max-seq-len","24","--max-state-records","2","--max-state-tokens","16",
                    "--validation-fraction","0.2","--tokenizer-vocab-size","260",
                    "--d-model","16","--layers","1","--heads","2","--kv-heads","1",
                    "--d-ff","32","--device","cpu"])
            self.assertEqual(status,0); self.assertTrue(checkpoint.exists())
            payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
            self.assertTrue(payload["model_config"]["enable_lcsi"])
            self.assertEqual(payload["training_state"]["training_config"]["cognitive_state_mode"],"cross_attention")
            self.assertEqual(payload["tokenizer_metadata"]["tokenizer_training_split"],"train_only")
            report=json.loads(output.getvalue())
            self.assertTrue(report["corpus"]["typed_state_records"])
            self.assertEqual(report["tokenizer_training_split"],"train_only")
            self.assertEqual(
                report["tokenizer_training_document_ids"],
                report["corpus"]["train_document_ids"],
            )
            self.assertEqual(report["status"],"training_completed")
            self.assertEqual(report["global_step"],1)


if __name__=="__main__": unittest.main()
