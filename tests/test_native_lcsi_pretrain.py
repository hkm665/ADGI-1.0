import io, json, tempfile, unittest
from contextlib import redirect_stdout
from pathlib import Path
import torch
from adgi.native_lcsi_data import load_lcsi_documents, build_lcsi_dataloaders
from adgi.native_lcsi_pretrain import main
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
        path.write_text("".join(json.dumps(x)+"\\n" for x in rows),encoding="utf-8")
        return path

    def test_loader_emits_typed_record_tensors_not_context_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=self.make_corpus(tmp)
            docs,_=load_lcsi_documents(path,context_types=8)
            tok=ByteBPETokenizer.train([d["text"] for d in docs]+[r["text"] for d in docs for r in d["records"]],vocab_size=96)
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
            path.write_text("".join(json.dumps(x)+"\\n" for x in rows),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"invalid type_id"):
                load_lcsi_documents(path,context_types=8)
            rows[0]["cognitive_state"]=[{"type_id":0,"text":"fact"}]
            rows[1].pop("cognitive_state")
            path.write_text("".join(json.dumps(x)+"\\n" for x in rows),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"non-empty cognitive_state"):
                load_lcsi_documents(path,context_types=8)

    def test_cli_runs_one_real_lcsi_optimizer_step_and_saves_typed_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=self.make_corpus(tmp); checkpoint=Path(tmp)/"lcsi.pt"; output=io.StringIO()
            with redirect_stdout(output):
                status=main(["--data",str(path),"--output",str(checkpoint),
                    "--epochs","1","--max-steps","1","--batch-size","1",
                    "--max-seq-len","24","--max-state-records","2","--max-state-tokens","16",
                    "--validation-fraction","0.2","--tokenizer-vocab-size","96",
                    "--d-model","16","--layers","1","--heads","2","--kv-heads","1",
                    "--d-ff","32","--device","cpu"])
            self.assertEqual(status,0); self.assertTrue(checkpoint.exists())
            payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
            self.assertTrue(payload["model_config"]["enable_lcsi"])
            self.assertEqual(payload["training_state"]["training_config"]["cognitive_state_mode"],"cross_attention")
            report=json.loads(output.getvalue())
            self.assertTrue(report["corpus"]["typed_state_records"])
            self.assertEqual(report["status"],"training_completed")


if __name__=="__main__": unittest.main()
