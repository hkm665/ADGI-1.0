import hashlib, json, tempfile, unittest
import torch
from pathlib import Path
from adgi.natural_language_codec import DICTIONARY_CODE_BASE, FixedWidthNaturalLanguageCodec, InformationUnit
from experiments.adgi_model_output.train_native_code_lm_streaming import train_streaming
class NativeStreamingTrainerTests(unittest.TestCase):
    def test_tiny_streaming_train_and_epoch_resume(self):
        codec = FixedWidthNaturalLanguageCodec([InformationUnit("alpha", DICTIONARY_CODE_BASE + 10, language="en", kind="word"), InformationUnit("beta", DICTIONARY_CODE_BASE + 11, language="en", kind="word")])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); shard_dir = root / "shards"; shard_dir.mkdir()
            texts = {"train": [("t1","alpha beta alpha"),("t2","beta alpha beta"),("t3","alpha alpha beta"),("t4","beta beta alpha")], "validation":[("v1","alpha beta"),("v2","beta alpha")], "test":[("e1","alpha beta beta"),("e2","beta alpha alpha")]}
            hashes = {}; counts = {}
            for split, rows in texts.items():
                path = shard_dir / f"{split}.jsonl"
                payload = "".join(json.dumps({"document_id":doc_id,"text":text},separators=(",",":")) + "\n" for doc_id,text in rows)
                path.write_text(payload,encoding="utf-8"); hashes[split]=hashlib.sha256(path.read_bytes()).hexdigest(); counts[split]=len(rows)
            manifest={"schema":"adgi-native-corpus-shards-v1","shard_sha256":hashes,"document_counts":counts}
            (shard_dir/"manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
            output=root/"run"
            report=train_streaming(shard_dir,codec,output,d_model=16,n_heads=2,n_layers=1,ff_dim=32,dropout=0.0,max_sequence_length=16,batch_size=2,epochs=1,patience=2,shuffle_buffer_size=2,device="cpu")
            self.assertFalse(report["memory_contract"]["corpus_materialized"])
            self.assertGreater(report["test"]["active_codes"],0)
            self.assertTrue((output/"best.pt").is_file()); self.assertTrue((output/"last_stream.pt").is_file())
            resumed=train_streaming(shard_dir,codec,output,d_model=16,n_heads=2,n_layers=1,ff_dim=32,dropout=0.0,max_sequence_length=16,batch_size=2,epochs=2,patience=2,shuffle_buffer_size=2,device="cpu",resume_from=output/"last_stream.pt")
            self.assertEqual(len(resumed["history"]),2)
            with self.assertRaisesRegex(ValueError, "less than the checkpoint epoch"):
                train_streaming(shard_dir,codec,output,d_model=16,n_heads=2,n_layers=1,ff_dim=32,dropout=0.0,max_sequence_length=16,batch_size=2,epochs=1,patience=2,shuffle_buffer_size=2,device="cpu",resume_from=output/"last_stream.pt")
            checkpoint = torch.load(output/"last_stream.pt", map_location="cpu", weights_only=False)
            checkpoint["epoch"] = True
            torch.save(checkpoint, output/"invalid_epoch.pt")
            with self.assertRaisesRegex(ValueError, "epoch must be a positive integer"):
                train_streaming(shard_dir,codec,output,d_model=16,n_heads=2,n_layers=1,ff_dim=32,dropout=0.0,max_sequence_length=16,batch_size=2,epochs=2,patience=2,shuffle_buffer_size=2,device="cpu",resume_from=output/"invalid_epoch.pt")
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