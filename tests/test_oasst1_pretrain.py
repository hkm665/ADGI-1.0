import unittest, json, tempfile
from pathlib import Path
from scripts.run_oasst1_2layer_pretrain import is_usable, collect_tree, _cap_tree_ids, _cap_tree_ids_stratified, document_repeat_count, mark_manifest_training_complete

class OASST1PretrainTests(unittest.TestCase):
    def node(self, **kw):
        row={"message_id":"m1","role":"assistant","lang":"zh","text":"你好，世界",
             "deleted":False,"review_result":True,"synthetic":False,"labels":{},"replies":[]}
        row.update(kw); return row
    def test_tree_cap_is_deterministic_and_partition_specific(self):
        ids=[f"tree-{i}" for i in range(20)]
        a=_cap_tree_ids(ids,6,17,"train")
        self.assertEqual(a,_cap_tree_ids(list(reversed(ids)),6,17,"train"))
        self.assertEqual(len(a),6)
        self.assertNotEqual(a,_cap_tree_ids(ids,6,17,"validation"))
    def test_tree_cap_stratifies_rare_languages_without_splitting_trees(self):
        trees={}
        for i in range(80):
            trees[f"tree-{i}"]={"zh":[("z","assistant","中文")] if i<20 else [],
                               "en":[("e","assistant","English")] if i>=10 else []}
        ids=list(trees)
        selected=_cap_tree_ids_stratified(ids,trees,20,17,"train")
        self.assertEqual(len(selected),20)
        self.assertGreaterEqual(sum(bool(trees[x]["zh"]) for x in selected),10)
        self.assertGreaterEqual(sum(bool(trees[x]["en"]) for x in selected),10)
        self.assertEqual(selected,_cap_tree_ids_stratified(list(reversed(ids)),trees,20,17,"train"))
    def test_zh_oversampling_applies_to_training_only(self):
        self.assertEqual(document_repeat_count("train","zh",4),4)
        self.assertEqual(document_repeat_count("validation","zh",4),1)
        self.assertEqual(document_repeat_count("train","en",4),1)
        self.assertEqual(document_repeat_count("validation","en",4),1)
        with self.assertRaisesRegex(ValueError,"positive integer"):
            document_repeat_count("train","zh",0)
    def test_manifest_records_completed_training_and_artifact_digests(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            manifest_path=root/"manifest.json"
            report_path=root/"pretraining-report.json"
            checkpoint_path=root/"checkpoint.pt"
            samples_path=root/"heldout.jsonl"
            manifest_path.write_text(json.dumps({"training_status":"PRETRAINING_PENDING"}),encoding="utf-8")
            report_path.write_text(json.dumps({"completed_epochs":2,"global_step":9}),encoding="utf-8")
            checkpoint_path.write_bytes(b"checkpoint")
            samples_path.write_text('{"language":"zh"}\n',encoding="utf-8")
            report={"completed_epochs":2,"global_step":9}
            result=mark_manifest_training_complete(manifest_path,report_path,checkpoint_path,samples_path,report)
            self.assertEqual(result["training_status"],"COMPLETED")
            self.assertEqual(result["completed_epochs"],2)
            self.assertEqual(result["global_step"],9)
            self.assertEqual(len(result["checkpoint_sha256"]),64)
            self.assertEqual(len(result["pretraining_report_sha256"]),64)
            self.assertEqual(len(result["heldout_continuations_sha256"]),64)\n            self.assertTrue(manifest_path.read_text(encoding="utf-8").endswith("\\n"))

    def test_accepts_zh_and_en(self):
        self.assertTrue(is_usable(self.node()))
        self.assertTrue(is_usable(self.node(lang="en",text="Hello world")))
    def test_excludes_deleted_rejected_synthetic_and_pii(self):
        self.assertFalse(is_usable(self.node(deleted=True)))
        self.assertFalse(is_usable(self.node(review_result=False)))
        self.assertFalse(is_usable(self.node(synthetic=True)))
        self.assertFalse(is_usable(self.node(labels={"pii":{"value":1}})))
        self.assertFalse(is_usable(self.node(labels=[{"name":"pii","value":1}])))
    def test_collects_only_supported_languages_and_preserves_roles(self):
        root=self.node(message_id="u1",role="prompter",text="问题")
        root["replies"]=[self.node(message_id="a1",text="回答"),
                         self.node(message_id="a2",lang="fr",text="bonjour")]
        tid,rows=collect_tree({"message_tree_id":"tree-1","prompt":root})
        self.assertEqual(tid,"tree-1")
        self.assertEqual(rows["zh"],[("u1","user","问题"),("a1","assistant","回答")])
        self.assertEqual(rows["en"],[])
if __name__=="__main__": unittest.main()
