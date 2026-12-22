import tempfile, json, unittest
from pathlib import Path
from scripts.audit_delayed_rollback_batches import analyze, load_batch, BATCHES, canonical_sha

class PooledAuditTests(unittest.TestCase):
    def test_stratified_32_seed_analysis(self):
        def rows(ids,trigger,loss,acc):
            return [{"seed":s,"triggered":trigger,"loss":loss if trigger else 0.0,"accuracy":acc if trigger else 0.0,"always_loss":loss,"always_accuracy":acc} for s in sorted(ids)]
        result=analyze(rows(BATCHES["batch_1"],True,-.01,.01),rows(BATCHES["batch_2"],False,.02,-.01),1000)
        self.assertEqual(result["total_seed_count"],32)
        self.assertTrue(result["seed_ids_exact"])
        self.assertAlmostEqual(result["pooled_equal_batch_weight"]["mean_selective_minus_keep_loss"],-.005)
    def test_independent_audit_digest_must_match_raw(self):
        ids=sorted(BATCHES["batch_1"])
        payload={"seeds":[{"seed":s,"delayed_rollback":{"observed_update_255_validation_loss_delta":.1},"final_loss_delta_rollback_minus_keep":-.01,"final_accuracy_delta_rollback_minus_keep":.01} for s in ids],"rollback_exact_all":True,"same_update_256_batch_all":True}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/"raw.json").write_text(json.dumps(payload))
            (root/"audit.json").write_text(json.dumps({"audit":"independent_seed_level_paired_bootstrap","input_sha256_canonical_json":canonical_sha(payload)}))
            rows,meta=load_batch(root,BATCHES["batch_1"],"batch_1")
            self.assertEqual(len(rows),16); self.assertTrue(meta["independent_audit_digest_match"])
if __name__=="__main__": unittest.main()
