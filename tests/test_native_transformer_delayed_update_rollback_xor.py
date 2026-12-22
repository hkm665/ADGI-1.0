import unittest
from scripts.native_transformer_delayed_update_rollback_xor import make_xor_batch, XOR_MASKS

class XorTaskTests(unittest.TestCase):
    def test_batch_is_deterministic_and_well_formed(self):
        a=make_xor_batch(123,32); b=make_xor_batch(123,32)
        self.assertTrue((a["input_ids"]==b["input_ids"]).all())
        self.assertTrue((a["labels"]==b["labels"]).all())
        self.assertEqual(tuple(a["input_ids"].shape),(32,3))
    def test_all_operation_truth_tables(self):
        batch=make_xor_batch(456,4096)
        for op, value, target in batch["input_ids"].tolist():
            self.assertEqual(target,16+((value-16)^XOR_MASKS[op]))
            self.assertGreaterEqual(value,16); self.assertLessEqual(value,31)
            self.assertGreaterEqual(target,16); self.assertLessEqual(target,31)
    def test_labels_only_supervise_final_position(self):
        batch=make_xor_batch(789,8)
        self.assertTrue((batch["labels"][:,:2]==-100).all())
        self.assertTrue((batch["labels"][:,2]==batch["input_ids"][:,2]).all())

if __name__=="__main__":
    unittest.main()
