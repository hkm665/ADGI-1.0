import unittest
try: import torch
except ImportError: torch=None
from adgi.native_dialogue_sft_data import DialogueExample,DialogueSFTDataset,collate_dialogue_sft
from adgi.native_transformer import ByteTokenizer
@unittest.skipIf(torch is None,"PyTorch missing")
class DatasetTests(unittest.TestCase):
 def test_only_assistant_response_tokens_receive_loss_and_marker_is_present(self):
  ex=DialogueExample("a","t","en",(("user","hello"),("assistant","hi"),("user","next"),("assistant","answer")))
  ds=DialogueSFTDataset([ex],max_seq_len=128); row=ds[0]; first=int((row["labels"]!=-100).nonzero()[0])
  self.assertTrue(torch.all(row["labels"][:first]==-100)); self.assertGreater(int((row["labels"]!=-100).sum()),1)
  self.assertTrue(ByteTokenizer().decode(row["input_ids"][:first].tolist()).endswith("\nassistant:"))
  self.assertEqual(collate_dialogue_sft([row])["input_ids"].shape,row["input_ids"].unsqueeze(0).shape)
 def test_bounded_context_and_long_target_continuation(self):
  a=DialogueExample("a","t1","en",(("user","x"*300),("assistant","ok")))
  b=DialogueExample("b","t2","en",(("user","hi"),("assistant","y"*300)))
  ds=DialogueSFTDataset([a,b],max_seq_len=128)
  self.assertGreater(len(ds),1)
  self.assertEqual(ds.dropped_long_target_count,0)
  self.assertEqual(ds.segmented_target_count,1)
  self.assertEqual(ds.target_token_count,ds.supervised_target_token_count)
  self.assertTrue(all(row["input_ids"].numel()<=128 for row in ds.rows))
if __name__=="__main__": unittest.main()
