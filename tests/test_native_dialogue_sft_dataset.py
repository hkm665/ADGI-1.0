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
 def test_training_prompt_matches_the_shared_evaluation_renderer_exactly(self):
  from adgi.dialogue_prompt import render_prompt
  tok=ByteTokenizer()
  ex=DialogueExample("a","t","en",(("user","hello"),("assistant","hi there")))
  ds=DialogueSFTDataset([ex],tokenizer=tok,max_seq_len=128); row=ds.rows[0]
  labels=row["labels"].tolist(); first=labels.index(next(x for x in labels if x!=-100))
  train_prompt=row["input_ids"].tolist()[:first]
  eval_prompt=tok.encode(render_prompt(ex.turns[:-1]),add_bos=True)
  self.assertEqual(train_prompt,eval_prompt)
 def test_no_supervised_window_is_built_without_user_context(self):
  deep=DialogueExample("d","t3","en",(("user","why is the sky blue"),("assistant","z"*400)))
  ds=DialogueSFTDataset([deep],tokenizer=ByteTokenizer(),max_seq_len=128)
  self.assertGreater(len(ds),1)
  for row in ds.rows:
   labels=row["labels"].tolist(); first=labels.index(next(x for x in labels if x!=-100))
   prompt=ByteTokenizer().decode(row["input_ids"].tolist()[:first])
   self.assertIn("user:",prompt)
   self.assertIn("\nuser: why is the sky blue",prompt)
   self.assertIn("\nassistant:",prompt)
if __name__=="__main__": unittest.main()
