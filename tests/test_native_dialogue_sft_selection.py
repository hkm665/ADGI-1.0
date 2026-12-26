import unittest
import tempfile
from pathlib import Path

import torch
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_training import save_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.train_native_dialogue_sft import load_base_checkpoint
from adgi.native_dialogue_sft_data import DialogueExample
from scripts.train_native_dialogue_sft import select

class BilingualSelectionTests(unittest.TestCase):
 def test_limit_is_balanced_between_chinese_and_english(self):
  rows=[DialogueExample(f"{lang}{i}",f"tree-{lang}{i}",lang,(("user","q"),("assistant","a"))) for lang in ("zh","en") for i in range(10)]
  selected=select(rows,8,17)
  counts={lang:sum(x.language==lang for x in selected) for lang in ("zh","en")}
  self.assertEqual(counts,{"zh":4,"en":4})
  self.assertEqual(selected,select(rows,8,17))
 def test_missing_language_fails_closed(self):
  rows=[DialogueExample("e1","t1","en",(("user","q"),("assistant","a"))),DialogueExample("e2","t2","en",(("user","q"),("assistant","a")))]
  with self.assertRaisesRegex(ValueError,"both zh and en"): select(rows,2,17)

 def test_base_checkpoint_restores_matching_model_and_tokenizer(self):
  config=NativeTransformerConfig(vocab_size=260,d_model=32,n_layers=1,n_heads=4,n_kv_heads=2,d_ff=64,max_seq_len=64)
  model=build_model(config)
  expected_state={name:tensor.detach().clone() for name,tensor in model.state_dict().items()}
  tokenizer=ByteBPETokenizer()
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/"base.pt"
   save_native_checkpoint(path,model,tokenizer_metadata=tokenizer.to_metadata())
   restored_model,restored_config,restored_tokenizer,metadata,digest=load_base_checkpoint(path,"cpu",32)
   self.assertEqual(restored_config.to_dict(),config.to_dict())
   self.assertEqual(restored_tokenizer.to_metadata(),tokenizer.to_metadata())
   self.assertEqual(restored_model.config.vocab_size,config.vocab_size)
   for name,tensor in restored_model.state_dict().items():
    self.assertTrue(torch.equal(tensor,expected_state[name]),name)
   self.assertEqual(metadata["vocab_size"],tokenizer.vocab_size)
   self.assertEqual(len(digest),64)

 def test_base_checkpoint_rejects_file_replacement_during_load(self):
  from unittest.mock import patch
  config=NativeTransformerConfig(vocab_size=260,d_model=32,n_layers=1,n_heads=4,n_kv_heads=2,d_ff=64,max_seq_len=64)
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/"base.pt"
   save_native_checkpoint(path,build_model(config),tokenizer_metadata=ByteBPETokenizer().to_metadata())
   with patch("scripts.train_native_dialogue_sft.sha", side_effect=["a"*64,"b"*64]):
    with self.assertRaisesRegex(ValueError,"changed while it was being loaded"):
     load_base_checkpoint(path,"cpu",32)

 def test_base_checkpoint_rejects_sequence_length_beyond_model_limit(self):
  config=NativeTransformerConfig(vocab_size=260,d_model=32,n_layers=1,n_heads=4,n_kv_heads=2,d_ff=64,max_seq_len=64)
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/"base.pt"
   save_native_checkpoint(path,build_model(config),tokenizer_metadata=ByteBPETokenizer().to_metadata())
   with self.assertRaisesRegex(ValueError,"exceeds base checkpoint limit"):
    load_base_checkpoint(path,"cpu",128)

if __name__=="__main__": unittest.main()
