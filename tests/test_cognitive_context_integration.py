import unittest
try: import torch
except ImportError: torch=None
from adgi.native_transformer import NativeTransformerConfig,build_model
from adgi.cognitive_context import CognitiveContextItem,encode_cognitive_context
@unittest.skipIf(torch is None,"PyTorch optional dependency not installed")
class CognitiveContextIntegrationTests(unittest.TestCase):
 def test_context_prefix_integrates_and_is_not_lm_target(self):
  c=NativeTransformerConfig(vocab_size=260,d_model=32,n_layers=1,n_heads=4,n_kv_heads=2,d_ff=64,max_seq_len=512)
  m=build_model(c); e=encode_cognitive_context([CognitiveContextItem("task","分析员工流失","task:17","candidate"),CognitiveContextItem("evidence","离职率同比上升","report:4")])
  ctx=torch.tensor([e["input_ids"]]); typ=torch.tensor([e["type_ids"]]); x=torch.tensor([[1,20,21]])
  out=m(x,context_input_ids=ctx,context_type_ids=typ,labels=x)
  self.assertEqual(out["logits"].shape[1],ctx.shape[1]+x.shape[1]); self.assertTrue(torch.isfinite(out["loss"]).item())
  self.assertEqual(out["input_token_offset"],ctx.shape[1])
 def test_context_token_outside_vocab_rejected(self):
  m=build_model(NativeTransformerConfig(d_model=32,n_layers=1,n_heads=4,n_kv_heads=2,d_ff=64,max_seq_len=32))
  with self.assertRaises(ValueError): m(torch.tensor([[1,2]]),context_input_ids=torch.tensor([[999]]),context_type_ids=torch.tensor([[0]]))
 def test_invalid_context_channel_rejected(self):
  m=build_model(NativeTransformerConfig(d_model=32,n_layers=1,n_heads=4,n_kv_heads=2,d_ff=64,max_seq_len=32))
  with self.assertRaises(ValueError): m(torch.tensor([[1,2]]),context_input_ids=torch.tensor([[3]]),context_type_ids=torch.tensor([[9]]))
if __name__=="__main__": unittest.main()
