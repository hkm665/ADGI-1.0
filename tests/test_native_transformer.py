import unittest
try: import torch
except ImportError: torch=None
from adgi.native_transformer import ByteTokenizer,NativeTransformerConfig,build_model,count_parameters
@unittest.skipIf(torch is None,"PyTorch optional dependency not installed")
class NativeTransformerTests(unittest.TestCase):
 def config(self,**kw):
  v=dict(vocab_size=260,d_model=32,n_layers=2,n_heads=4,n_kv_heads=2,d_ff=64,max_seq_len=32,dropout=0.0); v.update(kw); return NativeTransformerConfig(**v)
 def test_forward_and_parameter_count(self):
  m=build_model(self.config()); x=torch.tensor([[1,10,11,12],[1,20,21,22]])
  self.assertEqual(tuple(m(x)["logits"].shape),(2,4,260)); self.assertGreater(count_parameters(m),0)
 def test_loss_backward_reaches_attention(self):
  m=build_model(self.config()); x=torch.tensor([[1,10,11,12,13]])
  loss=m(x,labels=x)["loss"]; self.assertTrue(torch.isfinite(loss).item()); loss.backward()
  grad=m.layers[0].attention.q_proj.weight.grad
  self.assertIsNotNone(grad); self.assertGreater(grad.abs().sum().item(),0)
 def test_causal_mask_blocks_future_leakage(self):
  torch.manual_seed(7); m=build_model(self.config()).eval()
  a=torch.tensor([[1,10,11,12]]); b=torch.tensor([[1,10,99,88]])
  with torch.no_grad(): ya=m(a)["logits"]; yb=m(b)["logits"]
  self.assertTrue(torch.allclose(ya[:,:2],yb[:,:2],atol=1e-5,rtol=1e-5))
 def test_kv_cache_matches_full_sequence_logits(self):
  torch.manual_seed(23); m=build_model(self.config()).eval()
  tokens=torch.tensor([[1,10,11,12,13]])
  with torch.no_grad():
   full=m(tokens)["logits"]
   prefill=m(tokens[:,:4],use_cache=True)
   self.assertEqual(len(prefill["past_key_values"]),len(m.layers))
   self.assertEqual(prefill["past_key_values"][0][0].shape[2],4)
   step=m(tokens[:,4:],past_key_values=prefill["past_key_values"],use_cache=True)
  self.assertTrue(torch.allclose(full[:,-1,:],step["logits"][:,-1,:],atol=1e-5,rtol=1e-5))

 def test_kv_cache_matches_full_sequence_with_cognitive_prefix(self):
  torch.manual_seed(29); m=build_model(self.config()).eval()
  context=torch.tensor([[31,32,33]])
  types=torch.tensor([[0,2,4]])
  tokens=torch.tensor([[1,10,11,12]])
  context_mask=torch.tensor([[1,1,1]])
  with torch.no_grad():
   full=m(tokens,context_input_ids=context,context_type_ids=types,
          context_attention_mask=context_mask)["logits"]
   prefill=m(tokens[:,:3],context_input_ids=context,context_type_ids=types,
             context_attention_mask=context_mask,use_cache=True)
   step=m(tokens[:,3:],past_key_values=prefill["past_key_values"],
          attention_mask=torch.ones((1,6),dtype=torch.long),use_cache=True)
  self.assertTrue(torch.allclose(full[:,-1,:],step["logits"][:,-1,:],atol=1e-5,rtol=1e-5))

 def test_kv_cache_rejects_context_reinjection(self):
  m=build_model(self.config()).eval()
  tokens=torch.tensor([[1,10,11]])
  context=torch.tensor([[31,32]])
  types=torch.tensor([[0,2]])
  with torch.no_grad():
   prefill=m(tokens[:,:2],context_input_ids=context,context_type_ids=types,use_cache=True)
   with self.assertRaisesRegex(ValueError,"only be supplied during cache prefill"):
    m(tokens[:,2:],context_input_ids=context,context_type_ids=types,
      past_key_values=prefill["past_key_values"],use_cache=True)

 def test_generate_is_bounded(self):
  m=build_model(self.config()).eval(); x=torch.tensor([[1,5,6]])
  self.assertEqual(tuple(m.generate(x,max_new_tokens=3).shape),(1,6))
 def test_generate_accepts_cognitive_context_and_respects_combined_window(self):
  m=build_model(self.config(max_seq_len=8)).eval()
  x=torch.tensor([[1,5,6,7,8,9,10]])
  context=torch.tensor([[20,21,22]])
  types=torch.tensor([[0,0,3]])
  mask=torch.tensor([[1,1,1]])
  result=m.generate(
   x,max_new_tokens=3,context_input_ids=context,
   context_type_ids=types,context_attention_mask=mask,
  )
  self.assertEqual(tuple(result.shape),(1,10))
  self.assertTrue(torch.equal(result[:,:7],x))
 def test_generate_rejects_context_that_consumes_entire_sequence_budget(self):
  m=build_model(self.config(max_seq_len=4))
  x=torch.tensor([[1,5]])
  context=torch.tensor([[20,21,22,23]])
  types=torch.tensor([[0,0,3,3]])
  with self.assertRaisesRegex(ValueError,"leave room"):
   m.generate(x,max_new_tokens=1,context_input_ids=context,context_type_ids=types)
 def test_generate_restores_training_mode(self):
  m=build_model(self.config()).train(); x=torch.tensor([[1,5,6]])
  m.generate(x,max_new_tokens=1)
  self.assertTrue(m.training)
 def test_padding_labels_are_ignored(self):
  torch.manual_seed(11); m=build_model(self.config()).eval()
  x=torch.tensor([[1,5,6,0]])
  mask=torch.tensor([[1,1,1,0]],dtype=torch.bool)
  labels=x.clone()
  labels[0,3]=37
  with torch.no_grad():
   a=m(x,labels=labels,attention_mask=mask)["loss"]
   labels[0,3]=99
   b=m(x,labels=labels,attention_mask=mask)["loss"]
  self.assertTrue(torch.allclose(a,b,atol=1e-7,rtol=1e-7))
 def test_tied_embeddings_share_parameters_after_initialization(self):
  m=build_model(self.config(tie_embeddings=True))
  self.assertIs(m.lm_head.weight,m.token_embedding.weight)
 def test_all_ignored_or_empty_shifted_targets_rejected(self):
  m=build_model(self.config())
  with self.assertRaises(ValueError): m(torch.tensor([[1]]),labels=torch.tensor([[1]]))
  with self.assertRaises(ValueError): m(torch.tensor([[1,2]]),labels=torch.tensor([[-100,-100]]))
 def test_byte_tokenizer_round_trip(self):
  t=ByteTokenizer(); s="ADGI 理解自然语言"; self.assertEqual(t.decode(t.encode(s)),s)
 def test_invalid_configuration_and_ids(self):
  with self.assertRaises(ValueError): self.config(d_model=31).validate()
  with self.assertRaises(ValueError): build_model(self.config())(torch.tensor([[1,999]]))
if __name__=="__main__": unittest.main()
