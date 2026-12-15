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
          attention_mask=torch.ones((1,7),dtype=torch.long),use_cache=True)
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

 def test_lcsi_zero_gate_preserves_baseline_and_state_is_causally_read(self):
  torch.manual_seed(101); m=build_model(self.config()).eval()
  tokens=torch.tensor([[1,10,11,12]])
  state=torch.randn(1,3,32)
  mask=torch.tensor([[True,True,False]])
  with torch.no_grad():
   baseline=m(tokens)["logits"]
   zero_gate=m(tokens,cognitive_state_vectors=state,cognitive_state_mask=mask)["logits"]
  self.assertTrue(torch.equal(baseline,zero_gate))
  with torch.no_grad():
   for layer in m.layers:
    layer.cognitive_state_proj.weight.normal_(mean=0.0,std=0.02)
    layer.cognitive_state_gate.fill_(0.4)
   changed=m(tokens,cognitive_state_vectors=state,cognitive_state_mask=mask)["logits"]
   masked_change=m(tokens,cognitive_state_vectors=state*torch.tensor([[[1.0],[1.0],[999.0]]]),cognitive_state_mask=mask)["logits"]
  self.assertFalse(torch.allclose(changed,baseline))
  self.assertTrue(torch.allclose(changed,masked_change,atol=1e-6,rtol=1e-6))

 def test_lcsi_zero_gate_has_gradient_path_into_gate_then_projection(self):
  torch.manual_seed(107); m=build_model(self.config())
  tokens=torch.tensor([[1,10,11,12]])
  state=torch.randn(1,3,32)
  loss=m(tokens,labels=tokens,cognitive_state_vectors=state)["loss"]
  loss.backward()
  gate=m.layers[0].cognitive_state_gate
  projection=m.layers[0].cognitive_state_proj.weight
  self.assertIsNotNone(gate.grad)
  self.assertGreater(gate.grad.abs().sum().item(),0.0)
  # At an identity-preserving zero gate, projection gradients are expected
  # to be zero on the first step, but the gate itself must be learnable.
  self.assertTrue(projection.grad is None or projection.grad.abs().sum().item()==0.0)
  with torch.no_grad():
   gate.fill_(0.1)
  m.zero_grad(set_to_none=True)
  m(tokens,labels=tokens,cognitive_state_vectors=state)["loss"].backward()
  self.assertIsNotNone(projection.grad)
  self.assertGreater(projection.grad.abs().sum().item(),0.0)

 def test_typed_context_encodes_to_masked_channel_vectors(self):
  m=build_model(self.config())
  ids=torch.tensor([[10,11,12,13,14]])
  types=torch.tensor([[0,0,2,2,2]])
  mask=torch.tensor([[True,True,True,False,True]])
  vectors,channel_mask=m.encode_cognitive_state(ids,types,state_attention_mask=mask)
  self.assertEqual(tuple(vectors.shape),(1,self.config().context_types,self.config().d_model))
  self.assertEqual(channel_mask.tolist(),[[True,False,True,False,False,False]])
  with self.assertRaisesRegex(ValueError,"must be boolean"):
   m.encode_cognitive_state(ids,types,state_attention_mask=mask.long())
 def test_typed_context_drives_lcsi_and_cached_generation(self):
  torch.manual_seed(131); m=build_model(self.config()).eval()
  for layer in m.layers:
   with torch.no_grad():
    layer.cognitive_state_gate.fill_(0.4)
  tokens=torch.tensor([[1,10,11,12]])
  state_ids=torch.tensor([[40,41,42]])
  state_types=torch.tensor([[0,2,2]])
  state_mask=torch.tensor([[True,True,True]])
  with torch.no_grad():
   baseline=m(tokens)["logits"]
   conditioned=m(tokens,cognitive_state_input_ids=state_ids,
                 cognitive_state_type_ids=state_types,
                 cognitive_state_attention_mask=state_mask)["logits"]
   prefill=m(tokens[:,:3],cognitive_state_input_ids=state_ids,
             cognitive_state_type_ids=state_types,
             cognitive_state_attention_mask=state_mask,use_cache=True)
   step=m(tokens[:,3:],past_key_values=prefill["past_key_values"],
          cognitive_state_input_ids=state_ids,cognitive_state_type_ids=state_types,
          cognitive_state_attention_mask=state_mask,use_cache=True)
   generated=m.generate(tokens[:,:2],max_new_tokens=2,
                        cognitive_state_input_ids=state_ids,
                        cognitive_state_type_ids=state_types,
                        cognitive_state_attention_mask=state_mask)
  self.assertFalse(torch.allclose(baseline,conditioned))
  self.assertTrue(torch.allclose(conditioned[:,-1],step["logits"][:,-1],atol=1e-5,rtol=1e-5))
  self.assertEqual(tuple(generated.shape),(1,4))
 def test_typed_context_empty_channels_are_exactly_inert(self):
  torch.manual_seed(137); m=build_model(self.config()).eval()
  for layer in m.layers:
   with torch.no_grad(): layer.cognitive_state_gate.fill_(0.8)
  tokens=torch.tensor([[1,10,11]])
  empty_ids=torch.tensor([[10,11]])
  empty_types=torch.tensor([[0,2]])
  empty_mask=torch.tensor([[False,False]])
  with torch.no_grad():
   baseline=m(tokens)["logits"]
   actual=m(tokens,cognitive_state_input_ids=empty_ids,
            cognitive_state_type_ids=empty_types,
            cognitive_state_attention_mask=empty_mask)["logits"]
  self.assertTrue(torch.equal(baseline,actual))
 def test_lcsi_cached_generation_matches_full_logits(self):
  torch.manual_seed(103); m=build_model(self.config()).eval()
  tokens=torch.tensor([[1,10,11,12]])
  state=torch.randn(1,2,32)
  with torch.no_grad():
   full=m(tokens,cognitive_state_vectors=state)["logits"]
   prefill=m(tokens[:,:3],cognitive_state_vectors=state,use_cache=True)
   step=m(tokens[:,3:],past_key_values=prefill["past_key_values"],
          cognitive_state_vectors=state,use_cache=True)
  self.assertTrue(torch.allclose(full[:,-1],step["logits"][:,-1],atol=1e-5,rtol=1e-5))

 def test_lcsi_cross_attention_zero_gate_masking_and_empty_state(self):
  torch.manual_seed(211); m=build_model(self.config()).eval()
  tokens=torch.tensor([[1,10,11,12]])
  state=torch.randn(1,3,32)
  mask=torch.tensor([[True,True,False]])
  with torch.no_grad():
   baseline=m(tokens)["logits"]
   initial=m(tokens,cognitive_state_vectors=state,cognitive_state_mask=mask,
             cognitive_state_mode="cross_attention")["logits"]
  self.assertTrue(torch.equal(baseline,initial))
  with torch.no_grad():
   for layer in m.layers:
    layer.cognitive_state_cross_gate.fill_(0.35)
   changed=m(tokens,cognitive_state_vectors=state,cognitive_state_mask=mask,
             cognitive_state_mode="cross_attention")["logits"]
   masked=m(tokens,cognitive_state_vectors=state*torch.tensor([[[1.0],[1.0],[999.0]]]),
            cognitive_state_mask=mask,cognitive_state_mode="cross_attention")["logits"]
   empty=m(tokens,cognitive_state_vectors=state,cognitive_state_mask=torch.zeros_like(mask),
           cognitive_state_mode="cross_attention")["logits"]
   empty_sequence=m(tokens,cognitive_state_vectors=torch.empty(1,0,32),
                    cognitive_state_mode="cross_attention")["logits"]
  self.assertFalse(torch.allclose(changed,baseline))
  self.assertTrue(torch.allclose(changed,masked,atol=1e-6,rtol=1e-6))
  self.assertTrue(torch.equal(empty,baseline))
  self.assertTrue(torch.equal(empty_sequence,baseline))

 def test_lcsi_cross_attention_cached_logits_match_full_sequence(self):
  torch.manual_seed(223); m=build_model(self.config()).eval()
  tokens=torch.tensor([[1,10,11,12]])
  state=torch.randn(1,3,32)
  mask=torch.tensor([[True,False,True]])
  with torch.no_grad():
   full=m(tokens,cognitive_state_vectors=state,cognitive_state_mask=mask,
          cognitive_state_mode="cross_attention")["logits"]
   prefill=m(tokens[:,:3],cognitive_state_vectors=state,cognitive_state_mask=mask,
             cognitive_state_mode="cross_attention",use_cache=True)
   step=m(tokens[:,3:],past_key_values=prefill["past_key_values"],
          cognitive_state_vectors=state,cognitive_state_mask=mask,
          cognitive_state_mode="cross_attention",use_cache=True)
  self.assertTrue(torch.allclose(full[:,-1],step["logits"][:,-1],atol=1e-5,rtol=1e-5))

 def test_lcsi_rejects_unknown_cross_attention_mode(self):
  m=build_model(self.config())
  with self.assertRaisesRegex(ValueError,"cognitive_state_mode"):
   m(torch.tensor([[1,10,11]]),cognitive_state_vectors=torch.randn(1,2,32),
     cognitive_state_mode="unknown")

 def test_lcsi_cross_attention_zero_gate_has_staged_gradient_path(self):
  torch.manual_seed(229); m=build_model(self.config())
  tokens=torch.tensor([[1,10,11,12]])
  state=torch.randn(1,3,32)
  loss=m(tokens,labels=tokens,cognitive_state_vectors=state,
         cognitive_state_mode="cross_attention")["loss"]
  loss.backward()
  layer=m.layers[0]
  self.assertIsNotNone(layer.cognitive_state_cross_gate.grad)
  self.assertGreater(layer.cognitive_state_cross_gate.grad.abs().sum().item(),0.0)
  with torch.no_grad():
   layer.cognitive_state_cross_gate.fill_(0.1)
  m.zero_grad(set_to_none=True)
  m(tokens,labels=tokens,cognitive_state_vectors=state,
    cognitive_state_mode="cross_attention")["loss"].backward()
  self.assertIsNotNone(layer.cognitive_state_cross_q.weight.grad)
  self.assertGreater(layer.cognitive_state_cross_q.weight.grad.abs().sum().item(),0.0)

 def test_lcsi_rejects_non_boolean_mask_and_dtype_mismatch(self):
  m=build_model(self.config())
  tokens=torch.tensor([[1,10,11]])
  state=torch.randn(1,2,32)
  with self.assertRaisesRegex(ValueError,"must be boolean"):
   m(tokens,cognitive_state_vectors=state,cognitive_state_mask=torch.tensor([[1,0]]))
  with self.assertRaisesRegex(ValueError,"dtype must match"):
   m(tokens,cognitive_state_vectors=state.double())
 def test_lcsi_rejects_malformed_or_nonfinite_state(self):
  m=build_model(self.config())
  tokens=torch.tensor([[1,10,11]])
  with self.assertRaisesRegex(ValueError,"d_model"):
   m(tokens,cognitive_state_vectors=torch.zeros(1,2,31))
  with self.assertRaisesRegex(ValueError,"finite"):
   bad=torch.full((1,2,32),float("nan"))
   with torch.no_grad():
    m.layers[0].cognitive_state_gate.fill_(1.0)
    m(tokens,cognitive_state_vectors=bad)

if __name__=="__main__": unittest.main()
