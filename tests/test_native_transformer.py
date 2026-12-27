import unittest
from unittest.mock import patch
try: import torch
except ImportError: torch=None
from adgi.native_transformer import ByteTokenizer,NativeTransformerConfig,build_model,count_parameters
@unittest.skipIf(torch is None,"PyTorch optional dependency not installed")
class NativeTransformerTests(unittest.TestCase):
 def config(self,**kw):
  v=dict(vocab_size=260,d_model=32,n_layers=2,n_heads=4,n_kv_heads=2,d_ff=64,max_seq_len=32,dropout=0.0); v.update(kw); return NativeTransformerConfig(**v)
 def test_adgi_80_layer_profile_is_explicit_and_keeps_bounded_active_window(self):
  config=NativeTransformerConfig.adgi_80l_profile()
  self.assertEqual(config.n_layers,80)
  self.assertEqual(config.max_seq_len,4096)
  self.assertEqual(config.max_position_embeddings,1_000_000)
  self.assertEqual(config.d_model,256)
  self.assertEqual(config.ffn_type,"swiglu")
  self.assertEqual(NativeTransformerConfig().n_layers,12)
  custom=NativeTransformerConfig.adgi_80l_profile(max_seq_len=8192,n_layers=80)
  self.assertEqual(custom.max_seq_len,8192)

 def test_config_rejects_non_integer_dimensions_and_invalid_numeric_settings(self):
  invalid_dimensions = (
   {"n_layers": 12.0},
   {"d_model": True},
   {"max_seq_len": 32.5},
   {"context_types": 6.0},
  )
  for overrides in invalid_dimensions:
   with self.subTest(overrides=overrides):
    with self.assertRaisesRegex(ValueError, "positive integer"):
     self.config(**overrides).validate()
  invalid_numeric = (
   {"norm_eps": 0.0},
   {"norm_eps": float("nan")},
   {"rope_theta": float("inf")},
   {"dropout": float("nan")},
   {"tie_embeddings": "false"},
  )
  for overrides in invalid_numeric:
   with self.subTest(overrides=overrides):
    with self.assertRaises(ValueError):
     self.config(**overrides).validate()

 def test_rope_absolute_positions_can_exceed_active_window(self):
  model=build_model(self.config(max_seq_len=8,max_position_embeddings=8192)).eval()
  hidden=model.token_embedding(torch.tensor([[1,10,11,12,13,14,15,16]]))
  positions=torch.arange(4096,4104,dtype=torch.long)
  with torch.no_grad():
   result=model.forward_layer_range(hidden,layer_start=0,layer_end=2,position_ids=positions)
  self.assertTrue(torch.isfinite(result["hidden_states"]).all())
  with self.assertRaisesRegex(ValueError,"max_position_embeddings"):
   model.forward_layer_range(hidden,layer_start=0,layer_end=2,position_ids=torch.arange(8192,8200))

 def test_80_layer_profile_builds_an_actual_80_block_stack(self):
  config=NativeTransformerConfig.adgi_80l_profile(
   vocab_size=260,d_model=32,n_heads=4,n_kv_heads=2,d_ff=64,
   max_seq_len=8,dropout=0.0
  )
  model=build_model(config)
  self.assertEqual(len(model.layers),80)
  self.assertEqual(model.config.n_layers,80)

 def test_rope_executes_at_600k_absolute_position_without_truncation(self):
  model=build_model(self.config(max_seq_len=8,max_position_embeddings=614401)).eval()
  tokens=torch.tensor([[10]])
  with torch.no_grad():
   output=model(tokens,position_ids=torch.tensor([614400]))
  self.assertTrue(torch.isfinite(output["logits"]).all().item())
  with self.assertRaisesRegex(ValueError,"max_position_embeddings"):
   model(tokens,position_ids=torch.tensor([614401]))

 def test_position_capacity_must_cover_active_sequence_window(self):
  with self.assertRaisesRegex(ValueError,"max_position_embeddings must be >= max_seq_len"):
   self.config(max_seq_len=64,max_position_embeddings=32).validate()
  self.assertEqual(self.config(max_seq_len=64,max_position_embeddings=128).max_position_embeddings,128)

 def test_moe_is_opt_in_and_default_ffn_remains_dense(self):
  dense=build_model(self.config())
  self.assertEqual(self.config().ffn_type,"swiglu")
  self.assertFalse(any("experts." in name for name,_ in dense.named_parameters()))
  moe=build_model(self.config(ffn_type="moe",moe_num_experts=3,moe_top_k=1))
  self.assertTrue(any("feed_forward.experts." in name for name,_ in moe.named_parameters()))

 def test_moe_native_forward_reports_separate_aux_loss_and_routes_only_valid_tokens(self):
  torch.manual_seed(131)
  m=build_model(self.config(ffn_type="moe",moe_num_experts=3,moe_top_k=1)).train()
  tokens=torch.tensor([[1,10,11,12,13]])
  mask=torch.tensor([[1,1,1,1,0]])
  output=m(tokens,labels=tokens,attention_mask=mask)
  self.assertTrue(torch.isfinite(output["loss"]).item())
  self.assertTrue(torch.isfinite(output["language_model_loss"]).item())
  self.assertTrue(torch.isfinite(output["moe_aux_loss"]).item())
  self.assertGreater(output["moe_aux_loss"].item(),0.0)
  self.assertEqual(len(output["moe_router_stats"]),len(m.layers))
  self.assertTrue(all(item["routed_token_count"]==4 for item in output["moe_router_stats"]))
  output["language_model_loss"].backward()
  router_grad=m.layers[0].feed_forward.router.weight.grad
  self.assertIsNotNone(router_grad)
  self.assertGreater(router_grad.abs().sum().item(),0.0)

 def test_moe_cached_generation_matches_full_forward_logits(self):
  torch.manual_seed(137)
  m=build_model(self.config(ffn_type="moe",moe_num_experts=3,moe_top_k=2)).eval()
  tokens=torch.tensor([[1,10,11,12,13]])
  with torch.no_grad():
   full=m(tokens)["logits"]
   prefill=m(tokens[:,:4],use_cache=True)
   step=m(tokens[:,4:],past_key_values=prefill["past_key_values"],
          attention_mask=torch.ones((1,5),dtype=torch.long),use_cache=True)
  self.assertTrue(torch.allclose(full[:,-1],step["logits"][:,-1],atol=1e-5,rtol=1e-5))
  generated=m.generate(tokens[:,:2],max_new_tokens=2)
  self.assertEqual(tuple(generated.shape),(1,4))

 def test_moe_config_rejects_invalid_expert_settings(self):
  with self.assertRaisesRegex(ValueError,"ffn_type"):
   self.config(ffn_type="dense").validate()
  with self.assertRaisesRegex(ValueError,"cannot exceed"):
   self.config(ffn_type="moe",moe_num_experts=2,moe_top_k=3).validate()
  with self.assertRaisesRegex(ValueError,"finite and non-negative"):
   self.config(ffn_type="moe",moe_aux_loss_coefficient=float("nan")).validate()

 def test_hidden_state_only_path_skips_vocabulary_projection(self):
  torch.manual_seed(41); m=build_model(self.config()).eval()
  tokens=torch.tensor([[1,10,11,12]])
  calls=[]
  handle=m.lm_head.register_forward_hook(lambda module,args,output: calls.append(tuple(output.shape)))
  with torch.no_grad():
   full=m(tokens,return_hidden_states=True)
   hidden_only=m(tokens,return_hidden_states=True,compute_logits=False)
  handle.remove()
  self.assertIn("logits",full)
  self.assertNotIn("logits",hidden_only)
  self.assertIn("hidden_states",hidden_only)
  self.assertTrue(torch.allclose(full["hidden_states"],hidden_only["hidden_states"],atol=0.0,rtol=0.0))
  self.assertEqual(calls,[(1,4,260)])
  with self.assertRaisesRegex(ValueError,"labels require compute_logits=True"):
   m(tokens,labels=tokens,compute_logits=False)

 def test_layer_ranges_reproduce_full_forward_and_final_norm(self):
  torch.manual_seed(211)
  m=build_model(self.config()).eval()
  tokens=torch.tensor([[1,10,11,12,13],[1,20,21,22,23]])
  mask=torch.tensor([[1,1,1,1,1],[1,1,1,0,0]],dtype=torch.bool)
  with torch.no_grad():
   full=m(tokens,attention_mask=mask,return_hidden_states=True)["hidden_states"]
   embedded=m.token_embedding(tokens)
   first=m.forward_layer_range(embedded,layer_start=0,layer_end=1,attention_mask=mask)
   self.assertFalse(first["is_final_range"])
   self.assertEqual(first["executed_layers"],1)
   second=m.forward_layer_range(first["hidden_states"],layer_start=1,layer_end=2,attention_mask=mask)
  self.assertTrue(second["is_final_range"])
  self.assertTrue(torch.allclose(full,second["hidden_states"],atol=1e-6,rtol=1e-6))

 def test_layer_range_rejects_invalid_bounds_and_hidden_contract(self):
  m=build_model(self.config()).eval()
  hidden=m.token_embedding(torch.tensor([[1,10,11]]))
  for start,end in ((-1,1),(0,0),(1,3),(True,1)):
   with self.assertRaises(ValueError):
    m.forward_layer_range(hidden,layer_start=start,layer_end=end)
  with self.assertRaisesRegex(ValueError,"width"):
   m.forward_layer_range(torch.zeros(1,3,16),layer_start=0,layer_end=1)

 def test_layer_ranges_preserve_gradient_across_exchange_boundaries(self):
  torch.manual_seed(223)
  m=build_model(self.config(enable_lcsi=True)).train()
  tokens=torch.tensor([[1,10,11,12,13,14]])
  hidden=m.token_embedding(tokens)
  first=m.forward_layer_range(hidden,layer_start=0,layer_end=1)["hidden_states"]
  # A differentiable request-local state read is injected at the stage boundary.
  state=torch.randn(1,3,self.config().d_model,requires_grad=True)
  with torch.no_grad():
   m.layers[1].cognitive_state_cross_gate.fill_(0.25)
  second=m.forward_layer_range(
   first,layer_start=1,layer_end=2,
   cognitive_state_vectors=state,cognitive_state_mode="cross_attention",
  )["hidden_states"]
  second.square().mean().backward()
  self.assertIsNotNone(m.token_embedding.weight.grad)
  self.assertGreater(m.token_embedding.weight.grad.abs().sum().item(),0.0)
  self.assertIsNotNone(state.grad)
  self.assertGreater(state.grad.abs().sum().item(),0.0)
  self.assertIsNotNone(m.layers[0].attention.q_proj.weight.grad)
  self.assertIsNotNone(m.layers[1].cognitive_state_cross_q.weight.grad)

 def test_layer_range_preserves_moe_auxiliary_loss_and_router_stats(self):
  m=build_model(self.config(ffn_type="moe",moe_num_experts=3,moe_top_k=1)).train()
  hidden=m.token_embedding(torch.tensor([[1,10,11,12]]))
  first=m.forward_layer_range(hidden,layer_start=0,layer_end=1)
  second=m.forward_layer_range(first["hidden_states"],layer_start=1,layer_end=2)
  self.assertTrue(torch.isfinite(first["moe_aux_loss"]).item())
  self.assertTrue(torch.isfinite(second["moe_aux_loss"]).item())
  self.assertEqual(len(first["moe_router_stats"]),1)
  self.assertEqual(len(second["moe_router_stats"]),1)
  (first["moe_aux_loss"]+second["moe_aux_loss"]).backward()
  for layer in m.layers:
   self.assertIsNotNone(layer.feed_forward.router.weight.grad)

 def test_absolute_rope_positions_are_independent_of_cache_append_offset(self):
  torch.manual_seed(227)
  m=build_model(self.config()).eval()
  tokens=torch.tensor([[1,10,11,12],[1,20,21,22]])
  # Non-uniform gaps change relative rotary distances; a uniform shift
  # alone is intentionally invariant under standard RoPE.
  positions=torch.tensor([[4,5,9,10],[12,13,20,21]],dtype=torch.long)
  with torch.no_grad():
   batched=m(tokens,position_ids=positions)["logits"]
   first=m(tokens[:1],position_ids=positions[:1].reshape(-1))["logits"]
   second=m(tokens[1:],position_ids=positions[1:].reshape(-1))["logits"]
   default=m(tokens)["logits"]
  self.assertTrue(torch.allclose(batched[:1],first,atol=1e-6,rtol=1e-6))
  self.assertTrue(torch.allclose(batched[1:],second,atol=1e-6,rtol=1e-6))
  self.assertFalse(torch.allclose(batched,default,atol=1e-6,rtol=1e-6))

 def test_layer_range_accepts_chunk_global_absolute_positions(self):
  torch.manual_seed(229)
  m=build_model(self.config()).eval()
  tokens=torch.tensor([[1,10,11,12]])
  positions=torch.arange(8,12,dtype=torch.long)
  with torch.no_grad():
   embedded=m.token_embedding(tokens)
   full=m(tokens,position_ids=positions,return_hidden_states=True)["hidden_states"]
   staged=m.forward_layer_range(
    embedded,layer_start=0,layer_end=2,position_ids=positions
   )["hidden_states"]
  self.assertTrue(torch.allclose(full,staged,atol=1e-6,rtol=1e-6))
  with self.assertRaisesRegex(ValueError,"position_ids"):
   m.forward_layer_range(embedded,layer_start=0,layer_end=1,position_ids=torch.arange(3))

 def test_forward_and_parameter_count(self):
  m=build_model(self.config()); x=torch.tensor([[1,10,11,12],[1,20,21,22]])
  self.assertEqual(tuple(m(x)["logits"].shape),(2,4,260)); self.assertGreater(count_parameters(m),0)
 def test_loss_backward_reaches_attention(self):
  m=build_model(self.config()); x=torch.tensor([[1,10,11,12,13]])
  loss=m(x,labels=x)["loss"]; self.assertTrue(torch.isfinite(loss).item()); loss.backward()
  grad=m.layers[0].attention.q_proj.weight.grad
  self.assertIsNotNone(grad); self.assertGreater(grad.abs().sum().item(),0)
 def test_12_layer_bootstrap_backpropagates_and_updates_every_block(self):
  torch.manual_seed(241)
  config=self.config(n_layers=12,d_model=128,d_ff=352)
  model=build_model(config).train()
  tokens=torch.tensor([[1,10,11,12,13,14,15,16]])
  labels=tokens.clone()
  optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=0.0)
  before=[
   (layer.attention.q_proj.weight.detach().clone(),
    layer.feed_forward.down_proj.weight.detach().clone())
   for layer in model.layers
  ]
  output=model(tokens,labels=labels)
  loss=output["loss"]
  self.assertTrue(torch.isfinite(loss).item())
  loss.backward()
  self.assertIsNotNone(model.token_embedding.weight.grad)
  self.assertGreater(model.token_embedding.weight.grad.abs().sum().item(),0.0)
  self.assertIsNotNone(model.final_norm.weight.grad)
  for index,layer in enumerate(model.layers):
   with self.subTest(layer=index):
    for parameter in (
     layer.attention.q_proj.weight,
     layer.attention.o_proj.weight,
     layer.feed_forward.gate_proj.weight,
     layer.feed_forward.up_proj.weight,
     layer.feed_forward.down_proj.weight,
    ):
     self.assertIsNotNone(parameter.grad)
     self.assertTrue(torch.isfinite(parameter.grad).all().item())
     self.assertGreater(parameter.grad.abs().sum().item(),0.0)
  optimizer.step()
  for index,layer in enumerate(model.layers):
   with self.subTest(updated_layer=index):
    self.assertFalse(torch.equal(before[index][0],layer.attention.q_proj.weight.detach()))
    self.assertFalse(torch.equal(before[index][1],layer.feed_forward.down_proj.weight.detach()))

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

 def test_context_prefix_position_ids_cover_combined_sequence_and_cache_parity(self):
  torch.manual_seed(1307)
  model=build_model(self.config(max_seq_len=16,max_position_embeddings=32)).eval()
  context=torch.tensor([[31,32,33],[31,32,33]])
  types=torch.tensor([[0,2,4],[0,2,4]])
  tokens=torch.tensor([[1,10,11,12],[1,20,21,22]])
  combined_positions=torch.arange(7,dtype=torch.long)
  batched_positions=combined_positions.unsqueeze(0).expand(2,-1).clone()
  with torch.no_grad():
   one_dimensional=model(
    tokens,context_input_ids=context,context_type_ids=types,
    position_ids=combined_positions,return_hidden_states=True,
   )["hidden_states"]
   batched=model(
    tokens,context_input_ids=context,context_type_ids=types,
    position_ids=batched_positions,return_hidden_states=True,
   )["hidden_states"]
  self.assertTrue(torch.allclose(one_dimensional,batched,atol=1e-6,rtol=1e-6))

  # A 2D position tensor must preserve genuinely different coordinates per row,
  # not merely accept a broadcast copy of the same 1D positions.
  row_positions=torch.tensor([
   [0,1,2,3,4,5,6],
   [1,3,5,7,9,11,13],
  ],dtype=torch.long)
  with torch.no_grad():
   row_batched=model(
    tokens,context_input_ids=context,context_type_ids=types,
    position_ids=row_positions,return_hidden_states=True,
   )["hidden_states"]
   row_individual=torch.cat([
    model(
     tokens[row:row+1],context_input_ids=context[row:row+1],
     context_type_ids=types[row:row+1],position_ids=row_positions[row],
     return_hidden_states=True,
    )["hidden_states"]
    for row in range(2)
   ],dim=0)
  self.assertTrue(torch.allclose(row_batched,row_individual,atol=1e-6,rtol=1e-6))

  with self.assertRaisesRegex(ValueError,"max_position_embeddings"):
   model(
    tokens,context_input_ids=context,context_type_ids=types,
    position_ids=torch.tensor([0,1,2,3,4,5,32]),
   )

  with self.assertRaisesRegex(ValueError,"combined context/input sequence"):
   model(
    tokens,context_input_ids=context,context_type_ids=types,
    position_ids=torch.arange(tokens.shape[1]),
   )

  with torch.no_grad():
   full=model(
    tokens,context_input_ids=context,context_type_ids=types,
    position_ids=combined_positions,
   )["logits"]
   prefill=model(
    tokens[:,:3],context_input_ids=context,context_type_ids=types,
    position_ids=torch.arange(6),use_cache=True,
   )
   step=model(
    tokens[:,3:],past_key_values=prefill["past_key_values"],
    attention_mask=torch.ones((2,7),dtype=torch.long),use_cache=True,
   )
  self.assertTrue(torch.allclose(
   full[:,-1,:],step["logits"][:,-1,:],atol=1e-5,rtol=1e-5,
  ))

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

 def test_generate_keeps_each_batch_row_stopped_after_eos(self):
  model=build_model(self.config()).eval()
  input_ids=torch.tensor([[1,5,6],[1,7,8]],dtype=torch.long)
  eos=self.config().vocab_size-1
  calls={"count":0}
  def fake_forward(current_ids,*,past_key_values=None,use_cache=False,**kwargs):
   batch,sequence=current_ids.shape
   past_length=0 if past_key_values is None else past_key_values[0][0].shape[2]
   logits=torch.full((batch,sequence,self.config().vocab_size),-100.0)
   if calls["count"]==0:
    logits[0,-1,eos]=100.0
    logits[1,-1,5]=100.0
   else:
    logits[0,-1,6]=100.0
    logits[1,-1,eos]=100.0
   calls["count"]+=1
   key=torch.zeros((batch,self.config().n_kv_heads,past_length+sequence,self.config().d_model//self.config().n_heads))
   return {"logits":logits,"past_key_values":((key,key),)}
  with patch.object(model,"forward",side_effect=fake_forward):
   output=model.generate(input_ids,max_new_tokens=3,eos_token_id=eos)
  self.assertEqual(output[0,-2:].tolist(),[eos,eos])
  self.assertEqual(output[1,-2:].tolist(),[5,eos])

 def test_generate_is_bounded(self):
  m=build_model(self.config()).eval(); x=torch.tensor([[1,5,6]])
  self.assertEqual(tuple(m.generate(x,max_new_tokens=3).shape),(1,6))
 def test_byte_tokenizer_rejects_invalid_scalar_types_and_token_ids(self):
  tokenizer=ByteTokenizer()
  with self.assertRaises(TypeError):
   tokenizer.encode("text",add_bos=1)
  with self.assertRaises(TypeError):
   tokenizer.decode([4.5])
  with self.assertRaises(TypeError):
   tokenizer.decode([True])
  with self.assertRaises(ValueError):
   tokenizer.decode([-1])
  with self.assertRaises(ValueError):
   tokenizer.decode([tokenizer.vocab_size])
  with self.assertRaises(UnicodeDecodeError):
   tokenizer.decode([4+0xE4],errors="strict")
  self.assertIn("\ufffd",tokenizer.decode([4+0xE4]))

 def test_generate_rejects_invalid_scalar_types_and_token_ids(self):
  m=build_model(self.config()).eval(); x=torch.tensor([[1,5,6]])
  with self.assertRaisesRegex(ValueError,"non-negative integer"):
   m.generate(x,max_new_tokens=1.5)
  with self.assertRaisesRegex(ValueError,"non-negative integer"):
   m.generate(x,max_new_tokens=True)
  with self.assertRaisesRegex(ValueError,"temperature"):
   m.generate(x,max_new_tokens=1,temperature=True)
  with self.assertRaisesRegex(ValueError,"top_p"):
   m.generate(x,max_new_tokens=1,top_p=True)
  with self.assertRaisesRegex(ValueError,"eos_token_id"):
   m.generate(x,max_new_tokens=1,eos_token_id=1.5)
  with self.assertRaisesRegex(ValueError,"eos_token_id"):
   m.generate(x,max_new_tokens=1,eos_token_id=self.config().vocab_size)
  with self.assertRaisesRegex(TypeError,"integer tensor dtype"):
   m.generate(x.float(),max_new_tokens=1)
  with self.assertRaisesRegex(ValueError,"outside the model vocabulary"):
   m.generate(torch.tensor([[1,self.config().vocab_size]]),max_new_tokens=1)

 def test_generate_runs_without_autograd_graph(self):
  model=build_model(self.config()).eval()
  grad_modes=[]
  handle=model.register_forward_pre_hook(
   lambda module,args: grad_modes.append(torch.is_grad_enabled())
  )
  try:
   model.generate(torch.tensor([[1,5,6]]),max_new_tokens=2)
  finally:
   handle.remove()
  self.assertTrue(grad_modes)
  self.assertFalse(any(grad_modes))

 def test_generate_crosses_sliding_window_without_stalling(self):
  torch.manual_seed(239)
  m=build_model(self.config(max_seq_len=8)).eval()
  prompt=torch.tensor([[1,5,6,7]])
  result=m.generate(prompt,max_new_tokens=8)
  self.assertEqual(tuple(result.shape),(1,12))
  self.assertTrue(torch.equal(result[:,:4],prompt))

 def test_generate_crosses_sliding_window_with_cognitive_context(self):
  torch.manual_seed(241)
  m=build_model(self.config(max_seq_len=8)).eval()
  prompt=torch.tensor([[1,5,6,7]])
  context=torch.tensor([[20,21]])
  types=torch.tensor([[0,3]])
  mask=torch.ones_like(context)
  result=m.generate(
   prompt,max_new_tokens=8,context_input_ids=context,
   context_type_ids=types,context_attention_mask=mask,
  )
  self.assertEqual(tuple(result.shape),(1,12))
  self.assertTrue(torch.equal(result[:,:4],prompt))

 def test_generate_accepts_cognitive_context_and_respects_combined_window(self):
  m=build_model(self.config(max_seq_len=8)).eval()
  # Context consumes three positions, leaving five text positions in the
  # eight-position active window. Keep the prompt inside that combined budget.
  x=torch.tensor([[1,5,6,7,8]])
  context=torch.tensor([[20,21,22]])
  types=torch.tensor([[0,0,3]])
  mask=torch.tensor([[1,1,1]])
  result=m.generate(
   x,max_new_tokens=3,context_input_ids=context,
   context_type_ids=types,context_attention_mask=mask,
  )
  self.assertEqual(tuple(result.shape),(1,8))
  self.assertTrue(torch.equal(result[:,:5],x))
 def test_generate_rejects_overlong_prompt_instead_of_silently_truncating(self):
  m=build_model(self.config(max_seq_len=4))
  overlong=torch.tensor([[1,5,6,7,8]])
  with self.assertRaisesRegex(ValueError,"truncate it explicitly"):
   m.generate(overlong,max_new_tokens=1)
  context=torch.tensor([[4,5]])
  types=torch.zeros_like(context)
  with self.assertRaisesRegex(ValueError,"available text window"):
   m.generate(torch.tensor([[1,5,6]]),max_new_tokens=1,context_input_ids=context,context_type_ids=types)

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
  with self.assertRaises(ValueError): self.config(enable_lcsi=1).validate()
  with self.assertRaises(ValueError): build_model(self.config())(torch.tensor([[1,999]]))

 def test_forward_rejects_malformed_ids_labels_and_masks(self):
  m=build_model(self.config())
  with self.assertRaisesRegex(TypeError,"integer tensor dtype"):
   m(torch.tensor([[1.0,2.0]]))
  with self.assertRaisesRegex(TypeError,"labels must be a torch.int64"):
   m(torch.tensor([[1,2]]),labels=torch.tensor([[1.0,2.0]]))
  with self.assertRaisesRegex(ValueError,"zero/one values"):
   m(torch.tensor([[1,2]]),attention_mask=torch.tensor([[1,2]]))
  with self.assertRaisesRegex(ValueError,"valid vocabulary token IDs"):
   m(torch.tensor([[1,2]]),labels=torch.tensor([[1,999]]))
  with self.assertRaisesRegex(ValueError,"valid vocabulary token IDs"):
   m(torch.tensor([[1,2]]),labels=torch.tensor([[1,-1]]))
  with self.assertRaisesRegex(ValueError,"finite zero/one values"):
   m(
    torch.tensor([[1,2]]),
    context_input_ids=torch.tensor([[3,4]]),
    context_type_ids=torch.tensor([[0,1]]),
    context_attention_mask=torch.tensor([[1.0,float("nan")]]),
   )
  lcsi=build_model(self.config(enable_lcsi=True))
  state=torch.zeros(1,2,32); state[0,0,0]=float("nan")
  with self.assertRaisesRegex(ValueError,"finite values"):
   lcsi(torch.tensor([[1,2]]),cognitive_state_vectors=state)

 def test_lcsi_is_absent_from_default_model_and_requires_explicit_opt_in(self):
  model=build_model(self.config())
  self.assertFalse(any("cognitive_state_" in name for name,_ in model.named_parameters()))
  with self.assertRaisesRegex(ValueError,"enable_lcsi=True"):
   model(torch.tensor([[1,10,11]]),cognitive_state_vectors=torch.zeros(1,2,32))

 def test_lcsi_typed_record_encoder_uses_shared_embeddings_and_masks_padding(self):
  torch.manual_seed(109); m=build_model(self.config(enable_lcsi=True))
  ids=torch.tensor([[[1,10,11],[1,20,21]]])
  types=torch.tensor([[[0,0,0],[2,2,2]]])
  mask=torch.tensor([[[1,1,0],[1,1,0]]])
  vectors,record_mask=m.encode_cognitive_state_records(ids,types,mask)
  changed_ids=ids.clone(); changed_ids[0,0,2]=99
  changed_vectors,changed_record_mask=m.encode_cognitive_state_records(changed_ids,types,mask)
  self.assertEqual(tuple(vectors.shape),(1,2,32))
  self.assertTrue(torch.equal(record_mask,torch.tensor([[True,True]])))
  self.assertTrue(torch.equal(record_mask,changed_record_mask))
  self.assertTrue(torch.allclose(vectors,changed_vectors,atol=0.0,rtol=0.0))
  changed_types=types.clone(); changed_types[0,0,:]=1
  typed_vectors,_=m.encode_cognitive_state_records(ids,changed_types,mask)
  self.assertFalse(torch.allclose(vectors,typed_vectors))
  vectors.sum().backward()
  self.assertIsNotNone(m.token_embedding.weight.grad)
  self.assertGreater(m.token_embedding.weight.grad.abs().sum().item(),0.0)
  self.assertIsNotNone(m.context_type_embedding.weight.grad)
  self.assertGreater(m.context_type_embedding.weight.grad.abs().sum().item(),0.0)

 def test_lcsi_typed_record_encoder_handles_all_masked_records(self):
  m=build_model(self.config(enable_lcsi=True))
  ids=torch.tensor([[[1,2],[3,4]]])
  types=torch.zeros_like(ids)
  mask=torch.zeros_like(ids)
  vectors,record_mask=m.encode_cognitive_state_records(ids,types,mask)
  self.assertTrue(torch.equal(vectors,torch.zeros_like(vectors)))
  self.assertFalse(record_mask.any().item())

 def test_lcsi_typed_record_encoder_rejects_bad_shapes_ids_and_masks(self):
  m=build_model(self.config(enable_lcsi=True))
  ids=torch.tensor([[[1,2]]]); types=torch.tensor([[[0,0]]]); mask=torch.tensor([[[1,2]]])
  with self.assertRaisesRegex(ValueError,"zero/one"):
   m.encode_cognitive_state_records(ids,types,mask)
  with self.assertRaisesRegex(ValueError,"type ID"):
   m.encode_cognitive_state_records(ids,torch.tensor([[[0,99]]]),torch.ones_like(mask))
  with self.assertRaisesRegex(ValueError,"share"):
   m.encode_cognitive_state_records(ids,types,torch.ones(1,1,3,dtype=torch.long))
  with self.assertRaisesRegex(TypeError,"int32 or int64"):
   m.encode_cognitive_state_records(ids.to(torch.int16),types,torch.ones_like(mask))
  with self.assertRaisesRegex(TypeError,"int32 or int64"):
   m.encode_cognitive_state_records(ids,types.to(torch.int16),torch.ones_like(mask))
  with self.assertRaisesRegex(TypeError,"real numeric or bool"):
   m.encode_cognitive_state_records(ids,types,torch.ones_like(mask,dtype=torch.complex64))
  with self.assertRaisesRegex(ValueError,"enable_lcsi=True"):
   build_model(self.config()).encode_cognitive_state_records(ids,types,torch.ones_like(mask))

 def test_lcsi_zero_gate_preserves_baseline_and_state_is_causally_read(self):
  torch.manual_seed(101); m=build_model(self.config(enable_lcsi=True)).eval()
  tokens=torch.tensor([[1,10,11,12]])
  state=torch.randn(1,3,32)
  mask=torch.tensor([[1,1,0]])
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
  torch.manual_seed(107); m=build_model(self.config(enable_lcsi=True))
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

 def test_lcsi_cached_generation_matches_full_logits(self):
  torch.manual_seed(103); m=build_model(self.config(enable_lcsi=True)).eval()
  tokens=torch.tensor([[1,10,11,12]])
  state=torch.randn(1,2,32)
  with torch.no_grad():
   full=m(tokens,cognitive_state_vectors=state)["logits"]
   prefill=m(tokens[:,:3],cognitive_state_vectors=state,use_cache=True)
   step=m(tokens[:,3:],past_key_values=prefill["past_key_values"],
          cognitive_state_vectors=state,use_cache=True)
  self.assertTrue(torch.allclose(full[:,-1],step["logits"][:,-1],atol=1e-5,rtol=1e-5))

 def test_lcsi_mode_is_validated_even_without_state_vectors(self):
  model=build_model(self.config())
  tokens=torch.tensor([[1,10,11]])
  with self.assertRaisesRegex(ValueError,"non-default.*requires"):
   model(tokens,cognitive_state_mode="cross_attention")
  with self.assertRaisesRegex(ValueError,"cognitive_state_mode"):
   model(tokens,cognitive_state_mode="unknown")
  with self.assertRaisesRegex(ValueError,"non-default.*requires"):
   model.generate(tokens,max_new_tokens=0,cognitive_state_mode="cross_attention")
  with self.assertRaisesRegex(ValueError,"cognitive_state_mode"):
   model.generate(tokens,max_new_tokens=0,cognitive_state_mode="unknown")

 def test_lcsi_cross_attention_reads_records_and_ignores_masked_values(self):
  torch.manual_seed(113); m=build_model(self.config(enable_lcsi=True)).eval()
  tokens=torch.tensor([[1,10,11,12]])
  state=torch.randn(1,3,32)
  mask=torch.tensor([[1,0,1]])
  with torch.no_grad():
   for layer in m.layers:
    layer.cognitive_state_cross_gate.fill_(0.35)
   baseline=m(tokens)["logits"]
   attended=m(tokens,cognitive_state_vectors=state,cognitive_state_mask=mask,
              cognitive_state_mode="cross_attention")["logits"]
   changed_state=state.clone(); changed_state[:,1,:]=torch.randn_like(changed_state[:,1,:])*100
   masked_changed=m(tokens,cognitive_state_vectors=changed_state,cognitive_state_mask=mask,
                    cognitive_state_mode="cross_attention")["logits"]
   all_masked=m(tokens,cognitive_state_vectors=state,cognitive_state_mask=torch.zeros_like(mask),
                cognitive_state_mode="cross_attention")["logits"]
  self.assertFalse(torch.allclose(attended,baseline))
  self.assertTrue(torch.allclose(attended,masked_changed,atol=1e-6,rtol=1e-6))
  self.assertTrue(torch.allclose(baseline,all_masked,atol=1e-6,rtol=1e-6))

 def test_lcsi_cross_attention_cached_logits_match_full_forward(self):
  torch.manual_seed(127); m=build_model(self.config(enable_lcsi=True)).eval()
  tokens=torch.tensor([[1,10,11,12]])
  state=torch.randn(1,3,32)
  mask=torch.tensor([[1,1,0]])
  with torch.no_grad():
   full=m(tokens,cognitive_state_vectors=state,cognitive_state_mask=mask,
          cognitive_state_mode="cross_attention")["logits"]
   prefill=m(tokens[:,:3],cognitive_state_vectors=state,cognitive_state_mask=mask,
             cognitive_state_mode="cross_attention",use_cache=True)
   step=m(tokens[:,3:],past_key_values=prefill["past_key_values"],
          cognitive_state_vectors=state,cognitive_state_mask=mask,
          cognitive_state_mode="cross_attention",use_cache=True)
  self.assertTrue(torch.allclose(full[:,-1],step["logits"][:,-1],atol=1e-5,rtol=1e-5))
  generated=m.generate(tokens[:,:2],max_new_tokens=2,cognitive_state_vectors=state,
                       cognitive_state_mask=mask,cognitive_state_mode="cross_attention")
  self.assertEqual(tuple(generated.shape),(1,4))

 def test_lcsi_cross_attention_mixed_batch_empty_rows_are_finite_and_unchanged(self):
  torch.manual_seed(131); m=build_model(self.config(enable_lcsi=True)).eval()
  tokens=torch.tensor([[1,10,11],[1,12,13]])
  state=torch.randn(2,3,32)
  mask=torch.tensor([[True,True,False],[False,False,False]])
  with torch.no_grad():
   for layer in m.layers:
    layer.cognitive_state_cross_gate.fill_(0.4)
   baseline=m(tokens)["logits"]
   actual=m(tokens,cognitive_state_vectors=state,cognitive_state_mask=mask,
            cognitive_state_mode="cross_attention")["logits"]
  self.assertTrue(torch.isfinite(actual).all())
  self.assertFalse(torch.allclose(actual[0],baseline[0]))
  self.assertTrue(torch.equal(actual[1],baseline[1]))

 def test_lcsi_rejects_unknown_reader_mode_even_without_state(self):
  m=build_model(self.config(enable_lcsi=True))
  with self.assertRaisesRegex(ValueError,"pooled.*cross_attention"):
   m(torch.tensor([[1,10,11]]),cognitive_state_mode="future_mode")

 def test_lcsi_rejects_unknown_reader_mode(self):
  m=build_model(self.config(enable_lcsi=True))
  with self.assertRaisesRegex(ValueError,"pooled.*cross_attention"):
   m(torch.tensor([[1,10,11]]),cognitive_state_vectors=torch.randn(1,2,32),
     cognitive_state_mode="unknown")

 def test_lcsi_rejects_malformed_or_nonfinite_state(self):
  m=build_model(self.config(enable_lcsi=True))
  tokens=torch.tensor([[1,10,11]])
  with self.assertRaisesRegex(ValueError,"d_model"):
   m(tokens,cognitive_state_vectors=torch.zeros(1,2,31))
  with self.assertRaisesRegex(ValueError,"finite"):
   bad=torch.full((1,2,32),float("nan"))
   with torch.no_grad():
    m.layers[0].cognitive_state_gate.fill_(1.0)
    m(tokens,cognitive_state_vectors=bad)

if __name__=="__main__": unittest.main()
