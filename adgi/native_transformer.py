"""ADGI-native decoder-only Transformer research implementation."""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
import math
import operator
from typing import Optional
try:
 import torch
 from torch import nn
 from torch.nn import functional as F
except ImportError as exc:
 torch=nn=F=None
 _TORCH_IMPORT_ERROR=exc
else:
 _TORCH_IMPORT_ERROR=None

def _validate_binary_mask(mask, name, device):
 if not isinstance(mask, torch.Tensor):
  raise TypeError(f"{name} must be a torch.Tensor")
 if mask.device != device:
  raise ValueError(f"{name} must be on the input device")
 if mask.is_complex():
  raise TypeError(f"{name} must use a real numeric or bool dtype")
 if mask.is_floating_point() and not torch.isfinite(mask).all().item():
  raise ValueError(f"{name} must contain only finite zero/one values")
 if not torch.all((mask == 0) | (mask == 1)).item():
  raise ValueError(f"{name} must contain only zero/one values")

@dataclass(frozen=True)
class NativeTransformerConfig:
 vocab_size:int=260
 d_model:int=256
 n_layers:int=12
 n_heads:int=8
 n_kv_heads:int=4
 d_ff:int=704
 max_seq_len:int=1024
 max_position_embeddings:int|None=None
 rope_theta:float=10000.0
 dropout:float=0.0
 norm_eps:float=1e-5
 tie_embeddings:bool=True
 context_types:int=6
 enable_lcsi:bool=False
 ffn_type:str="swiglu"
 moe_num_experts:int=4
 moe_top_k:int=2
 moe_aux_loss_coefficient:float=0.01
 moe_max_routed_tokens:int=16384
 def validate(self):
  integer_fields = (
   ("vocab_size", self.vocab_size),
   ("d_model", self.d_model),
   ("n_layers", self.n_layers),
   ("n_heads", self.n_heads),
   ("n_kv_heads", self.n_kv_heads),
   ("d_ff", self.d_ff),
   ("max_seq_len", self.max_seq_len),
   ("context_types", self.context_types),
  )
  for name, value in integer_fields:
   if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
    raise ValueError(f"{name} must be a positive integer")
  if self.vocab_size < 4:
   raise ValueError("vocab_size must include the four reserved token IDs")
  if self.context_types < 6:
   raise ValueError("context_types must cover all ADGI context channels")
  if self.d_model % self.n_heads:
   raise ValueError("d_model must be divisible by n_heads")
  if self.n_heads % self.n_kv_heads:
   raise ValueError("n_heads must be divisible by n_kv_heads")
  if (self.d_model // self.n_heads) % 2:
   raise ValueError("head_dim must be even for RoPE")
  if self.max_position_embeddings is not None:
   if (
    isinstance(self.max_position_embeddings, bool)
    or not isinstance(self.max_position_embeddings, int)
    or self.max_position_embeddings <= 0
   ):
    raise ValueError("max_position_embeddings must be a positive integer when set")
   if self.max_position_embeddings < self.max_seq_len:
    raise ValueError("max_position_embeddings must be >= max_seq_len")
  for name, value in (("rope_theta", self.rope_theta), ("norm_eps", self.norm_eps)):
   if (
    isinstance(value, bool)
    or not isinstance(value, (int, float))
    or not math.isfinite(float(value))
    or value <= 0
   ):
    raise ValueError(f"{name} must be finite and positive")
  if (
   isinstance(self.dropout, bool)
   or not isinstance(self.dropout, (int, float))
   or not math.isfinite(float(self.dropout))
   or not 0 <= self.dropout < 1
  ):
   raise ValueError("dropout must be finite and in [0,1)")
  if not isinstance(self.tie_embeddings, bool):
   raise ValueError("tie_embeddings must be a boolean")
  if not isinstance(self.enable_lcsi, bool):
   raise ValueError("enable_lcsi must be a boolean")
  if self.ffn_type not in ("swiglu", "moe"):
   raise ValueError("ffn_type must be 'swiglu' or 'moe'")
  for name, value in (
   ("moe_num_experts", self.moe_num_experts),
   ("moe_top_k", self.moe_top_k),
   ("moe_max_routed_tokens", self.moe_max_routed_tokens),
  ):
   if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
    raise ValueError(f"{name} must be a positive integer")
  if self.moe_top_k > self.moe_num_experts:
   raise ValueError("moe_top_k cannot exceed moe_num_experts")
  if (
   isinstance(self.moe_aux_loss_coefficient, bool)
   or not isinstance(self.moe_aux_loss_coefficient, (int, float))
   or not math.isfinite(float(self.moe_aux_loss_coefficient))
   or self.moe_aux_loss_coefficient < 0
  ):
   raise ValueError("moe_aux_loss_coefficient must be finite and non-negative")
 def to_dict(self): return asdict(self)
 @classmethod
 def adgi_48l_profile(cls, **overrides):
  """Return the historical 48-layer research profile, not the bootstrap baseline.

  Raw requests are losslessly ingested by the hierarchical context pipeline.
  max_seq_len is the bounded active token window per Transformer pass; it is
  not the raw request byte capacity. Long-context training uses chunking,
  activation checkpointing and bounded TBPTT.
  """
  values={"n_layers":48,"max_seq_len":4096,"max_position_embeddings":1_000_000}
  values.update(overrides)
  config=cls(**values)
  config.validate()
  return config
 @classmethod
 def adgi_80l_profile(cls, **overrides):
  """Return the historical 80-layer bounded-context research profile.

  Long raw requests are ingested by the separate hierarchical context
  pipeline; max_seq_len here is the model's bounded active evidence window,
  not the raw request byte limit.
  """
  values={"n_layers":80,"max_seq_len":4096,"max_position_embeddings":1_000_000}
  values.update(overrides)
  config=cls(**values)
  config.validate()
  return config

class ByteTokenizer:
 PAD,BOS,EOS,UNK=0,1,2,3
 vocab_size=260
 def encode(self,text,*,add_bos=True,add_eos=False):
  if not isinstance(text,str): raise TypeError("text must be str")
  if not isinstance(add_bos,bool) or not isinstance(add_eos,bool):
   raise TypeError("add_bos and add_eos must be bool")
  ids=[b+4 for b in text.encode("utf-8")]
  return ([self.BOS] if add_bos else [])+ids+([self.EOS] if add_eos else [])
 def decode(self,ids,*,errors="replace"):
  if errors not in ("strict","replace","ignore"):
   raise ValueError("errors must be 'strict', 'replace', or 'ignore'")
  data=bytearray()
  for token in ids:
   if isinstance(token,bool):
    raise TypeError("token ID must be an integer, not bool")
   try:
    value=operator.index(token)
   except TypeError as exc:
    raise TypeError("token ID must be an integer") from exc
   if value<0 or value>=self.vocab_size:
    raise ValueError("token ID is outside the byte tokenizer vocabulary")
   if value>=4: data.append(value-4)
  return data.decode("utf-8",errors=errors)

if torch is not None:
 class RMSNorm(nn.Module):
  def __init__(self,dim,eps=1e-5):
   super().__init__(); self.weight=nn.Parameter(torch.ones(dim)); self.eps=eps
  def forward(self,x):
   scale=torch.rsqrt(x.float().pow(2).mean(-1,keepdim=True)+self.eps)
   return x*scale.to(x.dtype)*self.weight
 def _rotate_half(x):
  a,b=x.chunk(2,dim=-1); return torch.cat((-b,a),dim=-1)
 class RotaryEmbedding(nn.Module):
  def __init__(self,head_dim,max_seq_len,theta):
   super().__init__()
   self.register_buffer("inv_freq",1.0/(theta**(torch.arange(0,head_dim,2).float()/head_dim)),persistent=False)
   self.max_seq_len=max_seq_len
  def forward(self,positions,dtype):
   freqs=positions.float().unsqueeze(-1)*self.inv_freq
   emb=torch.cat((freqs,freqs),dim=-1)
   return emb.cos().to(dtype),emb.sin().to(dtype)
 def _apply_rope(x,cos,sin):
  if cos.ndim==2:
   cos=cos[None,None,:,:]; sin=sin[None,None,:,:]
  else:
   cos=cos[:,None,:,:]; sin=sin[:,None,:,:]
  return x*cos+_rotate_half(x)*sin
 class GroupedQueryAttention(nn.Module):
  def __init__(self,c):
   super().__init__(); self.n_heads=c.n_heads; self.n_kv_heads=c.n_kv_heads
   self.head_dim=c.d_model//c.n_heads; self.groups=self.n_heads//self.n_kv_heads
   self.q_proj=nn.Linear(c.d_model,self.n_heads*self.head_dim,bias=False)
   self.k_proj=nn.Linear(c.d_model,self.n_kv_heads*self.head_dim,bias=False)
   self.v_proj=nn.Linear(c.d_model,self.n_kv_heads*self.head_dim,bias=False)
   self.o_proj=nn.Linear(c.d_model,c.d_model,bias=False)
   self.rope=RotaryEmbedding(self.head_dim,c.max_position_embeddings or c.max_seq_len,c.rope_theta); self.dropout=c.dropout
  def forward(self,x,*,position_offset=0,position_ids=None,position_ids_validated=False,attention_mask=None,past_key_value=None,use_cache=False):
   b,t,d=x.shape
   past_len=0
   if past_key_value is not None:
    past_k,past_v=past_key_value
    past_len=past_k.shape[2]
    if past_k.shape[:2]!=(b,self.n_kv_heads) or past_v.shape!=past_k.shape:
     raise ValueError("past_key_value has incompatible shape")
   if position_offset!=past_len: raise ValueError("position_offset must equal cached sequence length")
   if position_ids is None:
    pos=torch.arange(position_offset,position_offset+t,device=x.device)
   else:
    if position_ids.ndim==1:
     if position_ids.shape[0]!=t: raise ValueError("position_ids sequence length mismatch")
    elif position_ids.ndim==2:
     if position_ids.shape!=(b,t): raise ValueError("batched position_ids must match batch and sequence")
    else:
     raise ValueError("position_ids must be [sequence] or [batch, sequence]")
    if position_ids.device!=x.device:
     raise ValueError("position_ids must be on the input device")
    if position_ids.dtype not in (torch.int32,torch.int64) or (not position_ids_validated and position_ids.numel() and position_ids.min()<0):
     raise ValueError("position_ids must contain non-negative integer positions")
    pos=position_ids
   if not position_ids_validated and pos.numel() and int(pos.max().item())>=self.rope.max_seq_len:
    raise ValueError("position_ids exceed max_position_embeddings")
   cos,sin=self.rope(pos,x.dtype)
   q=self.q_proj(x).view(b,t,self.n_heads,self.head_dim).transpose(1,2)
   k=self.k_proj(x).view(b,t,self.n_kv_heads,self.head_dim).transpose(1,2)
   v=self.v_proj(x).view(b,t,self.n_kv_heads,self.head_dim).transpose(1,2)
   q,k=_apply_rope(q,cos,sin),_apply_rope(k,cos,sin)
   if past_key_value is not None:
    k=torch.cat((past_k,k),dim=2); v=torch.cat((past_v,v),dim=2)
   present=(k,v) if use_cache else None
   key_len=k.shape[2]
   k=k.repeat_interleave(self.groups,dim=1); v=v.repeat_interleave(self.groups,dim=1)
   key_positions=torch.arange(key_len,device=x.device)
   query_positions=past_len+torch.arange(t,device=x.device)
   allowed=(key_positions[None,:]<=query_positions[:,None])[None,None,:,:]
   if attention_mask is not None:
    if attention_mask.shape!=(b,key_len): raise ValueError("attention_mask must cover cached and current keys")
    allowed=allowed & attention_mask.bool()[:,None,None,:]
   out=F.scaled_dot_product_attention(q,k,v,attn_mask=allowed,dropout_p=self.dropout if self.training else 0.0)
   result=self.o_proj(out.transpose(1,2).contiguous().view(b,t,d))
   return (result,present) if use_cache else result
 class SwiGLU(nn.Module):
  def __init__(self,c):
   super().__init__(); self.gate_proj=nn.Linear(c.d_model,c.d_ff,bias=False); self.up_proj=nn.Linear(c.d_model,c.d_ff,bias=False); self.down_proj=nn.Linear(c.d_ff,c.d_model,bias=False)
  def forward(self,x): return self.down_proj(F.silu(self.gate_proj(x))*self.up_proj(x))
 class TransformerBlock(nn.Module):
  def __init__(self,c):
   super().__init__(); self.attn_norm=RMSNorm(c.d_model,c.norm_eps); self.attention=GroupedQueryAttention(c)
   self.ffn_norm=RMSNorm(c.d_model,c.norm_eps)
   if c.ffn_type=="swiglu":
    self.feed_forward=SwiGLU(c); self.uses_moe=False
   else:
    from .native_moe import NativeTopKMoE
    self.feed_forward=NativeTopKMoE(
     c.d_model,c.d_ff,num_experts=c.moe_num_experts,top_k=c.moe_top_k,
     aux_loss_coefficient=c.moe_aux_loss_coefficient,
     max_routed_tokens=c.moe_max_routed_tokens,
    )
    self.uses_moe=True
   self.dropout=nn.Dropout(c.dropout)
   # LCSI parameters exist only in explicitly enabled experimental models.
   if c.enable_lcsi:
    self.cognitive_state_proj=nn.Linear(c.d_model,c.d_model,bias=False)
    # Zero only the gate: this preserves exact baseline logits while allowing
    # the gate to learn on the first step and the projection on subsequent steps.
    self.cognitive_state_gate=nn.Parameter(torch.zeros(()))
    self.cognitive_state_cross_q=nn.Linear(c.d_model,c.d_model,bias=False)
    self.cognitive_state_cross_k=nn.Linear(c.d_model,c.d_model,bias=False)
    self.cognitive_state_cross_v=nn.Linear(c.d_model,c.d_model,bias=False)
    self.cognitive_state_cross_o=nn.Linear(c.d_model,c.d_model,bias=False)
    self.cognitive_state_cross_gate=nn.Parameter(torch.zeros(()))
    self.cognitive_state_heads=c.n_heads
  def forward(self,x,attention_mask=None,*,past_key_value=None,position_offset=0,position_ids=None,position_ids_validated=False,use_cache=False,
              cognitive_state_vectors=None,cognitive_state_mask=None,cognitive_state_mode="pooled"): 
   attention_result=self.attention(
    self.attn_norm(x),attention_mask=attention_mask,past_key_value=past_key_value,
    position_offset=position_offset,position_ids=position_ids,
    position_ids_validated=position_ids_validated,use_cache=use_cache,
   )
   if use_cache:
    attention_output,present=attention_result
   else:
    attention_output=attention_result; present=None
   x=x+self.dropout(attention_output)
   moe_aux_loss=None
   moe_router_stats=None
   normalized=self.ffn_norm(x)
   if self.uses_moe:
    # The self-attention mask spans cached keys; MoE dispatch sees only the
    # current hidden-state positions.
    moe_mask = attention_mask[:, -x.shape[1]:] if attention_mask is not None else None
    moe_result=self.feed_forward(normalized,attention_mask=moe_mask)
    ffn_output=moe_result["hidden_states"]
    moe_aux_loss=moe_result["aux_loss"]
    moe_router_stats=moe_result["router_stats"]
   else:
    ffn_output=self.feed_forward(normalized)
   x=x+self.dropout(ffn_output)
   if cognitive_state_vectors is not None:
    if not hasattr(self,"cognitive_state_proj"):
     raise ValueError("cognitive state vectors require enable_lcsi=True")
    if cognitive_state_vectors.ndim!=3 or cognitive_state_vectors.shape[0]!=x.shape[0] or cognitive_state_vectors.shape[2]!=x.shape[2]:
     raise ValueError("cognitive_state_vectors must be [batch, state_sequence, d_model]")
    if cognitive_state_vectors.device!=x.device:
     raise ValueError("cognitive_state_vectors must be on the model input device")
    if cognitive_state_vectors.dtype!=x.dtype or not torch.is_floating_point(cognitive_state_vectors):
     raise ValueError("cognitive_state_vectors dtype must match model hidden-state dtype")
    if cognitive_state_mask is None:
     state_mask=torch.ones(cognitive_state_vectors.shape[:2],device=x.device,dtype=torch.bool)
    else:
     if cognitive_state_mask.shape!=cognitive_state_vectors.shape[:2]:
      raise ValueError("cognitive_state_mask must match cognitive state sequence")
     if cognitive_state_mask.device!=x.device:
      raise ValueError("cognitive_state_mask must be on the model input device")
     if not torch.all((cognitive_state_mask==0)|(cognitive_state_mask==1)).item():
      raise ValueError("cognitive_state_mask values must be boolean-like 0 or 1")
     state_mask=cognitive_state_mask.bool()
    if not torch.isfinite(cognitive_state_vectors).all().item():
     raise ValueError("cognitive_state_vectors must be finite")
    if cognitive_state_mode=="pooled":
     weights=state_mask.to(cognitive_state_vectors.dtype).unsqueeze(-1)
     denominator=weights.sum(dim=1).clamp_min(1.0)
     pooled=(cognitive_state_vectors*weights).sum(dim=1)/denominator
     state_delta=self.cognitive_state_proj(pooled).unsqueeze(1)
     x=x+torch.tanh(self.cognitive_state_gate)*state_delta
    elif cognitive_state_mode=="cross_attention":
     b,t,d=x.shape
     state_len=cognitive_state_vectors.shape[1]
     if state_len==0:
      attended=torch.zeros_like(x)
     else:
      heads=self.cognitive_state_heads
      head_dim=d//heads
      q=self.cognitive_state_cross_q(x).view(b,t,heads,head_dim).transpose(1,2)
      k=self.cognitive_state_cross_k(cognitive_state_vectors).view(b,state_len,heads,head_dim).transpose(1,2)
      v=self.cognitive_state_cross_v(cognitive_state_vectors).view(b,state_len,heads,head_dim).transpose(1,2)
      empty=~state_mask.any(dim=1)
      safe_mask=state_mask.clone()
      if empty.any():
       safe_mask[empty,0]=True
       v=v.clone()
       v[empty,:,0,:]=0
      attended=F.scaled_dot_product_attention(q,k,v,attn_mask=safe_mask[:,None,None,:],dropout_p=0.0)
      attended=attended.transpose(1,2).contiguous().view(b,t,d)
      attended=self.cognitive_state_cross_o(attended)
      attended=attended.masked_fill(empty[:,None,None],0.0)
     x=x+torch.tanh(self.cognitive_state_cross_gate)*attended
    else:
     raise ValueError("cognitive_state_mode must be 'pooled' or 'cross_attention'")
   elif cognitive_state_mask is not None:
    raise ValueError("cognitive_state_mask requires cognitive_state_vectors")
   if use_cache:
    return x,present,moe_aux_loss,moe_router_stats
   return x,moe_aux_loss,moe_router_stats
 class ADGINativeTransformer(nn.Module):
  def __init__(self,config):
   super().__init__(); config.validate(); self.config=config
   self.token_embedding=nn.Embedding(config.vocab_size,config.d_model)
   self.context_type_embedding=nn.Embedding(config.context_types,config.d_model)
   self.layers=nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
   self.final_norm=RMSNorm(config.d_model,config.norm_eps); self.lm_head=nn.Linear(config.d_model,config.vocab_size,bias=False)
   if config.enable_lcsi:
    self.cognitive_state_record_norm=RMSNorm(config.d_model,config.norm_eps)
    self.cognitive_state_record_mlp=nn.Sequential(
     nn.Linear(config.d_model,config.d_model*2),
     nn.GELU(),
     nn.Linear(config.d_model*2,config.d_model),
    )
   self.apply(self._init_weights)
   # A zero-initialized residual output preserves the pre-encoder behavior for
   # existing LCSI checkpoints while allowing the typed record encoder to learn.
   if config.enable_lcsi:
    nn.init.zeros_(self.cognitive_state_record_mlp[2].weight)
    nn.init.zeros_(self.cognitive_state_record_mlp[2].bias)
   if config.tie_embeddings: self.lm_head.weight=self.token_embedding.weight
  @staticmethod
  def _init_weights(m):
   if isinstance(m,(nn.Linear,nn.Embedding)): nn.init.normal_(m.weight,mean=0.0,std=0.02)
  def resize_token_embeddings(self,new_vocab_size,*,optimizer=None):
   """Append vocabulary rows without changing existing weights.

   If an optimizer is supplied, its parameter references and row-shaped state
   tensors are migrated. Otherwise callers must rebuild any existing optimizer.
   Vocabulary shrinking is intentionally unsupported.
   """
   if isinstance(new_vocab_size,bool) or not isinstance(new_vocab_size,int):
    raise TypeError("new_vocab_size must be an integer")
   if new_vocab_size < self.config.vocab_size:
    raise ValueError("token embedding vocabulary cannot shrink")
   if new_vocab_size == self.config.vocab_size:
    return self.token_embedding
   old_embedding=self.token_embedding
   old_head=self.lm_head
   old_embedding_weight=old_embedding.weight
   old_head_weight=old_head.weight
   new_embedding=nn.Embedding(new_vocab_size,self.config.d_model,device=old_embedding_weight.device,dtype=old_embedding_weight.dtype)
   nn.init.normal_(new_embedding.weight,mean=0.0,std=0.02)
   with torch.no_grad():
    new_embedding.weight[:self.config.vocab_size].copy_(old_embedding_weight)
   new_embedding.weight.requires_grad_(old_embedding_weight.requires_grad)
   new_head=nn.Linear(self.config.d_model,new_vocab_size,bias=False,device=old_head_weight.device,dtype=old_head_weight.dtype)
   if self.config.tie_embeddings:
    new_head.weight=new_embedding.weight
   else:
    nn.init.normal_(new_head.weight,mean=0.0,std=0.02)
    with torch.no_grad():
     new_head.weight[:self.config.vocab_size].copy_(old_head_weight)
    new_head.weight.requires_grad_(old_head_weight.requires_grad)
   self.token_embedding=new_embedding
   self.lm_head=new_head
   self.config=replace(self.config,vocab_size=new_vocab_size)
   if optimizer is not None:
    replacements={old_embedding_weight:new_embedding.weight}
    if old_head_weight is not old_embedding_weight:
     replacements[old_head_weight]=new_head.weight
    for group in optimizer.param_groups:
     group["params"]=[replacements.get(parameter,parameter) for parameter in group["params"]]
    for old_parameter,new_parameter in replacements.items():
     old_state=optimizer.state.pop(old_parameter,{})
     migrated={}
     for key,value in old_state.items():
      if isinstance(value,torch.Tensor) and value.shape==old_parameter.shape:
       expanded=torch.zeros_like(new_parameter,memory_format=torch.preserve_format)
       expanded[:old_parameter.shape[0]].copy_(value)
       migrated[key]=expanded
      elif isinstance(value,torch.Tensor):
       migrated[key]=value.clone()
      else:
       migrated[key]=value
     if migrated:
      optimizer.state[new_parameter]=migrated
   return self.token_embedding
  def encode_cognitive_state_records(self,input_ids,type_ids,attention_mask):
   """Encode typed state records with the model's shared token/type embeddings.

   Shapes are [batch, records, tokens]. Each record becomes one masked-mean
   vector; an all-masked record is returned with a false record mask.
   """
   if not self.config.enable_lcsi:
    raise ValueError("cognitive state encoding requires enable_lcsi=True")
   if not all(isinstance(value, torch.Tensor) for value in (input_ids, type_ids, attention_mask)):
    raise TypeError("cognitive state input_ids, type_ids and attention_mask must be tensors")
   if input_ids.ndim!=3 or type_ids.shape!=input_ids.shape or attention_mask.shape!=input_ids.shape:
    raise ValueError("state input_ids, type_ids and attention_mask must share [batch, records, tokens] shape")
   if input_ids.shape[0]<=0 or input_ids.shape[1]<=0 or input_ids.shape[2]<=0:
    raise ValueError("cognitive state record dimensions must be non-empty")
   if input_ids.device!=type_ids.device or input_ids.device!=attention_mask.device:
    raise ValueError("cognitive state tensors must share a device")
   if input_ids.dtype not in (torch.int32, torch.int64):
    raise TypeError("cognitive state input_ids must use int32 or int64")
   if type_ids.dtype not in (torch.int32, torch.int64):
    raise TypeError("cognitive state type_ids must use int32 or int64")
   if input_ids.numel() and (input_ids.min()<0 or input_ids.max()>=self.config.vocab_size):
    raise ValueError("cognitive state token ID outside vocabulary")
   if type_ids.numel() and (type_ids.min()<0 or type_ids.max()>=self.config.context_types):
    raise ValueError("cognitive state type ID outside configured channels")
   _validate_binary_mask(attention_mask, "cognitive state attention mask", input_ids.device)
   valid=attention_mask.bool()
   embedded=self.token_embedding(input_ids)+self.context_type_embedding(type_ids)
   # Position-conditioned nonlinear residual makes record encoding order-aware.
   # The final MLP projection is zero-initialized, so this path is exactly the
   # previous masked-mean embedding until the encoder learns a residual.
   positions=(valid.to(torch.long).cumsum(dim=2)-1).clamp_min(0).to(torch.float32)
   half=(self.config.d_model+1)//2
   frequencies=torch.exp(
    torch.arange(half,device=input_ids.device,dtype=torch.float32)
    *(-torch.log(torch.tensor(10000.0,device=input_ids.device))/max(half-1,1))
   )
   angles=positions.unsqueeze(-1)*frequencies[None,None,None,:]
   positional=torch.zeros(
    (*input_ids.shape,self.config.d_model),device=input_ids.device,dtype=torch.float32
   )
   positional[...,0::2]=torch.sin(angles[...,:positional[...,0::2].shape[-1]])
   if self.config.d_model>1:
    positional[...,1::2]=torch.cos(angles[...,:positional[...,1::2].shape[-1]])
   positioned=embedded+positional.to(dtype=embedded.dtype)
   encoded=embedded+self.cognitive_state_record_mlp(
    self.cognitive_state_record_norm(positioned)
   )
   weights=valid.to(encoded.dtype).unsqueeze(-1)
   denominator=weights.sum(dim=2).clamp_min(1.0)
   vectors=(encoded*weights).sum(dim=2)/denominator
   return vectors,valid.any(dim=2)
  def forward_layer_range(
   self,hidden_states,*,layer_start,layer_end,attention_mask=None,
   cognitive_state_vectors=None,cognitive_state_mask=None,
   cognitive_state_mode="pooled",position_ids=None,
  ):
   """Run an explicit half-open layer range over already embedded hidden states.

   This is the execution primitive for staged context algorithms such as PICE.
   It deliberately does not create/use KV cache or logits. Intermediate ranges
   return pre-final-norm states; a range ending at n_layers applies final_norm.
   """
   if hidden_states.ndim!=3 or hidden_states.shape[0]<=0 or hidden_states.shape[1]<=0:
    raise ValueError("hidden_states must be a non-empty [batch, sequence, d_model] tensor")
   if hidden_states.shape[2]!=self.config.d_model:
    raise ValueError("hidden_states width must match d_model")
   if hidden_states.device!=self.token_embedding.weight.device:
    raise ValueError("hidden_states must be on the model device")
   if hidden_states.dtype!=self.token_embedding.weight.dtype or not torch.is_floating_point(hidden_states):
    raise ValueError("hidden_states dtype must match model parameter dtype")
   for name,value in (("layer_start",layer_start),("layer_end",layer_end)):
    if isinstance(value,bool) or not isinstance(value,int):
     raise ValueError(f"{name} must be an integer")
   if layer_start<0 or layer_end>self.config.n_layers or layer_start>=layer_end:
    raise ValueError("layer range must satisfy 0 <= layer_start < layer_end <= n_layers")
   if position_ids is not None:
    if position_ids.ndim==1:
     if position_ids.shape[0]!=hidden_states.shape[1]: raise ValueError("position_ids sequence length mismatch")
    elif position_ids.ndim==2:
     if position_ids.shape!=hidden_states.shape[:2]: raise ValueError("batched position_ids must match hidden-state batch and sequence")
    else:
     raise ValueError("position_ids must be [sequence] or [batch, sequence]")
    if position_ids.device!=hidden_states.device:
     raise ValueError("position_ids must be on the hidden-state device")
    if position_ids.dtype not in (torch.int32,torch.int64) or (position_ids.numel() and position_ids.min()<0):
     raise ValueError("position_ids must contain non-negative integer positions")
    if position_ids.numel() and int(position_ids.max().item())>=(self.config.max_position_embeddings or self.config.max_seq_len):
     raise ValueError("position_ids exceed max_position_embeddings")
   elif hidden_states.shape[1] > (self.config.max_position_embeddings or self.config.max_seq_len):
    raise ValueError("implicit position range exceeds max_position_embeddings")
   if attention_mask is not None:
    if attention_mask.shape!=hidden_states.shape[:2] or attention_mask.device!=hidden_states.device:
     raise ValueError("attention_mask must match hidden-state batch/sequence and device")
    if not torch.all((attention_mask==0)|(attention_mask==1)).item():
     raise ValueError("attention_mask must contain only zero/one values")
   if cognitive_state_mode not in ("pooled","cross_attention"):
    raise ValueError("cognitive_state_mode must be 'pooled' or 'cross_attention'")
   if cognitive_state_vectors is not None:
    if not self.config.enable_lcsi:
     raise ValueError("cognitive state vectors require enable_lcsi=True")
    if cognitive_state_vectors.ndim!=3 or cognitive_state_vectors.shape[0]!=hidden_states.shape[0] or cognitive_state_vectors.shape[2]!=self.config.d_model:
     raise ValueError("cognitive_state_vectors must be [batch, state_sequence, d_model]")
    if cognitive_state_vectors.device!=hidden_states.device or cognitive_state_vectors.dtype!=hidden_states.dtype:
     raise ValueError("cognitive state vectors must match hidden-state device and dtype")
    if cognitive_state_mask is not None:
     if cognitive_state_mask.shape!=cognitive_state_vectors.shape[:2] or cognitive_state_mask.device!=hidden_states.device:
      raise ValueError("cognitive_state_mask must match cognitive states and device")
   elif cognitive_state_mask is not None:
    raise ValueError("cognitive_state_mask requires cognitive_state_vectors")
   presents=[]
   aux_losses=[]
   router_stats=[]
   x=hidden_states
   for index in range(layer_start,layer_end):
    x,aux_loss,stats=self.layers[index](
     x,attention_mask=attention_mask,
     cognitive_state_vectors=cognitive_state_vectors,
     cognitive_state_mask=cognitive_state_mask,
     cognitive_state_mode=cognitive_state_mode,position_ids=position_ids,
     position_ids_validated=True,
    )
    if aux_loss is not None: aux_losses.append(aux_loss)
    if stats is not None: router_stats.append(stats)
   if layer_end==self.config.n_layers:
    x=self.final_norm(x)
   result={
    "hidden_states":x,
    "layer_start":layer_start,
    "layer_end":layer_end,
    "executed_layers":layer_end-layer_start,
    "is_final_range":layer_end==self.config.n_layers,
   }
   if aux_losses: result["moe_aux_loss"]=torch.stack(aux_losses).mean()
   if router_stats: result["moe_router_stats"]=router_stats
   return result
  def forward(
   self,input_ids,*,attention_mask=None,labels=None,context_input_ids=None,
   context_type_ids=None,context_attention_mask=None,past_key_values=None,use_cache=False,
   return_hidden_states=False,compute_logits=True,cognitive_state_vectors=None,cognitive_state_mask=None,
   cognitive_state_input_ids=None,cognitive_state_type_ids=None,
   cognitive_state_attention_mask=None,cognitive_state_mode="pooled",position_ids=None,
  ):
   if cognitive_state_mode not in ("pooled","cross_attention"):
    raise ValueError("cognitive_state_mode must be 'pooled' or 'cross_attention'")
   record_fields=(cognitive_state_input_ids,cognitive_state_type_ids,cognitive_state_attention_mask)
   if any(value is not None for value in record_fields):
    if not all(value is not None for value in record_fields):
     raise ValueError("cognitive state token records require all three tensors")
    if cognitive_state_vectors is not None or cognitive_state_mask is not None:
     raise ValueError("cannot mix token records and pre-encoded vectors")
    cognitive_state_vectors,cognitive_state_mask=self.encode_cognitive_state_records(*record_fields)
   if cognitive_state_vectors is None and cognitive_state_mode != "pooled":
    raise ValueError("non-default cognitive state mode requires state inputs")
   if not isinstance(input_ids, torch.Tensor):
    raise TypeError("input_ids must be a torch.Tensor")
   if input_ids.dtype not in (torch.int32, torch.int64):
    raise TypeError("input_ids must use an integer tensor dtype")
   if input_ids.ndim != 2 or input_ids.shape[0] <= 0 or input_ids.shape[1] <= 0:
    raise ValueError("input_ids must be a non-empty [batch, sequence] tensor")
   if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= self.config.vocab_size):
    raise ValueError("token ID outside vocabulary")
   if labels is not None:
    if not isinstance(labels, torch.Tensor) or labels.dtype != torch.int64:
     raise TypeError("labels must be a torch.int64 tensor")
    if labels.device != input_ids.device:
     raise ValueError("labels must be on the input device")
    if labels.shape != input_ids.shape:
     raise ValueError("labels must match input_ids before context prefixing")
    if labels.numel() and torch.any((labels != -100) & ((labels < 0) | (labels >= self.config.vocab_size))):
     raise ValueError("labels must be -100 or valid vocabulary token IDs")
   if attention_mask is not None:
    _validate_binary_mask(attention_mask, "attention_mask", input_ids.device)
    if attention_mask.ndim != 2:
     raise ValueError("attention_mask must be [batch, key_sequence]")
   past_len=0
   if past_key_values is not None:
    if len(past_key_values)!=len(self.layers): raise ValueError("past_key_values must contain one entry per layer")
    past_len=past_key_values[0][0].shape[2]
    if any(pair[0].shape[2]!=past_len for pair in past_key_values): raise ValueError("cached layers have inconsistent sequence lengths")
    if context_input_ids is not None or context_type_ids is not None or context_attention_mask is not None:
     raise ValueError("cognitive context may only be supplied during cache prefill")
   x=self.token_embedding(input_ids)
   if cognitive_state_vectors is not None:
    if not self.config.enable_lcsi:
     raise ValueError("cognitive state vectors require enable_lcsi=True")
    if not isinstance(cognitive_state_vectors, torch.Tensor) or not cognitive_state_vectors.is_floating_point():
     raise TypeError("cognitive_state_vectors must be a floating-point tensor")
    if cognitive_state_vectors.ndim != 3 or cognitive_state_vectors.shape[0] != input_ids.shape[0] or cognitive_state_vectors.shape[1] <= 0 or cognitive_state_vectors.shape[2] != self.config.d_model:
     raise ValueError("cognitive_state_vectors must be [batch, non-empty state_sequence, d_model]")
    if cognitive_state_vectors.device != input_ids.device:
     raise ValueError("cognitive_state_vectors must be on the input device")
    if not torch.isfinite(cognitive_state_vectors).all().item():
     raise ValueError("cognitive_state_vectors must contain only finite values")
    if cognitive_state_mask is not None and cognitive_state_mask.shape != cognitive_state_vectors.shape[:2]:
     raise ValueError("cognitive_state_mask must match cognitive state sequence")
    if cognitive_state_mask is not None:
     _validate_binary_mask(cognitive_state_mask, "cognitive_state_mask", input_ids.device)
   elif cognitive_state_mask is not None:
    raise ValueError("cognitive_state_mask requires cognitive_state_vectors")
   if context_input_ids is not None:
    if not isinstance(context_input_ids, torch.Tensor) or context_input_ids.dtype not in (torch.int32, torch.int64):
     raise TypeError("context_input_ids must be an integer tensor")
    if context_input_ids.ndim != 2 or context_input_ids.shape[0] != input_ids.shape[0]:
     raise ValueError("context_input_ids must be [batch, context_sequence]")
    if context_input_ids.device != input_ids.device:
     raise ValueError("context_input_ids must be on the input device")
    if context_type_ids is None or not isinstance(context_type_ids, torch.Tensor) or context_type_ids.shape != context_input_ids.shape:
     raise ValueError("context_type_ids must match context_input_ids")
    if context_type_ids.dtype not in (torch.int32, torch.int64) or context_type_ids.device != input_ids.device:
     raise TypeError("context_type_ids must be an integer tensor on the input device")
    if context_input_ids.numel() and (context_input_ids.min() < 0 or context_input_ids.max() >= self.config.vocab_size):
     raise ValueError("context token ID outside vocabulary")
    if context_type_ids.numel() and (context_type_ids.min() < 0 or context_type_ids.max() >= self.config.context_types):
     raise ValueError("context type ID outside configured channels")
    if context_attention_mask is not None:
     if context_attention_mask.shape != context_input_ids.shape:
      raise ValueError("context_attention_mask must match context_input_ids")
     _validate_binary_mask(context_attention_mask, "context_attention_mask", input_ids.device)
    context=self.token_embedding(context_input_ids)+self.context_type_embedding(context_type_ids)
    x=torch.cat((context,x),dim=1)
    if attention_mask is not None:
     if attention_mask.shape!=(input_ids.shape[0],input_ids.shape[1]):
      raise ValueError("attention_mask must match input_ids")
     context_mask=context_attention_mask if context_attention_mask is not None else torch.ones(
      context_input_ids.shape,device=input_ids.device,dtype=attention_mask.dtype
     )
     attention_mask=torch.cat((context_mask.to(attention_mask.dtype),attention_mask),dim=1)
    elif context_attention_mask is not None:
     attention_mask=torch.cat((
      context_attention_mask.to(torch.long),
      torch.ones(input_ids.shape,device=input_ids.device,dtype=torch.long),
     ),dim=1)
    if labels is not None:
     if labels.shape!=input_ids.shape: raise ValueError("labels must match input_ids")
     labels=torch.cat((
      torch.full(context_input_ids.shape,-100,device=labels.device,dtype=labels.dtype),labels
     ),dim=1)
   elif context_type_ids is not None or context_attention_mask is not None:
    raise ValueError("context_type_ids/context_attention_mask require context_input_ids")
   # position_ids always describes the actual sequence entering the Transformer.
   # With a context prefix, callers must provide positions for context || input;
   # target-only positions are rejected rather than being passed to a longer tensor.
   if position_ids is not None:
    if position_ids.ndim==1:
     if position_ids.shape[0]!=x.shape[1]:
      raise ValueError("position_ids must cover the combined context/input sequence")
    elif position_ids.ndim==2:
     if position_ids.shape!=x.shape[:2]:
      raise ValueError("batched position_ids must cover the combined context/input sequence")
    else:
     raise ValueError("position_ids must be [sequence] or [batch, sequence]")
    if position_ids.device!=input_ids.device:
     raise ValueError("position_ids must be on the input device")
    if position_ids.dtype not in (torch.int32,torch.int64) or (position_ids.numel() and position_ids.min()<0):
     raise ValueError("position_ids must contain non-negative integer positions")
    if position_ids.numel() and int(position_ids.max().item()) >= (self.config.max_position_embeddings or self.config.max_seq_len):
     raise ValueError("position_ids exceed max_position_embeddings")
   total_len=past_len+x.shape[1]
   if total_len>self.config.max_seq_len: raise ValueError("combined cached sequence exceeds max_seq_len")
   if attention_mask is not None and attention_mask.shape!=(input_ids.shape[0],total_len):
    raise ValueError("attention_mask must cover cached and current sequence")
   presents=[]
   moe_aux_losses=[]
   moe_router_stats=[]
   for index,layer in enumerate(self.layers):
    past=None if past_key_values is None else past_key_values[index]
    layer_result=layer(
     x,attention_mask=attention_mask,past_key_value=past,
     position_offset=past_len,position_ids=position_ids,use_cache=use_cache,
     cognitive_state_vectors=cognitive_state_vectors,
     cognitive_state_mask=cognitive_state_mask,
     cognitive_state_mode=cognitive_state_mode,position_ids_validated=True,
    )
    if use_cache:
     x,present,aux_loss,router_stats=layer_result
     presents.append(present)
    else:
     x,aux_loss,router_stats=layer_result
    if aux_loss is not None:
     moe_aux_losses.append(aux_loss)
    if router_stats is not None:
     moe_router_stats.append(router_stats)
   final_hidden=self.final_norm(x)
   result={}
   if compute_logits:
    logits=self.lm_head(final_hidden)
    result["logits"]=logits
   elif labels is not None:
    raise ValueError("labels require compute_logits=True")
   if return_hidden_states or not compute_logits:
    result["hidden_states"]=final_hidden
   if use_cache: result["past_key_values"]=tuple(presents)
   if moe_aux_losses:
    result["moe_aux_loss"]=torch.stack(moe_aux_losses).mean()
    result["moe_router_stats"]=moe_router_stats
   if labels is not None:
    if labels.shape!=logits.shape[:2]:
     raise ValueError("labels must match combined context/input sequence")
    if attention_mask is not None: labels=labels.masked_fill(~attention_mask.bool(),-100)
    shifted_labels=labels[:,1:].contiguous().view(-1)
    if shifted_labels.numel()==0 or not torch.any(shifted_labels!=-100):
     raise ValueError("labels must contain at least one next-token target")
    language_model_loss=F.cross_entropy(
     logits[:,:-1,:].contiguous().view(-1,logits.size(-1)),
     shifted_labels,ignore_index=-100,
    )
    result["language_model_loss"]=language_model_loss
    result["loss_token_count"]=int((shifted_labels!=-100).sum().item())
    result["loss_sum"]=language_model_loss * result["loss_token_count"]
    result["loss"]=language_model_loss + result.get(
     "moe_aux_loss",torch.zeros((),device=language_model_loss.device,dtype=language_model_loss.dtype)
    )
   if context_input_ids is not None: result["input_token_offset"]=context_input_ids.shape[1]
   return result
  @torch.no_grad()
  def generate(
   self,input_ids,*,max_new_tokens,eos_token_id=None,
   temperature=0.0,top_k=None,top_p=1.0,
   context_input_ids=None,context_type_ids=None,context_attention_mask=None,
   cognitive_state_vectors=None,cognitive_state_mask=None,
   cognitive_state_input_ids=None,cognitive_state_type_ids=None,
   cognitive_state_attention_mask=None,cognitive_state_mode="pooled",
  ):
   """Greedy or temperature/top-k/top-p sampling with bounded KV cache."""
   if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
    raise ValueError("max_new_tokens must be a non-negative integer")
   if isinstance(temperature, bool) or not isinstance(temperature,(int,float)) or not math.isfinite(float(temperature)) or temperature<0:
    raise ValueError("temperature must be finite and non-negative")
   if top_k is not None and (isinstance(top_k,bool) or not isinstance(top_k,int) or top_k<=0):
    raise ValueError("top_k must be a positive integer when supplied")
   if isinstance(top_p, bool) or not isinstance(top_p,(int,float)) or not math.isfinite(float(top_p)) or not 0<float(top_p)<=1:
    raise ValueError("top_p must be in (0, 1]")
   if eos_token_id is not None and (
    isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int)
    or not 0 <= eos_token_id < self.config.vocab_size
   ):
    raise ValueError("eos_token_id must be a valid vocabulary token ID")
   if cognitive_state_mode not in ("pooled", "cross_attention"):
    raise ValueError("cognitive_state_mode must be 'pooled' or 'cross_attention'")
   record_fields=(cognitive_state_input_ids,cognitive_state_type_ids,cognitive_state_attention_mask)
   if any(value is not None for value in record_fields):
    if not all(value is not None for value in record_fields):
     raise ValueError("cognitive state token records require all three tensors")
    if cognitive_state_vectors is not None or cognitive_state_mask is not None:
     raise ValueError("cannot mix token records and pre-encoded vectors")
    cognitive_state_vectors,cognitive_state_mask=self.encode_cognitive_state_records(*record_fields)
   if cognitive_state_vectors is None and cognitive_state_mode != "pooled":
    raise ValueError("non-default cognitive state mode requires state inputs")
   if not isinstance(input_ids, torch.Tensor):
    raise TypeError("input_ids must be a torch.Tensor")
   if input_ids.dtype not in (torch.int32, torch.int64):
    raise TypeError("input_ids must use an integer tensor dtype")
   if input_ids.ndim != 2 or input_ids.shape[0] <= 0 or input_ids.shape[1] <= 0:
    raise ValueError("input_ids must be a non-empty [batch, sequence] tensor")
   if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
    raise ValueError("input_ids contain a token outside the model vocabulary")
   context_length=0
   if context_input_ids is not None:
    if context_input_ids.ndim!=2 or context_input_ids.shape[0]!=input_ids.shape[0]:
     raise ValueError("context_input_ids must be [batch, context_sequence]")
    if context_type_ids is None or context_type_ids.shape!=context_input_ids.shape:
     raise ValueError("context_type_ids must match context_input_ids")
    context_length=context_input_ids.shape[1]
    if context_length>=self.config.max_seq_len:
     raise ValueError("cognitive context must leave room for at least one text token")
   elif context_type_ids is not None or context_attention_mask is not None:
    raise ValueError("context_type_ids/context_attention_mask require context_input_ids")
   text_window=self.config.max_seq_len-context_length
   if input_ids.shape[1] > text_window:
    raise ValueError(
     "input prompt exceeds the available text window; truncate it explicitly before generation"
    )
   was_training=self.training
   self.eval()
   try:
    result=input_ids
    cache=None
    cache_mask=None
    generated=0
    finished=torch.zeros((input_ids.shape[0],),device=input_ids.device,dtype=torch.bool)
    while generated<max_new_tokens:
     if cache is None:
      text_window_ids=result[:,-text_window:]
      output=self(
       text_window_ids,context_input_ids=context_input_ids,
       context_type_ids=context_type_ids,context_attention_mask=context_attention_mask,
       cognitive_state_vectors=cognitive_state_vectors,cognitive_state_mask=cognitive_state_mask,
       cognitive_state_mode=cognitive_state_mode,use_cache=True,
      )
      cache=output["past_key_values"]
      if context_length:
       context_mask=context_attention_mask
       if context_mask is None:
        context_mask=torch.ones(
         (input_ids.shape[0],context_length),device=input_ids.device,dtype=torch.long
        )
       cache_mask=torch.cat((
        context_mask.to(torch.long),
        torch.ones(text_window_ids.shape,device=input_ids.device,dtype=torch.long),
       ),dim=1)
      else:
       cache_mask=torch.ones(
        (input_ids.shape[0],text_window_ids.shape[1]),device=input_ids.device,dtype=torch.long
       )
     else:
      cache_len=cache[0][0].shape[2]
      if cache_len>=self.config.max_seq_len:
       # Rebuild the bounded sliding window in this iteration. Continuing
       # here would repeatedly prefill a full window without ever sampling
       # the next token, causing generation to stall forever at the boundary.
       cache=None
       cache_mask=None
      if cache is None:
       text_window_ids=result[:,-text_window:]
       output=self(
        text_window_ids,context_input_ids=context_input_ids,
        context_type_ids=context_type_ids,context_attention_mask=context_attention_mask,
        cognitive_state_vectors=cognitive_state_vectors,cognitive_state_mask=cognitive_state_mask,
        cognitive_state_mode=cognitive_state_mode,use_cache=True,
       )
       cache=output["past_key_values"]
       if context_length:
        context_mask=context_attention_mask
        if context_mask is None:
         context_mask=torch.ones(
          (input_ids.shape[0],context_length),device=input_ids.device,dtype=torch.long
         )
        cache_mask=torch.cat((
         context_mask.to(torch.long),
         torch.ones(text_window_ids.shape,device=input_ids.device,dtype=torch.long),
        ),dim=1)
       else:
        cache_mask=torch.ones(
         (input_ids.shape[0],text_window_ids.shape[1]),device=input_ids.device,dtype=torch.long
        )
      else:
       new_token=result[:,-1:]
       cache_mask=torch.cat((
        cache_mask,torch.ones((input_ids.shape[0],1),device=input_ids.device,dtype=cache_mask.dtype)
       ),dim=1)
       output=self(
        new_token,past_key_values=cache,attention_mask=cache_mask,use_cache=True,
        cognitive_state_vectors=cognitive_state_vectors,cognitive_state_mask=cognitive_state_mask,
        cognitive_state_mode=cognitive_state_mode,
       )
       cache=output["past_key_values"]
     logits=output["logits"][:,-1,:]
     if temperature == 0:
      nxt=torch.argmax(logits,dim=-1,keepdim=True)
     else:
      logits=logits/float(temperature)
      if top_k is not None and top_k<logits.shape[-1]:
       threshold=torch.topk(logits,top_k,dim=-1).values[:,-1,None]
       logits=logits.masked_fill(logits<threshold,float("-inf"))
      if top_p<1.0:
       sorted_logits,sorted_indices=torch.sort(logits,descending=True,dim=-1)
       sorted_probs=torch.softmax(sorted_logits,dim=-1)
       remove=sorted_probs.cumsum(dim=-1)-sorted_probs>float(top_p)
       remove[...,0]=False
       sorted_logits=sorted_logits.masked_fill(remove,float("-inf"))
       filtered=torch.full_like(logits,float("-inf"))
       filtered.scatter_(dim=-1,index=sorted_indices,src=sorted_logits)
       logits=filtered
      probabilities=torch.softmax(logits,dim=-1)
      nxt=torch.multinomial(probabilities,num_samples=1)
     if eos_token_id is not None:
      # Finished rows must not resume sampling while other batch rows continue.
      nxt=torch.where(finished[:,None],torch.full_like(nxt,eos_token_id),nxt)
     result=torch.cat((result,nxt),dim=1)
     generated+=1
     if eos_token_id is not None:
      finished=finished | (nxt.squeeze(-1)==eos_token_id)
      if torch.all(finished): break
    return result
   finally:
    self.train(was_training)

else:
 class ADGINativeTransformer:
  def __init__(self,*args,**kwargs): raise RuntimeError("PyTorch is required for ADGI native Transformer") from _TORCH_IMPORT_ERROR

def build_model(config):
 config.validate()
 if torch is None: raise RuntimeError("PyTorch is required for ADGI native Transformer") from _TORCH_IMPORT_ERROR
 return ADGINativeTransformer(config)
def count_parameters(model):
 if torch is None: raise RuntimeError("PyTorch is required")
 return sum(p.numel() for p in model.parameters() if p.requires_grad)
