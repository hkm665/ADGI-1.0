"""ADGI-native decoder-only Transformer research implementation."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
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

@dataclass(frozen=True)
class NativeTransformerConfig:
 vocab_size:int=260
 d_model:int=256
 n_layers:int=6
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
 enable_lcsi_role_conditioning:bool=False
 enable_lcsi_role_output_readout:bool=False
 enable_lcsi_role_only_queries:bool=False
 activation_checkpointing:bool=False
 ffn_type:str="swiglu"
 moe_num_experts:int=4
 moe_top_k:int=2
 moe_aux_loss_coefficient:float=0.01
 moe_max_routed_tokens:int=16384
 reserved_token_ids:tuple[int,...]=()
 def __post_init__(self):
  # JSON checkpoint configs deserialize tuples as lists; canonicalize them
  # immediately so the frozen config remains immutable and round-trippable.
  if isinstance(self.reserved_token_ids,list):
   object.__setattr__(self,"reserved_token_ids",tuple(self.reserved_token_ids))
 def validate(self):
  if self.vocab_size<4 or self.d_model<=0 or self.n_layers<=0 or self.n_heads<=0: raise ValueError("invalid model dimensions")
  if not isinstance(self.reserved_token_ids,tuple): raise ValueError("reserved_token_ids must be an immutable tuple")
  if any(isinstance(token_id,bool) or not isinstance(token_id,int) or token_id<260 or token_id>=self.vocab_size for token_id in self.reserved_token_ids): raise ValueError("reserved_token_ids must be non-byte-fallback vocabulary IDs in [260, vocab_size)")
  if len(set(self.reserved_token_ids))!=len(self.reserved_token_ids): raise ValueError("reserved_token_ids must be unique")
  if self.d_model%self.n_heads: raise ValueError("d_model must be divisible by n_heads")
  if self.n_kv_heads<=0 or self.n_heads%self.n_kv_heads: raise ValueError("n_heads must be divisible by n_kv_heads")
  if (self.d_model//self.n_heads)%2: raise ValueError("head_dim must be even for RoPE")
  if self.context_types<6: raise ValueError("context_types must cover all ADGI context channels")
  if not isinstance(self.enable_lcsi_role_conditioning,bool): raise ValueError("enable_lcsi_role_conditioning must be boolean")
  if self.enable_lcsi_role_conditioning and not self.enable_lcsi: raise ValueError("LCSI role conditioning requires enable_lcsi=True")
  if not isinstance(self.enable_lcsi_role_output_readout,bool): raise ValueError("enable_lcsi_role_output_readout must be boolean")
  if self.enable_lcsi_role_output_readout and not self.enable_lcsi_role_conditioning: raise ValueError("LCSI role output readout requires enable_lcsi_role_conditioning=True")
  if not isinstance(self.enable_lcsi_role_only_queries,bool): raise ValueError("enable_lcsi_role_only_queries must be boolean")
  if self.enable_lcsi_role_only_queries and not self.enable_lcsi_role_conditioning: raise ValueError("LCSI role-only queries require enable_lcsi_role_conditioning=True")
  if self.d_ff<=0 or self.max_seq_len<=0 or self.rope_theta<=0: raise ValueError("invalid sequence or FFN configuration")
  if self.max_position_embeddings is not None and (isinstance(self.max_position_embeddings,bool) or not isinstance(self.max_position_embeddings,int) or self.max_position_embeddings<=0): raise ValueError("max_position_embeddings must be a positive integer when set")
  if self.max_position_embeddings is not None and self.max_position_embeddings<self.max_seq_len: raise ValueError("max_position_embeddings must be >= max_seq_len")
  if not 0<=self.dropout<1: raise ValueError("dropout must be in [0,1)")
  if not isinstance(self.enable_lcsi,bool): raise ValueError("enable_lcsi must be a boolean")
  if not isinstance(self.activation_checkpointing,bool): raise ValueError("activation_checkpointing must be a boolean")
  if self.activation_checkpointing and self.ffn_type != "swiglu":
   raise ValueError("activation checkpointing currently supports only dense SwiGLU; MoE requires a separately validated checkpoint contract")
  if self.ffn_type not in ("swiglu","moe"): raise ValueError("ffn_type must be 'swiglu' or 'moe'")
  for name,value in (("moe_num_experts",self.moe_num_experts),("moe_top_k",self.moe_top_k),("moe_max_routed_tokens",self.moe_max_routed_tokens)):
   if isinstance(value,bool) or not isinstance(value,int) or value<=0: raise ValueError(f"{name} must be a positive integer")
  if self.moe_top_k>self.moe_num_experts: raise ValueError("moe_top_k cannot exceed moe_num_experts")
  if (isinstance(self.moe_aux_loss_coefficient,bool) or not isinstance(self.moe_aux_loss_coefficient,(int,float))
      or not math.isfinite(float(self.moe_aux_loss_coefficient)) or self.moe_aux_loss_coefficient<0):
   raise ValueError("moe_aux_loss_coefficient must be finite and non-negative")
 def to_dict(self): return asdict(self)
 @classmethod
 def adgi_48l_profile(cls, **overrides):
  """Return the canonical 48-layer ADGI base-model profile.

  Long raw requests are handled by the hierarchical context pipeline;
  max_seq_len is the bounded active evidence window, not the raw request size.
  """
  if "n_layers" in overrides and overrides["n_layers"] != 48:
   raise ValueError("canonical ADGI profile is fixed at exactly 48 physical layers")
  values={"n_layers":48,"max_seq_len":4096,"max_position_embeddings":1_000_000}
  values.update(overrides)
  config=cls(**values)
  config.validate()
  return config
 @classmethod
 def adgi_test_profile(cls, **overrides):
  """Return an explicitly small profile for unit tests and local development."""
  values={"n_layers":2,"max_seq_len":128}
  values.update(overrides)
  config=cls(**values)
  config.validate()
  return config
 @classmethod
 def adgi_80l_profile(cls, **overrides):
  """Return the 80-layer bounded-context research profile.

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
  ids=[b+4 for b in text.encode("utf-8")]
  return ([self.BOS] if add_bos else [])+ids+([self.EOS] if add_eos else [])
 def decode(self,ids):
  data=bytearray()
  for token in ids:
   value=int(token)
   if value>=4: data.append(value-4)
  return data.decode("utf-8",errors="replace")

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
  def forward(self,x,*,position_offset=0,position_ids=None,position_ids_validated=False,attention_mask=None,segment_ids=None,past_key_value=None,use_cache=False):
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
   if segment_ids is not None:
    if past_len or segment_ids.shape!=(b,t) or segment_ids.device!=x.device:
     raise ValueError("segment_ids must match current [batch, sequence] and cannot be used with KV cache")
    if segment_ids.is_floating_point() or segment_ids.is_complex() or segment_ids.dtype==torch.bool:
     raise ValueError("segment_ids must use an integer dtype")
    if segment_ids.numel() and segment_ids.min() < -1:
     raise ValueError("segment_ids values must be -1 (padding) or non-negative")
    valid_segments=segment_ids.ge(0)
    same_segment=segment_ids[:,None,:,None].eq(segment_ids[:,None,None,:])
    allowed=allowed & same_segment & valid_segments[:,None,:,None] & valid_segments[:,None,None,:]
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
   self.cognitive_state_role_only_queries=c.enable_lcsi_role_only_queries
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
  def forward(self,x,attention_mask=None,*,segment_ids=None,past_key_value=None,position_offset=0,position_ids=None,position_ids_validated=False,use_cache=False,
              cognitive_state_vectors=None,cognitive_state_mask=None,cognitive_state_mode="pooled",
              cognitive_state_role_embeddings=None,cognitive_state_role_query_mask=None): 
   attention_result=self.attention(
    self.attn_norm(x),attention_mask=attention_mask,segment_ids=segment_ids,past_key_value=past_key_value,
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
   if cognitive_state_role_embeddings is not None:
    if cognitive_state_role_embeddings.shape!=x.shape:
     raise ValueError("cognitive_state_role_embeddings must match current hidden states")
    if cognitive_state_role_embeddings.device!=x.device or cognitive_state_role_embeddings.dtype!=x.dtype:
     raise ValueError("cognitive_state_role_embeddings must match hidden-state device and dtype")
   if cognitive_state_role_query_mask is not None:
    if cognitive_state_role_query_mask.shape!=x.shape[:2] or cognitive_state_role_query_mask.device!=x.device:
     raise ValueError("cognitive_state_role_query_mask must match current hidden-state positions and device")
    if cognitive_state_role_query_mask.dtype!=torch.bool:
     raise ValueError("cognitive_state_role_query_mask must be boolean")
   elif self.cognitive_state_role_only_queries and cognitive_state_role_embeddings is not None:
    raise ValueError("role-only queries require an output-role query mask")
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
      if cognitive_state_role_embeddings is None:
       query_hidden=x
      elif self.cognitive_state_role_only_queries:
       if cognitive_state_role_query_mask is None:
        raise ValueError("role-only queries require an output-role query mask")
       query_hidden=torch.where(cognitive_state_role_query_mask.unsqueeze(-1),cognitive_state_role_embeddings,x)
      else:
       query_hidden=x+cognitive_state_role_embeddings
      q=self.cognitive_state_cross_q(query_hidden).view(b,t,heads,head_dim).transpose(1,2)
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
   elif cognitive_state_role_embeddings is not None:
    raise ValueError("cognitive_state_role_embeddings requires cognitive_state_vectors")
   if use_cache:
    return x,present,moe_aux_loss,moe_router_stats
   return x,moe_aux_loss,moe_router_stats
 class ADGINativeTransformer(nn.Module):
  def __init__(self,config):
   super().__init__(); config.validate(); self.config=config
   self.register_buffer(
    "_reserved_token_id_tensor",
    torch.tensor(config.reserved_token_ids,dtype=torch.long),
    persistent=False,
   )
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
    if config.enable_lcsi_role_conditioning:
     self.cognitive_state_role_embedding=nn.Embedding(3,config.d_model,padding_idx=0)
   self.apply(self._init_weights)
   # A zero-initialized residual output preserves the pre-encoder behavior for
   # existing LCSI checkpoints while allowing the typed record encoder to learn.
   if config.enable_lcsi:
    nn.init.zeros_(self.cognitive_state_record_mlp[2].weight)
    nn.init.zeros_(self.cognitive_state_record_mlp[2].bias)
    if config.enable_lcsi_role_conditioning:
     nn.init.zeros_(self.cognitive_state_role_embedding.weight)
   if config.tie_embeddings: self.lm_head.weight=self.token_embedding.weight
  def _reject_reserved_input_ids(self,input_ids,field_name):
   if self._reserved_token_id_tensor.numel() and input_ids.numel():
    if input_ids.device!=self._reserved_token_id_tensor.device:
     raise ValueError(f"{field_name} must be on the model device")
    if torch.isin(input_ids,self._reserved_token_id_tensor).any().item():
     raise ValueError(f"{field_name} contains a reserved token ID")
  def _mask_reserved_logits(self,logits):
   if not self._reserved_token_id_tensor.numel():
    return logits
   return logits.index_fill(-1,self._reserved_token_id_tensor,float("-inf"))
  @staticmethod
  def _init_weights(m):
   if isinstance(m,(nn.Linear,nn.Embedding)): nn.init.normal_(m.weight,mean=0.0,std=0.02)
  def encode_cognitive_state_records(self,input_ids,type_ids,attention_mask):
   """Encode typed state records with the model's shared token/type embeddings.

   Shapes are [batch, records, tokens]. Each record becomes one masked-mean
   vector; an all-masked record is returned with a false record mask.
   """
   if not self.config.enable_lcsi:
    raise ValueError("cognitive state encoding requires enable_lcsi=True")
   if input_ids.ndim!=3 or type_ids.shape!=input_ids.shape or attention_mask.shape!=input_ids.shape:
    raise ValueError("state input_ids, type_ids and attention_mask must share [batch, records, tokens] shape")
   if input_ids.shape[0]<=0 or input_ids.shape[1]<=0 or input_ids.shape[2]<=0:
    raise ValueError("cognitive state record dimensions must be non-empty")
   if input_ids.device!=type_ids.device or input_ids.device!=attention_mask.device:
    raise ValueError("cognitive state tensors must share a device")
   if input_ids.is_floating_point() or input_ids.is_complex() or input_ids.dtype==torch.bool:
    raise ValueError("cognitive state input_ids must use an integer dtype")
   if type_ids.is_floating_point() or type_ids.is_complex() or type_ids.dtype==torch.bool:
    raise ValueError("cognitive state type_ids must use an integer dtype")
   if input_ids.numel() and (input_ids.min()<0 or input_ids.max()>=self.config.vocab_size):
    raise ValueError("cognitive state token ID outside vocabulary")
   self._reject_reserved_input_ids(input_ids,"cognitive state input_ids")
   if type_ids.numel() and (type_ids.min()<0 or type_ids.max()>=self.config.context_types):
    raise ValueError("cognitive state type ID outside configured channels")
   if attention_mask.is_floating_point() and not torch.isfinite(attention_mask).all().item():
    raise ValueError("cognitive state attention mask must be finite")
   if not torch.all((attention_mask==0)|(attention_mask==1)).item():
    raise ValueError("cognitive state attention mask must contain only zero/one values")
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
   cognitive_state_mode="pooled",cognitive_state_role_ids=None,position_ids=None,
  ):
   """Run an explicit half-open layer range over already embedded hidden states.

   This is the execution primitive for staged context algorithms such as PICE.
   It deliberately does not create/use KV cache or logits. Intermediate ranges
   return pre-final-norm states; a range ending at n_layers applies final_norm.
   cognitive_state_role_ids, when supplied, align with hidden-state positions:
   0=neutral, 1=content output slot, 2=channel output slot.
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
   if (self.config.enable_lcsi_role_output_readout or self.config.enable_lcsi_role_only_queries) and cognitive_state_vectors is None:
    raise ValueError("LCSI role output readout/role-only queries require cognitive_state_vectors")
   if (self.config.enable_lcsi_role_output_readout or self.config.enable_lcsi_role_only_queries) and cognitive_state_role_ids is None:
    raise ValueError("LCSI role output readout/role-only queries require cognitive_state_role_ids")
   cognitive_state_role_embeddings=None
   cognitive_state_role_query_mask=None
   if cognitive_state_role_ids is not None:
    if not self.config.enable_lcsi_role_conditioning or cognitive_state_vectors is None:
     raise ValueError("cognitive_state_role_ids require role-conditioned LCSI state inputs")
    if cognitive_state_mode!="cross_attention":
     raise ValueError("cognitive_state_role_ids require cross_attention mode")
    if cognitive_state_role_ids.shape!=hidden_states.shape[:2] or cognitive_state_role_ids.device!=hidden_states.device:
     raise ValueError("cognitive_state_role_ids must match hidden-state batch/sequence and device")
    if cognitive_state_role_ids.is_floating_point() or cognitive_state_role_ids.is_complex() or cognitive_state_role_ids.dtype==torch.bool:
     raise ValueError("cognitive_state_role_ids must use an integer dtype")
    if cognitive_state_role_ids.numel() and (cognitive_state_role_ids.min()<0 or cognitive_state_role_ids.max()>=3):
     raise ValueError("cognitive_state_role_ids must be 0 (neutral), 1 (content), or 2 (channel)")
    cognitive_state_role_embeddings=self.cognitive_state_role_embedding(cognitive_state_role_ids.long())
    cognitive_state_role_query_mask=cognitive_state_role_ids.ne(0)
   presents=[]
   aux_losses=[]
   router_stats=[]
   x=hidden_states
   for index in range(layer_start,layer_end):
    x,aux_loss,stats=self.layers[index](
     x,attention_mask=attention_mask,
     cognitive_state_vectors=cognitive_state_vectors,
     cognitive_state_mask=cognitive_state_mask,
     cognitive_state_mode=cognitive_state_mode,
     cognitive_state_role_embeddings=cognitive_state_role_embeddings,
     cognitive_state_role_query_mask=cognitive_state_role_query_mask,
     position_ids=position_ids,position_ids_validated=True,
    )
    if aux_loss is not None: aux_losses.append(aux_loss)
    if stats is not None: router_stats.append(stats)
   if layer_end==self.config.n_layers:
    if self.config.enable_lcsi_role_output_readout and cognitive_state_role_embeddings is not None:
     x=x+cognitive_state_role_embeddings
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
   cognitive_state_attention_mask=None,cognitive_state_mode="pooled",cognitive_state_role_ids=None,
   position_ids=None,segment_ids=None,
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
   cognitive_state_role_embeddings=None
   cognitive_state_role_query_mask=None
   if self.config.enable_lcsi_role_only_queries:
    if cognitive_state_vectors is None:
     raise ValueError("LCSI role-only queries require cognitive_state_vectors")
    if cognitive_state_role_ids is None:
     raise ValueError("LCSI role-only queries require cognitive_state_role_ids")
   if cognitive_state_role_ids is not None:
    if not self.config.enable_lcsi_role_conditioning or cognitive_state_vectors is None:
     raise ValueError("cognitive_state_role_ids require enable_lcsi_role_conditioning and LCSI state inputs")
    if cognitive_state_mode!="cross_attention":
     raise ValueError("cognitive_state_role_ids require cross_attention mode")
    if cognitive_state_role_ids.shape!=input_ids.shape or cognitive_state_role_ids.device!=input_ids.device:
     raise ValueError("cognitive_state_role_ids must match input_ids shape and device")
    if cognitive_state_role_ids.is_floating_point() or cognitive_state_role_ids.is_complex() or cognitive_state_role_ids.dtype==torch.bool:
     raise ValueError("cognitive_state_role_ids must use an integer dtype")
    if cognitive_state_role_ids.numel() and (cognitive_state_role_ids.min()<0 or cognitive_state_role_ids.max()>=3):
     raise ValueError("cognitive_state_role_ids must be 0 (neutral), 1 (content), or 2 (channel)")
    cognitive_state_role_embeddings=self.cognitive_state_role_embedding(cognitive_state_role_ids.long())
    cognitive_state_role_query_mask=cognitive_state_role_ids.ne(0)
   if input_ids.ndim!=2: raise ValueError("input_ids must be [batch, sequence]")
   if segment_ids is not None:
    if segment_ids.shape!=input_ids.shape or segment_ids.device!=input_ids.device:
     raise ValueError("segment_ids must match input_ids shape and device")
    if segment_ids.is_floating_point() or segment_ids.is_complex() or segment_ids.dtype==torch.bool:
     raise ValueError("segment_ids must use an integer dtype")
    if segment_ids.numel() and segment_ids.min() < -1:
     raise ValueError("segment_ids values must be -1 (padding) or non-negative")
    if position_ids is None:
     raise ValueError("packed segment_ids require explicit reset position_ids")
    if use_cache or past_key_values is not None or context_input_ids is not None:
     raise ValueError("segment_ids cannot be combined with KV cache or cognitive context prefix")
   if input_ids.numel() and (input_ids.min()<0 or input_ids.max()>=self.config.vocab_size):
    raise ValueError("token ID outside vocabulary")
   self._reject_reserved_input_ids(input_ids,"input_ids")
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
    if cognitive_state_vectors.ndim!=3 or cognitive_state_vectors.shape[0]!=input_ids.shape[0] or cognitive_state_vectors.shape[2]!=self.config.d_model:
     raise ValueError("cognitive_state_vectors must be [batch, state_sequence, d_model]")
    if cognitive_state_vectors.device!=input_ids.device:
     raise ValueError("cognitive_state_vectors must be on the input device")
    if cognitive_state_mask is not None and cognitive_state_mask.shape!=cognitive_state_vectors.shape[:2]:
     raise ValueError("cognitive_state_mask must match cognitive state sequence")
    if cognitive_state_mask is not None and cognitive_state_mask.device!=input_ids.device:
     raise ValueError("cognitive_state_mask must be on the input device")
   elif cognitive_state_mask is not None:
    raise ValueError("cognitive_state_mask requires cognitive_state_vectors")
   if context_input_ids is not None:
    if context_input_ids.ndim!=2 or context_input_ids.shape[0]!=input_ids.shape[0]:
     raise ValueError("context_input_ids must be [batch, context_sequence]")
    if context_type_ids is None or context_type_ids.shape!=context_input_ids.shape:
     raise ValueError("context_type_ids must match context_input_ids")
    if context_input_ids.numel() and (context_input_ids.min()<0 or context_input_ids.max()>=self.config.vocab_size):
     raise ValueError("context token ID outside vocabulary")
    self._reject_reserved_input_ids(context_input_ids,"context_input_ids")
    if context_type_ids.numel() and (context_type_ids.min()<0 or context_type_ids.max()>=self.config.context_types):
     raise ValueError("context type ID outside configured channels")
    if context_attention_mask is not None:
     if context_attention_mask.shape!=context_input_ids.shape: raise ValueError("context_attention_mask must match context_input_ids")
     if context_attention_mask.device!=input_ids.device: raise ValueError("context_attention_mask must be on the input device")
    context=self.token_embedding(context_input_ids)+self.context_type_embedding(context_type_ids)
    x=torch.cat((context,x),dim=1)
    if cognitive_state_role_embeddings is not None:
     neutral_prefix=torch.zeros(
      (input_ids.shape[0],context_input_ids.shape[1],self.config.d_model),
      device=input_ids.device,dtype=x.dtype,
     )
     cognitive_state_role_embeddings=torch.cat((neutral_prefix,cognitive_state_role_embeddings),dim=1)
     cognitive_state_role_query_mask=torch.cat((
      torch.zeros((input_ids.shape[0],context_input_ids.shape[1]),device=input_ids.device,dtype=torch.bool),
      cognitive_state_role_query_mask,
     ),dim=1)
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
    if (self.config.activation_checkpointing and self.training and torch.is_grad_enabled()
         and not use_cache and past_key_values is None):
     # Bind each block at the call site and pass recurrent state explicitly so
     # gradients flow through both hidden states and LCSI state inputs.
     from torch.utils.checkpoint import checkpoint
     def run_dense_block(hidden,state_vectors,role_embeddings,role_query_mask,block=layer):
      result=block(
       hidden,attention_mask=attention_mask,segment_ids=segment_ids,past_key_value=None,
       position_offset=past_len,position_ids=position_ids,use_cache=False,
       cognitive_state_vectors=state_vectors,cognitive_state_mask=cognitive_state_mask,
       cognitive_state_mode=cognitive_state_mode,
       cognitive_state_role_embeddings=role_embeddings,
       cognitive_state_role_query_mask=role_query_mask,
       position_ids_validated=True,
      )
      return result[0]
     x=checkpoint(
      run_dense_block,x,cognitive_state_vectors,cognitive_state_role_embeddings,cognitive_state_role_query_mask,
      use_reentrant=False,preserve_rng_state=True,
     )
     aux_loss=router_stats=None
    else:
     layer_result=layer(
      x,attention_mask=attention_mask,segment_ids=segment_ids,past_key_value=past,
      position_offset=past_len,position_ids=position_ids,use_cache=use_cache,
      cognitive_state_vectors=cognitive_state_vectors,
      cognitive_state_mask=cognitive_state_mask,
      cognitive_state_mode=cognitive_state_mode,
      cognitive_state_role_embeddings=cognitive_state_role_embeddings,
      cognitive_state_role_query_mask=cognitive_state_role_query_mask,
      position_ids_validated=True,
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
   if self.config.enable_lcsi_role_output_readout:
    if cognitive_state_vectors is None or cognitive_state_role_embeddings is None:
     raise ValueError("LCSI role output readout requires cognitive state vectors and role IDs")
    if cognitive_state_role_embeddings.shape!=x.shape:
     raise ValueError("LCSI role output readout embeddings must match the combined context/input sequence")
    x=x+cognitive_state_role_embeddings
   final_hidden=self.final_norm(x)
   result={}
   if compute_logits:
    logits=self.lm_head(final_hidden)
    logits=self._mask_reserved_logits(logits)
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
    if self._reserved_token_id_tensor.numel() and shifted_labels.numel():
     if shifted_labels.device!=self._reserved_token_id_tensor.device:
      raise ValueError("labels must be on the model device")
     if torch.isin(shifted_labels,self._reserved_token_id_tensor).any().item():
      raise ValueError("reserved token ID cannot be a training target")
    if shifted_labels.numel()==0 or not torch.any(shifted_labels!=-100):
     raise ValueError("labels must contain at least one next-token target")
    language_model_loss=F.cross_entropy(
     logits[:,:-1,:].contiguous().view(-1,logits.size(-1)),
     shifted_labels,ignore_index=-100,
    )
    result["language_model_loss"]=language_model_loss
    result["loss"]=language_model_loss + result.get(
     "moe_aux_loss",torch.zeros((),device=language_model_loss.device,dtype=language_model_loss.dtype)
    )
   if context_input_ids is not None: result["input_token_offset"]=context_input_ids.shape[1]
   return result
  @torch.no_grad()
  def generate(
   self,input_ids,*,max_new_tokens,eos_token_id=None,
   context_input_ids=None,context_type_ids=None,context_attention_mask=None,
   cognitive_state_vectors=None,cognitive_state_mask=None,
   cognitive_state_input_ids=None,cognitive_state_type_ids=None,
   cognitive_state_attention_mask=None,cognitive_state_mode="pooled",
   cognitive_state_role_ids=None,
  ):
   """Greedy generation with a bounded KV cache and optional cognitive prefix.

   Role-conditioned LCSI accepts a complete role-ID schedule spanning the prompt
   and all requested generated positions; the cache path slices it per step.
   """
   if max_new_tokens<0: raise ValueError("max_new_tokens must be non-negative")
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
   if input_ids.ndim!=2: raise ValueError("input_ids must be [batch, sequence]")
   if cognitive_state_role_ids is not None:
    if not self.config.enable_lcsi or cognitive_state_vectors is None:
     raise ValueError("cognitive_state_role_ids require LCSI state inputs")
    if cognitive_state_mode!="cross_attention":
     raise ValueError("cognitive_state_role_ids require cross_attention mode")
    if cognitive_state_role_ids.ndim!=2 or cognitive_state_role_ids.shape[0]!=input_ids.shape[0]:
     raise ValueError("cognitive_state_role_ids must be [batch, prompt+generation sequence]")
    if cognitive_state_role_ids.shape[1]!=input_ids.shape[1]+max_new_tokens:
     raise ValueError("generate cognitive_state_role_ids must cover prompt plus max_new_tokens")
    if cognitive_state_role_ids.device!=input_ids.device:
     raise ValueError("cognitive_state_role_ids must be on the input device")
    if cognitive_state_role_ids.is_floating_point() or cognitive_state_role_ids.is_complex() or cognitive_state_role_ids.dtype==torch.bool:
     raise ValueError("cognitive_state_role_ids must use an integer dtype")
    if cognitive_state_role_ids.numel() and (cognitive_state_role_ids.min()<0 or cognitive_state_role_ids.max()>=3):
     raise ValueError("cognitive_state_role_ids must be 0 (neutral), 1 (content), or 2 (channel)")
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
   was_training=self.training
   self.eval()
   try:
    result=input_ids
    cache=None
    cache_mask=None
    generated=0
    while generated<max_new_tokens:
     if cache is None:
      text_window_ids=result[:,-text_window:]
      role_window=None
      if cognitive_state_role_ids is not None:
       role_start=result.shape[1]-text_window_ids.shape[1]
       role_window=cognitive_state_role_ids[:,role_start:result.shape[1]]
      output=self(
       text_window_ids,context_input_ids=context_input_ids,
       context_type_ids=context_type_ids,context_attention_mask=context_attention_mask,
       cognitive_state_vectors=cognitive_state_vectors,cognitive_state_mask=cognitive_state_mask,
       cognitive_state_mode=cognitive_state_mode,
       cognitive_state_role_ids=role_window,use_cache=True,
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
       cache=None
       continue
      new_token=result[:,-1:]
      cache_mask=torch.cat((
       cache_mask,torch.ones((input_ids.shape[0],1),device=input_ids.device,dtype=cache_mask.dtype)
      ),dim=1)
      role_window=None
      if cognitive_state_role_ids is not None:
       role_index=result.shape[1]-1
       role_window=cognitive_state_role_ids[:,role_index:role_index+1]
      output=self(
       new_token,past_key_values=cache,attention_mask=cache_mask,use_cache=True,
       cognitive_state_vectors=cognitive_state_vectors,cognitive_state_mask=cognitive_state_mask,
       cognitive_state_mode=cognitive_state_mode,
       cognitive_state_role_ids=role_window,
      )
      cache=output["past_key_values"]
     logits=output["logits"][:,-1,:]
     nxt=torch.argmax(logits,dim=-1,keepdim=True)
     result=torch.cat((result,nxt),dim=1)
     generated+=1
     if eos_token_id is not None and torch.all(nxt==eos_token_id): break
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
