"""Typed, provenance-aware context assembly for ADGI-native Transformer."""
from dataclasses import dataclass
from .native_transformer import ByteTokenizer
CHANNELS={"task":0,"constraint":1,"memory":2,"evidence":3,"expert_result":4,"review":5}
@dataclass(frozen=True)
class CognitiveContextItem:
 channel:str
 text:str
 source_ref:str
 trust:str="untrusted"
 def validate(self):
  if self.channel not in CHANNELS: raise ValueError("unsupported context channel")
  if self.trust not in {"untrusted","candidate","verified"}: raise ValueError("unsupported trust label")
  if not isinstance(self.text,str) or not self.text.strip(): raise ValueError("context text must be non-empty")
  if not isinstance(self.source_ref,str) or not self.source_ref.strip(): raise ValueError("source_ref is required")
def encode_cognitive_context(items,tokenizer=None):
 tokenizer=tokenizer or ByteTokenizer()
 ids=[]; types=[]; provenance=[]
 for item in items:
  if not isinstance(item,CognitiveContextItem): raise TypeError("items must contain CognitiveContextItem")
  item.validate()
  encoded=tokenizer.encode("<"+item.channel+":"+item.trust+"> "+item.text+" </"+item.channel+">",add_bos=False)
  start=len(ids); ids.extend(encoded); types.extend([CHANNELS[item.channel]]*len(encoded))
  provenance.append({"channel":item.channel,"source_ref":item.source_ref,"trust":item.trust,"token_start":start,"token_end":len(ids)})
 return {"input_ids":ids,"type_ids":types,"provenance":provenance}
