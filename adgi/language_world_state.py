"""LEGACY baseline: bounded Chinese event-to-world-state regex bridge.

The module turns a small, explicit set of Chinese event constructions into
propositional state deltas. Frames are declared priors, not learned facts. This module is retained only for regression comparison; the default CLI and runtime capability use induced models.
Unknown constructions abstain; purchase price and other unmentioned effects
are never fabricated.
"""
from __future__ import annotations
import hashlib, json, re
from typing import Any

class WorldStateLanguageError(ValueError): pass

_FRAMES = {
    "buy": {"verbs": ["购买了", "购买", "买了", "买入", "买"], "effect": "owns_add", "inverse": "owns_remove"},
    "sell": {"verbs": ["卖掉了", "卖出", "卖了", "出售", "卖掉"], "effect": "owns_remove", "inverse": "owns_add"},
    "give": {"verbs": ["送给了", "交给了", "给了"], "effect": "ownership_transfer", "inverse": None},
    "lose": {"verbs": ["丢失了", "弄丢了", "丢了"], "effect": "owns_remove", "inverse": "owns_add"},
    "create": {"verbs": ["创建了", "建立了", "制作了", "写了"], "effect": "exists_add", "inverse": "exists_remove"},
    "delete": {"verbs": ["删除了", "移除了", "销毁了"], "effect": "exists_remove", "inverse": "exists_add"},
}
_CLASSIFIERS = "个台部本张辆件只条份名把双套块颗支间家座艘枚"
_OBJECT = rf"(?P<object>[\u3400-\u9fffA-Za-z0-9]{{1,16}})"

def _hash(x: Any) -> str:
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def interpret_sentence_to_world_state(text: str, state: dict[str, Any] | None = None) -> dict[str, Any]:
    if not isinstance(text,str) or not text.strip(): raise WorldStateLanguageError("text must be non-empty")
    original=text.strip(); compact=re.sub(r"[，。！？；,.!?;\s]+$","",original)
    current=state or {"facts":[]}
    facts=current.get("facts",[])
    if not isinstance(facts,list): raise WorldStateLanguageError("state.facts must be a list")
    negated=bool(re.search(r"(没有|未曾|并未|不曾)",compact))
    for action,frame in _FRAMES.items():
        for verb in sorted(frame["verbs"],key=len,reverse=True):
            pos=compact.find(verb)
            if pos<0: continue
            actor=compact[:pos].strip(" ，,：:") or "unknown_actor"
            tail=compact[pos+len(verb):]
            # Strip aspect/quantifier/classifier but preserve the noun phrase.
            m=re.match(rf"^(?:了)?(?:一|二|两|三|四|五|六|七|八|九|十|\d+)?[{_CLASSIFIERS}]?{_OBJECT}",tail)
            if not m:
                m=re.match(rf"^(?:了)?{_OBJECT}",tail)
            if not m: continue
            obj=m.group("object").strip()
            if not obj: continue
            recipient=None
            if action=="give":
                recipient_match=re.match(r"^(.{1,12}?)(?:一|两|\d+)?["+_CLASSIFIERS+r"]",tail)
                recipient=recipient_match.group(1) if recipient_match else None
            event={"actor":actor,"action":action,"object":obj,"recipient":recipient,"negated":negated,
                   "source_text":original,"frame_source":"declared_semantic_prior"}
            delta=[]
            if not negated:
                if frame["effect"]=="ownership_transfer" and recipient:
                    delta=[{"op":"remove","predicate":"owns","subject":actor,"object":obj},
                           {"op":"add","predicate":"owns","subject":recipient,"object":obj}]
                elif frame["effect"]=="ownership_transfer":
                    delta=[{"op":"unknown","predicate":"ownership_transfer","subject":actor,"object":obj,
                            "reason":"recipient_not_identified"}]
                else:
                    op="add" if frame["effect"].endswith("add") else "remove"
                    pred="owns" if frame["effect"].startswith("owns") else "exists"
                    subject=actor if pred=="owns" else "world"
                    delta=[{"op":op,"predicate":pred,"subject":subject,"object":obj}]
            new_facts=[dict(x) for x in facts]
            for change in delta:
                if change["op"]=="add":
                    fact={k:change[k] for k in ("predicate","subject","object")}
                    if fact not in new_facts:new_facts.append(fact)
                elif change["op"]=="remove":
                    fact={k:change[k] for k in ("predicate","subject","object")}
                    new_facts=[f for f in new_facts if f!=fact]
            return {"status":"interpreted","event":event,"state_before":{"facts":facts},
                    "state_delta":delta,"state_after":{"facts":new_facts},
                    "unresolved":["purchase_price_and_money_balance" ] if action=="buy" else [],
                    "assumptions":["actor is the text preceding the recognized event verb"],
                    "confidence":"conditional","model_id":"zh-world-"+_hash(_FRAMES)[:16],
                    "grounding":"syntactic event-frame hypothesis; no external observation supplied"}
    return {"status":"unknown","event":None,"state_before":{"facts":facts},"state_delta":[],
            "state_after":{"facts":facts},"unresolved":["event_type","actor","arguments"],
            "reason":"no supported event frame matched; state was not changed","confidence":"unknown"}
