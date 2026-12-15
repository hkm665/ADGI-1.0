"""Weak language-to-world grounding from paired utterance/state observations.

Learns distributional token/effect associations from before/after observations.
This is a deliberately bounded grounding baseline: it does not infer causality
from correlation alone, and reports associations rather than word meanings.
"""
from __future__ import annotations
from collections import defaultdict
from math import log2
from typing import Any

class GroundingError(ValueError):
    pass

def _validate_examples(rows: Any, label: str) -> list[dict[str, Any]]:
    if not isinstance(rows, list) or not rows:
        raise GroundingError(f"{label} must be a non-empty list")
    out=[]
    for i,row in enumerate(rows):
        if not isinstance(row,dict) or not isinstance(row.get("utterance"),str) or not row["utterance"].strip():
            raise GroundingError(f"{label}[{i}] requires a non-empty utterance")
        before,after=row.get("before"),row.get("after")
        if not isinstance(before,dict) or not isinstance(after,dict) or set(before)!=set(after) or not before:
            raise GroundingError(f"{label}[{i}] requires matching non-empty before/after state maps")
        if any(not isinstance(v,(bool,int,float,str)) for v in list(before.values())+list(after.values())):
            raise GroundingError(f"{label}[{i}] state values must be scalar")
        out.append({"id":str(row.get("id",i)),"utterance":row["utterance"],"tokens":row["utterance"].split(),"before":before,"after":after})
    return out

def _effects(row: dict[str,Any]) -> set[str]:
    return {f"{k}:{row['before'][k]}->{row['after'][k]}" for k in row["before"] if row["before"][k] != row["after"][k]}

def _fit(rows: list[dict[str,Any]], min_support: int, threshold: float) -> dict[str,Any]:
    tokens=sorted({t for r in rows for t in r['tokens']}); effects=sorted({e for r in rows for e in _effects(r)})
    models={}; records=[]
    for token in tokens:
        present=[r for r in rows if token in r['tokens']]; absent=[r for r in rows if token not in r['tokens']]
        for effect in effects:
            p=sum(effect in _effects(r) for r in present); n=sum(effect in _effects(r) for r in absent)
            pp=p/len(present) if present else 0.0; pa=n/len(absent) if absent else 0.0
            lift=pp-pa
            accepted=len(present)>=min_support and lift>=threshold
            records.append({"token":token,"effect":effect,"support":len(present),"effect_count_with_token":p,
                            "rate_with_token":round(pp,6),"rate_without_token":round(pa,6),
                            "association_lift":round(lift,6),"accepted":accepted})
            if accepted: models.setdefault(token,[]).append({"effect":effect,"confidence":round(pp,6),"support":len(present),"lift":round(lift,6)})
    return {"token_effects":models,"association_records":records,"token_count":len(tokens),"effect_count":len(effects)}

def _predict(utterance: str, model: dict[str,Any]) -> dict[str,Any]:
    tokens=utterance.split(); contributions=[]
    for token in tokens:
        for item in model['token_effects'].get(token,[]):
            contributions.append({"token":token,**item})
    by_effect=defaultdict(list)
    for c in contributions: by_effect[c['effect']].append(c)
    effects=sorted(by_effect)
    return {"utterance":utterance,"status":"predicted" if effects else "unknown",
            "predicted_effects":effects,"evidence":dict(by_effect),
            "assurance":"Associational prediction only; token effects may be confounded and multi-token interactions are not modeled."}

def _entropy(values: list[str]) -> float:
    if not values:return 0.0
    counts={x:values.count(x) for x in set(values)}; n=len(values)
    return -sum((c/n)*log2(c/n) for c in counts.values())

def propose_discriminating_probe(candidate_models: list[dict[str,Any]], candidates: list[str], costs: dict[str,float] | None=None) -> dict[str,Any]:
    """Choose candidate utterance with highest prediction disagreement per cost."""
    if not isinstance(candidate_models,list) or len(candidate_models)<2: raise GroundingError("at least two candidate_models are required")
    if not isinstance(candidates,list) or not candidates or any(not isinstance(x,str) or not x.strip() for x in candidates): raise GroundingError("candidates must be non-empty utterance strings")
    costs=costs or {}; scored=[]
    for utterance in candidates:
        predictions=[]
        for model in candidate_models:
            mapping=model.get('token_effects',{})
            effects=sorted({e for t in utterance.split() for e in mapping.get(t,[])})
            predictions.append('|'.join(effects) if effects else '<no-effect>')
        disagreement=_entropy(predictions); cost=costs.get(utterance,1.0)
        if not isinstance(cost,(int,float)) or cost<=0: raise GroundingError("probe costs must be positive numbers")
        scored.append({"utterance":utterance,"predictions":predictions,"disagreement_bits":round(disagreement,6),"cost":cost,"information_per_cost":round(disagreement/cost,6)})
    scored.sort(key=lambda x:(x['information_per_cost'],x['disagreement_bits'],x['utterance']),reverse=True)
    best=scored[0]
    return {"status":"probe_proposed" if best['disagreement_bits']>0 else "no_discriminating_probe","selected":best,"ranking":scored,
            "policy":"Choose predicted-outcome disagreement per observation cost; this is a finite candidate-set heuristic, not guaranteed optimal Bayesian experimental design."}

def learn_grounded_events(dataset: dict[str,Any]) -> dict[str,Any]:
    if not isinstance(dataset,dict): raise GroundingError("dataset must be an object")
    train=_validate_examples(dataset.get('training'), 'training'); hold=_validate_examples(dataset.get('holdout'), 'holdout')
    if not isinstance(dataset.get('holdout'),list) or not dataset['holdout']: raise GroundingError('holdout must be a non-empty list')
    min_support=dataset.get('min_support',2); threshold=dataset.get('association_threshold',0.5)
    if not isinstance(min_support,int) or min_support<1: raise GroundingError('min_support must be a positive integer')
    if not isinstance(threshold,(int,float)) or not 0<threshold<=1: raise GroundingError('association_threshold must be in (0,1]')
    model=_fit(train,min_support,float(threshold))
    predictions=[_predict(r['utterance'],model) for r in hold]
    scored=[]
    for r,p in zip(hold,predictions):
        actual=sorted(_effects(r)); predicted=p['predicted_effects']
        scored.append({"id":r['id'],"utterance":r['utterance'],"predicted":predicted,"observed":actual,
                       "exact_match":predicted==actual,"precision":len(set(predicted)&set(actual))/len(predicted) if predicted else (1.0 if not actual else 0.0),
                       "recall":len(set(predicted)&set(actual))/len(actual) if actual else (1.0 if not predicted else 0.0)})
    exact=sum(x['exact_match'] for x in scored)
    return {"status":"passed" if exact==len(scored) else "conditional","method":"token-presence versus token-absence effect-rate contrast; bounded weak grounding",
            "training":{"example_count":len(train),"model":model,"holdout_used_for_learning":False},
            "holdout":{"example_count":len(hold),"exact_matches":exact,"accuracy":exact/len(hold),"cases":scored},
            "limitations":["Associations are not causal explanations.","Tokenization is whitespace-based and supplied by the data representation.","The baseline does not model word order, negation, compositional interactions, coreference, or latent event roles.","State transitions are observed externally; the learner cannot infer unobserved reality."]}

def update_with_feedback(dataset: dict[str,Any], feedback: list[dict[str,Any]]) -> dict[str,Any]:
    """Refit after explicit observations; holdout partition remains untouched."""
    if not isinstance(feedback,list) or not feedback: raise GroundingError('feedback must be a non-empty list')
    base=dict(dataset); base['training']=list(dataset.get('training',[]))+feedback
    before=learn_grounded_events(dataset); after=learn_grounded_events(base)
    return {"status":"updated","before_accuracy":before['holdout']['accuracy'],"after_accuracy":after['holdout']['accuracy'],
            "training_examples_before":before['training']['example_count'],"training_examples_after":after['training']['example_count'],
            "holdout_ids_before":[x['id'] for x in before['holdout']['cases']],"holdout_ids_after":[x['id'] for x in after['holdout']['cases']],
            "holdout_partition_unchanged":[x['id'] for x in before['holdout']['cases']]==[x['id'] for x in after['holdout']['cases']],
            "updated_model":after['training']['model'],"updated_holdout":after['holdout']}

def main() -> None:
    import argparse, json
    from pathlib import Path
    parser=argparse.ArgumentParser(description='Learn weak language-to-world associations from paired state observations')
    parser.add_argument('dataset'); parser.add_argument('--output',default='artifacts/grounded_event_learning_report.json')
    args=parser.parse_args()
    result=learn_grounded_events(json.loads(Path(args.dataset).read_text(encoding='utf-8')))
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':result['status'],'learned_tokens':result['training']['model']['token_count'],
                      'holdout_accuracy':result['holdout']['accuracy'],'output':str(out)},ensure_ascii=False))
    if result['status']=='failed': raise SystemExit(1)

if __name__=='__main__': main()
