"""Narrow Chinese technical-span tagger; not a general semantic representation model.

A character-level structured perceptron predicts BIO spans from annotated examples.
It has task-specific scalar feature weights only: no dense embeddings, pretrained
semantic representation, general language model, or cross-domain knowledge store.
The output is a span-label hypothesis; state effects are not applied unless a
separately verified effect model is supplied.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from typing import Any
import hashlib, json, unicodedata
from functools import lru_cache

LABELS = ("O", "B-ACTOR", "I-ACTOR", "B-ACTION", "I-ACTION", "B-OBJECT", "I-OBJECT", "B-ADJUNCT", "I-ADJUNCT", "B-CONJ", "I-CONJ", "B-NEG", "I-NEG", "B-RECIPIENT", "I-RECIPIENT")

class InductionError(ValueError):
    pass

@lru_cache(maxsize=4096)
def _char_class(ch: str) -> str:
    if ch.startswith('<') and ch.endswith('>'): return 'boundary'
    if ch.isdigit(): return 'digit'
    if ch.isascii() and ch.isalpha(): return 'latin'
    if '\u4e00' <= ch <= '\u9fff': return 'cjk'
    if unicodedata.category(ch).startswith('P'): return 'punct'
    if ch.isspace(): return 'space'
    return unicodedata.category(ch)


def _features(chars: list[str], i: int, prev_label: str) -> list[str]:
    c=chars[i]; p=chars[i-1] if i else "<BOS>"; n=chars[i+1] if i+1<len(chars) else "<EOS>"
    pp=chars[i-2] if i>1 else "<BOS2>"; nn=chars[i+2] if i+2<len(chars) else "<EOS2>"
    return [f"bias",f"c={c}",f"p={p}",f"n={n}",f"pp={pp}",f"nn={nn}",f"pn={p}{c}",f"cn={c}{n}",f"ppc={pp}{p}{c}",f"cnn={c}{n}{nn}",f"prev={prev_label}",f"prev_c={prev_label}|{c}"]


def _features_for(chars: list[str], i: int, prev_label: str, profile: str) -> list[str]:
    base=_features(chars,i,prev_label)
    if profile=='base': return base
    if profile!='extended': raise InductionError("feature_profile must be 'base' or 'extended'")
    c=chars[i]; p=chars[i-1] if i else '<BOS>'; n=chars[i+1] if i+1<len(chars) else '<EOS>'
    p2=chars[i-2] if i>1 else '<BOS2>'; n2=chars[i+2] if i+2<len(chars) else '<EOS2>'
    p3=chars[i-3] if i>2 else '<BOS3>'; n3=chars[i+3] if i+3<len(chars) else '<EOS3>'
    is_cjk = int("\\u4e00" <= c <= "\\u9fff")
    extras=[f'p2={p2}',f'n2={n2}',f'p3={p3}',f'n3={n3}',f'p2c={p2}{c}',f'pcn={p}{c}{n}',
            f'cn2={c}{n}{n2}',f'p2pc={p2}{p}{c}',f'pcnn={p}{c}{n}{n2}',
            f'cat_c={_char_class(c)}',f'cat_p={_char_class(p)}',f'cat_n={_char_class(n)}',
            f'cat_p2={_char_class(p2)}',f'cat_n2={_char_class(n2)}',
            f'is_digit={int(c.isdigit())}',f'is_latin={int(c.isascii() and c.isalpha())}',
            f'is_cjk={int('\u4e00' <= c <= '\u9fff')}',f'prev2={chars[i-2] if i>1 else "<BOS2>"}|{prev_label}']
    return base+extras

def _valid_rows(rows: Any, name: str) -> list[dict[str,Any]]:
    if not isinstance(rows,list) or not rows: raise InductionError(f"{name} must be a non-empty list")
    out=[]
    for ix,r in enumerate(rows):
        if not isinstance(r,dict) or not isinstance(r.get('text'),str) or not r['text']:
            raise InductionError(f"{name}[{ix}] requires text")
        spans=r.get('spans')
        if not isinstance(spans,list): raise InductionError(f"{name}[{ix}] requires spans")
        tags=['O']*len(r['text']); occupied=set()
        for s in spans:
            if not isinstance(s,dict) or s.get('label') not in {'ACTOR','ACTION','OBJECT','ADJUNCT','CONJ','NEG','RECIPIENT'}: raise InductionError('invalid span label')
            a,b=s.get('start'),s.get('end')
            if not isinstance(a,int) or not isinstance(b,int) or a<0 or b<=a or b>len(r['text']): raise InductionError('invalid span offsets')
            if any(j in occupied for j in range(a,b)): raise InductionError('overlapping spans are not supported in this baseline')
            occupied.update(range(a,b)); tags[a]='B-'+s['label']
            for j in range(a+1,b): tags[j]='I-'+s['label']
        skeleton_id = str(r['skeleton_id']) if r.get('skeleton_id') is not None else None
        if skeleton_id is not None and not skeleton_id.strip(): raise InductionError(f'{name}[{ix}] skeleton_id must be non-empty when supplied')
        out.append({'id':str(r.get('id',ix)),'text':r['text'],'tags':tags,'spans':spans,'construction':str(r.get('construction',r.get('structure','unspecified'))),'skeleton_id':skeleton_id})
    return out

def _decode(text: str, weights: dict[str,dict[str,float]], feature_profile: str = 'base') -> list[str]:
    """Viterbi BIO decoder using backpointers (avoids copying full paths per edge)."""
    chars=list(text)
    if not chars: return []
    states={'O':0.0}; back_layers=[]
    punctuation=[unicodedata.category(ch).startswith('P') for ch in chars]
    for i,ch in enumerate(chars):
        nxt={}; back={}
        for prev,score in states.items():
            fs=_features_for(chars,i,prev,feature_profile)
            emissions={lab:sum(by[lab] for f in fs if (by:=weights.get(f)) and lab in by) for lab in LABELS}
            for lab in LABELS:
                if punctuation[i] and lab!='O': continue
                if lab.startswith('I-') and prev not in ('B-'+lab[2:],'I-'+lab[2:]): continue
                val=score+emissions[lab]+2.5*weights.get('__TRANS__',{}).get(prev+'=>'+lab,0.0)
                if lab not in nxt or val>nxt[lab]: nxt[lab]=val; back[lab]=prev
        states=nxt; back_layers.append(back)
    if not states: return ['O']*len(chars)
    current=max(states,key=states.get); path=[current]
    for back in reversed(back_layers[1:]):
        current=back[current]; path.append(current)
    return list(reversed(path))

def _decode_nbest(text: str, weights: dict[str,dict[str,float]], k: int = 2, feature_profile: str = 'base') -> list[tuple[float,list[str]]]:
    """Top-k legal BIO paths with score/backpointer storage (no path copying)."""
    chars=list(text)
    if not chars or k < 1:
        return []
    states={'O':[0.0]}
    back_layers=[]
    for i,ch in enumerate(chars):
        candidates={}
        punctuation=unicodedata.category(ch).startswith('P')
        for prev,scores in states.items():
            fs=_features_for(chars,i,prev,feature_profile)
            emissions={lab:sum(by[lab] for f in fs if (by:=weights.get(f)) and lab in by) for lab in LABELS}
            for rank,score in enumerate(scores):
                for lab in LABELS:
                    if punctuation and lab!='O':
                        continue
                    if lab.startswith('I-') and prev not in ('B-'+lab[2:],'I-'+lab[2:]):
                        continue
                    val=score+emissions[lab]+2.5*weights.get('__TRANS__',{}).get(prev+'=>'+lab,0.0)
                    candidates.setdefault(lab,[]).append((val,prev,rank))
        next_states={}; back={}
        for lab,items in candidates.items():
            items.sort(key=lambda item:item[0],reverse=True)
            selected=items[:k]
            next_states[lab]=[item[0] for item in selected]
            back[lab]=[(item[1],item[2]) for item in selected]
        states=next_states
        back_layers.append(back)
    finals=sorted(((score,lab,rank) for lab,scores in states.items() for rank,score in enumerate(scores)),key=lambda x:x[0],reverse=True)[:k]
    results=[]
    for score,label,rank in finals:
        path=[]; current=label; current_rank=rank
        for i in range(len(chars)-1,-1,-1):
            path.append(current)
            if i:
                current,current_rank=back_layers[i][current][current_rank]
        results.append((score,list(reversed(path))))
    return results

def _update(weights, totals, stamps, step, features, gold, pred, feature_profile='base'):
    """Apply a structured-perceptron update using each path's own history.

    Gold emissions must be conditioned on the previous GOLD label, while
    predicted emissions must be conditioned on the previous PREDICTED label.
    Reusing the predicted history for both sides silently corrupts transition-
    dependent feature updates.
    """
    for i, (g, p) in enumerate(zip(gold, pred)):
        if g == p:
            continue
        gold_prev = gold[i - 1] if i else 'O'
        pred_prev = pred[i - 1] if i else 'O'
        updates = []
        updates.extend((f, g, 1.0) for f in _features_for(features, i, gold_prev, feature_profile))
        updates.extend((f, p, -1.0) for f in _features_for(features, i, pred_prev, feature_profile))
        updates.extend((('__TRANS__', gold_prev + '=>' + g, 1.0),
                        ('__TRANS__', pred_prev + '=>' + p, -1.0)))
        for feature, label_or_key, delta in updates:
            key = label_or_key if feature == '__TRANS__' else label_or_key
            last = stamps[feature][key]
            totals[feature][key] += (step - last) * weights[feature][key]
            stamps[feature][key] = step
            weights[feature][key] += delta

def _span_f1_for_cases(cases: list[dict[str, Any]], selected_ids: set[str]) -> dict[str, Any]:
    """Exact span F1 over a fixed set of example IDs; None when no gold spans."""
    chosen=[c for c in cases if c['id'] in selected_ids]
    gold=set(); pred=set()
    for c in chosen:
        gold.update((c['id'],x['start'],x['end'],x['label']) for x in c['gold'])
        pred.update((c['id'],x['start'],x['end'],x['label']) for x in c['predicted'])
    tp=len(gold & pred); fp=len(pred-gold); fn=len(gold-pred)
    precision=tp/(tp+fp) if tp+fp else 0.0
    recall=tp/(tp+fn) if tp+fn else 0.0
    return {'span_f1':2*precision*recall/(precision+recall) if precision+recall else 0.0,
            'precision':precision,'recall':recall,'gold_spans':len(gold),
            'predicted_spans':len(pred),'examples':len(chosen),'example_ids':sorted(selected_ids)}


def _fixed_oov_ids(dataset: dict[str, Any], hold: list[dict[str, Any]], all_train: list[dict[str, Any]]) -> set[str]:
    raw=dataset.get('fixed_oov_ids', [])
    if raw is None: raw=[]
    if not isinstance(raw,list) or any(not isinstance(x,str) for x in raw):
        raise InductionError('fixed_oov_ids must be a list of holdout example ID strings')
    ids=set(raw); hold_by_id={r['id']:r for r in hold}
    if len(ids)!=len(raw) or not ids.issubset(hold_by_id):
        raise InductionError('fixed_oov_ids must be unique IDs present in holdout')
    selected=[hold_by_id[x] for x in ids]
    if selected and any(r['skeleton_id'] is None for r in selected):
        raise InductionError('every fixed OOV holdout row requires an explicit skeleton_id')
    target_skeletons={r['skeleton_id'] for r in selected}
    reference_raw=dataset.get('fixed_oov_reference_skeleton_ids')
    if reference_raw is not None:
        if not isinstance(reference_raw,list) or any(not isinstance(x,str) or not x for x in reference_raw):
            raise InductionError('fixed_oov_reference_skeleton_ids must be a list of non-empty strings')
        if len(set(reference_raw))!=len(reference_raw):
            raise InductionError('fixed_oov_reference_skeleton_ids must be unique')
        reference_skeletons=set(reference_raw)
    else:
        reference_skeletons={r['skeleton_id'] for r in all_train if r['skeleton_id'] is not None}
    if target_skeletons & reference_skeletons:
        raise InductionError('fixed OOV skeletons must be absent from the complete training pool')
    minimum=dataset.get('min_fixed_oov_unique_skeletons', 1)
    if not isinstance(minimum, int) or minimum < 1:
        raise InductionError('min_fixed_oov_unique_skeletons must be a positive integer')
    if ids and len(target_skeletons) < minimum:
        raise InductionError(f'fixed OOV probe has {len(target_skeletons)} unique skeletons; minimum is {minimum}')
    return ids


def train_induced_language_model(dataset: dict[str,Any], epochs: int=18, feature_profile: str='base') -> dict[str,Any]:
    if not isinstance(dataset,dict): raise InductionError('dataset must be an object')
    train=_valid_rows(dataset.get('training'),'training'); hold=_valid_rows(dataset.get('holdout'),'holdout')
    train_ids=[x['id'] for x in train]; hold_ids=[x['id'] for x in hold]
    if len(set(train_ids)) != len(train_ids) or len(set(hold_ids)) != len(hold_ids): raise InductionError('training and holdout IDs must be unique within each split')
    if set(train_ids)&set(hold_ids): raise InductionError('training and holdout IDs must be disjoint')
    fixed_oov_ids=_fixed_oov_ids(dataset,hold,train)
    if not isinstance(epochs,int) or epochs<1 or epochs>200: raise InductionError('epochs must be in [1,200]')
    if feature_profile not in ('base','extended'): raise InductionError("feature_profile must be 'base' or 'extended'")
    weights=defaultdict(lambda:defaultdict(float)); totals=defaultdict(lambda:defaultdict(float)); stamps=defaultdict(lambda:defaultdict(int)); step=0
    training_margin_threshold = 0.12
    for _ in range(epochs):
        for row in train:
            step += 1
            paths = _decode_nbest(row['text'], weights, k=2, feature_profile=feature_profile)
            if not paths:
                continue
            best_score, best_path = paths[0]
            comparison_path = None
            if best_path != row['tags']:
                comparison_path = best_path
            elif len(paths) > 1:
                second_score, second_path = paths[1]
                normalized_margin = (best_score - second_score) / max(len(row['text']), 1)
                if normalized_margin < training_margin_threshold:
                    # Margin update: the gold path is currently top-1 but is
                    # insufficiently separated from a legal competitor.
                    comparison_path = second_path
            if comparison_path is not None:
                _update(weights, totals, stamps, step, list(row['text']), row['tags'], comparison_path, feature_profile)
    averaged={}
    for f,by in weights.items():
        averaged[f]={}
        for lab,w in by.items():
            total=totals[f][lab]+(step-stamps[f][lab])*w
            val=total/max(step,1)
            if val: averaged[f][lab]=val
    model={'schema_version':1,'method':'character-level structured perceptron with BIO spans; no pretrained parser or hand-authored lexical rules','weights':averaged,'training_ids':[r['id'] for r in train], 'holdout_ids':[r['id'] for r in hold], 'training_characters':sorted({c for row in train for c in row['text']}), 'epochs':epochs,'training_count':len(train),'feature_profile':feature_profile,'feature_count':12 if feature_profile=='base' else 30,'training_margin_threshold':training_margin_threshold,'training_objective':'structured perceptron with low-margin competitor updates'}
    model['fingerprint']=hashlib.sha256(json.dumps(model,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    cases=[]
    for row in hold:
        pred=_decode(row['text'],averaged,feature_profile); gold_spans=_spans(row['text'],row['tags']); pred_spans=_spans(row['text'],pred)
        gs={(x['start'],x['end'],x['label']) for x in gold_spans}; ps={(x['start'],x['end'],x['label']) for x in pred_spans}
        tp=len(gs&ps); cases.append({'id':row['id'],'text':row['text'],'construction':row.get('construction','unspecified'),'gold':gold_spans,'predicted':pred_spans,'exact':gs==ps,'tp':tp,'fp':len(ps-gs),'fn':len(gs-ps)})
    tp=sum(x['tp'] for x in cases); fp=sum(x['fp'] for x in cases); fn=sum(x['fn'] for x in cases)
    p=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0
    train_chars={c for row in train for c in row['text']}
    oov_gold=set(); oov_pred=set()
    for row,case in zip(hold,cases):
        gold={(x['start'],x['end'],x['label']) for x in case['gold'] if any(c not in train_chars for c in row['text'][x['start']:x['end']])}
        pred={(x['start'],x['end'],x['label']) for x in case['predicted'] if any(c not in train_chars for c in row['text'][x['start']:x['end']])}
        oov_gold.update((row['id'],)+x for x in gold); oov_pred.update((row['id'],)+x for x in pred)
    otp=len(oov_gold&oov_pred); ofp=len(oov_pred-oov_gold); ofn=len(oov_gold-oov_pred)
    op=otp/(otp+ofp) if otp+ofp else 0; ore=otp/(otp+ofn) if otp+ofn else 0
    by_construction={}
    for family in sorted({x.get('construction','unspecified') for x in cases}):
        subset=[x for x in cases if x.get('construction','unspecified')==family]
        stp=sum(x['tp'] for x in subset); sfp=sum(x['fp'] for x in subset); sfn=sum(x['fn'] for x in subset)
        sp=stp/(stp+sfp) if stp+sfp else 0.0; sr=stp/(stp+sfn) if stp+sfn else 0.0
        by_construction[family]={'examples':len(subset),'exact_match':sum(x['exact'] for x in subset)/len(subset),'span_f1':2*sp*sr/(sp+sr) if sp+sr else 0.0}
    model['evaluation']={'holdout_examples':len(hold),'exact_match':sum(x['exact'] for x in cases)/len(cases),'span_precision':p,'span_recall':r,'span_f1':2*p*r/(p+r) if p+r else 0,'oov_gold_span_count':len(oov_gold),'oov_span_precision':op,'oov_span_recall':ore,'oov_span_f1':2*op*ore/(op+ore) if op+ore else None,'oov_character_rate':sum(c not in train_chars for row in hold for c in row['text'])/sum(len(row['text']) for row in hold),'cases':cases,'by_construction':by_construction,'holdout_used_for_learning':False}
    train_skeletons={r['skeleton_id'] for r in train if r['skeleton_id'] is not None}
    skeleton_oov_ids={r['id'] for r in hold if r['skeleton_id'] is not None and r['skeleton_id'] not in train_skeletons}
    model['evaluation']['observed_skeleton_oov_span_f1']=_span_f1_for_cases(cases,skeleton_oov_ids)['span_f1'] if skeleton_oov_ids else None
    model['evaluation']['observed_skeleton_oov_examples']=len(skeleton_oov_ids)
    # The headline skeleton-OOV metric is measured on the immutable, predeclared probe IDs.
    model['evaluation']['skeleton_oov_span_f1']=_span_f1_for_cases(cases,fixed_oov_ids)['span_f1'] if fixed_oov_ids else None
    model['evaluation']['skeleton_oov_examples']=len(fixed_oov_ids)
    model['evaluation']['fixed_oov_span_f1']=model['evaluation']['skeleton_oov_span_f1']
    model['evaluation']['fixed_oov_examples']=len(fixed_oov_ids)
    model['evaluation']['fixed_oov_ids']=sorted(fixed_oov_ids)
    hold_by_id={r['id']:r for r in hold}
    fixed_skeletons={hold_by_id[x]['skeleton_id'] for x in fixed_oov_ids}
    model['evaluation']['fixed_oov_unique_skeletons']=len(fixed_skeletons)
    model['evaluation']['fixed_oov_skeleton_ids']=sorted(fixed_skeletons)
    model['evaluation']['fixed_oov_min_unique_skeletons']=dataset.get('min_fixed_oov_unique_skeletons',1)
    model['limitations']=['Character-level span learner, not a full syntactic parser.','Generalization is bounded by annotation coverage and training distribution.','No pretrained language model, treebank parser, or hand-written verb inventory is used.','Predicted roles are hypotheses; no real-world state mutation is performed.']
    return model

def _spans(text: str, tags: list[str]) -> list[dict[str,Any]]:
    out=[]; i=0
    while i<len(tags):
        if tags[i]=='O': i+=1; continue
        lab=tags[i][2:]; start=i; i+=1
        while i<len(tags) and tags[i]=='I-'+lab: i+=1
        out.append({'start':start,'end':i,'label':lab,'text':text[start:i]})
    return out

def _score_tag_path(text: str, tags: list[str], weights: dict[str,dict[str,float]], feature_profile: str='base') -> float:
    score=0.0; prev='O'; chars=list(text)
    for i,lab in enumerate(tags):
        score += sum(weights.get(f,{}).get(lab,0.0) for f in _features_for(chars,i,prev,feature_profile))
        score += 2.5*weights.get('__TRANS__',{}).get(prev+'=>'+lab,0.0)
        prev=lab
    return score

def _negation_diagnostics(text: str, best_tags: list[str], weights: dict[str,dict[str,float]],
                          paths: list[tuple[float,list[str]]], feature_profile: str='base') -> dict[str,Any]:
    chars=list(text); all_o=['O']*len(chars)
    best_score=_score_tag_path(text,best_tags,weights,feature_profile)
    all_o_score=_score_tag_path(text,all_o,weights,feature_profile)
    positions=[]; prev='O'
    for i,lab in enumerate(best_tags):
        if lab in ('B-NEG','I-NEG'):
            fs=_features_for(chars,i,prev,feature_profile)
            contributions=[{'feature':f,'weight':weights.get(f,{}).get(lab,0.0)} for f in fs if weights.get(f,{}).get(lab,0.0)!=0.0]
            positions.append({'index':i,'character':chars[i],'predicted_label':lab,
                              'emission_score':sum(x['weight'] for x in contributions),
                              'transition_score':2.5*weights.get('__TRANS__',{}).get(prev+'=>'+lab,0.0),
                              'feature_contributions':contributions})
        prev=lab
    return {'all_o_path_score':all_o_score,'best_path_score':best_score,
            'best_minus_all_o_score':best_score-all_o_score,
            'neg_positions':positions,
            'top_paths':[{'score':score,'labels':path} for score,path in paths],
            'score_semantics':'raw uncalibrated perceptron path scores; feature contributions are descriptive, not causal'}

def interpret_with_induced_model(text: str, model: dict[str,Any]) -> dict[str,Any]:
    if not isinstance(text,str) or not text: raise InductionError('text must be non-empty')
    if not isinstance(model,dict) or model.get('schema_version')!=1 or not isinstance(model.get('weights'),dict): raise InductionError('invalid induced language model')
    feature_profile=model.get('feature_profile','base')
    paths=_decode_nbest(text,model['weights'],k=2,feature_profile=feature_profile)
    best_score,best_tags=paths[0] if paths else (0.0,['O']*len(text))
    second_score=paths[1][0] if len(paths)>1 else best_score
    margin=max(0.0,(best_score-second_score)/max(len(text),1))
    spans=_spans(text,best_tags)
    by={k:[s for s in spans if s['label']==k] for k in ('ACTOR','ACTION','OBJECT','ADJUNCT','CONJ','NEG','RECIPIENT')}
    clauses=[]; boundaries=[0]+[s['end'] for s in by['CONJ']]+[len(text)]
    starts=[0]+[s['end'] for s in by['CONJ']]
    for a,b in zip(starts,boundaries[1:]):
        local=[s for s in spans if a<=s['start'] and s['end']<=b]
        clauses.append({'text':text[a:b],'actor':[s['text'] for s in local if s['label']=='ACTOR'],'actions':[s['text'] for s in local if s['label']=='ACTION'],'objects':[s['text'] for s in local if s['label']=='OBJECT'],'recipients':[s['text'] for s in local if s['label']=='RECIPIENT'],'adjuncts':[s['text'] for s in local if s['label']=='ADJUNCT'],'negated':bool([s for s in local if s['label']=='NEG'])})
    threshold=float(model.get('abstention_margin_threshold',0.12))
    training_chars=set(model.get('training_characters',[]))
    structural_labels={'ACTION','ADJUNCT','CONJ','NEG','RECIPIENT'}
    unsupported_structural_spans=[]
    for span in spans:
        if span['label'] not in structural_labels:
            continue
        segment=text[span['start']:span['end']]
        unknown=sorted({ch for ch in segment if ch not in training_chars})
        ratio=sum(ch not in training_chars for ch in segment)/len(segment)
        if unknown and (span['label'] in {'NEG','CONJ'} or ratio > 0.5):
            unsupported_structural_spans.append({'label':span['label'],'text':segment,'unknown_characters':unknown,'unknown_character_rate':ratio})
    unsupported_structural_chars=sorted({ch for item in unsupported_structural_spans for ch in item['unknown_characters']})
    if not by['ACTION'] or unsupported_structural_spans:
        status='unknown'
    else:
        status='ambiguous' if margin < threshold else 'conditional'
    # Raw perceptron scores are not probabilities. Low margin or unsupported
    # structural characters trigger abstention; variable actor/object slots are
    # exempt because their character identities are expected to vary.
    accepted=status=='conditional'
    diagnostics=_negation_diagnostics(text,best_tags,model['weights'],paths,feature_profile)
    diagnostics['unsupported_structural_characters']=unsupported_structural_chars
    diagnostics['unsupported_structural_spans']=unsupported_structural_spans
    diagnostics['support_policy']='structural spans with >50% unseen characters, or unseen NEG/CONJ markers, force unknown; actor/object identity slots may contain unseen characters'
    return {'status':status,'text':text,'spans':spans if accepted else [],'candidate_spans':spans if not accepted else [],'clauses':clauses if accepted else [],'state_delta':[],'state_mutated':False,'confidence':{'kind':'uncalibrated_sequence_margin','top1_score':best_score,'top2_score':second_score,'normalized_margin':margin,'threshold':threshold,'probability':None},'diagnostics':diagnostics,'model_fingerprint':model.get('fingerprint'),'assurance':'Learned span hypotheses only. Margin is an abstention heuristic, not a calibrated probability. Structural spans with >50% unseen characters, or unseen NEG/CONJ markers, force unknown; actor/object identity slots may vary. State effects require independent grounding against observed before/after states.'}

def evaluate_structural_probe(model: dict[str,Any], probe: dict[str,Any]) -> dict[str,Any]:
    """Score an explicitly supplied flat-span structural probe without training on it.

    This is a development diagnostic when probe examples have already been inspected.
    Flat spans do not encode parent/child nesting or scope relations.
    """
    if not isinstance(probe,dict) or not isinstance(probe.get('items'),list) or not probe['items']:
        raise InductionError('probe must contain a non-empty items list')
    rows=_valid_rows(probe['items'],'probe')
    cases=[]
    for row in rows:
        predicted=_spans(row['text'],_decode(row['text'],model['weights'],model.get('feature_profile','base')))
        gold={(x['start'],x['end'],x['label']) for x in row['spans']}
        pred={(x['start'],x['end'],x['label']) for x in predicted}
        cases.append({'id':row['id'],'text':row['text'],'construction':row.get('construction','unspecified'),
                      'gold_spans':len(gold),'predicted_spans':len(pred),'tp':len(gold&pred),
                      'fp':len(pred-gold),'fn':len(gold-pred),'exact':gold==pred,
                      'gold':row['spans'],'predicted':predicted})
    tp=sum(x['tp'] for x in cases); fp=sum(x['fp'] for x in cases); fn=sum(x['fn'] for x in cases)
    precision=tp/(tp+fp) if tp+fp else 0.0; recall=tp/(tp+fn) if tp+fn else 0.0
    groups={}
    for family in sorted({x['construction'] for x in cases}):
        subset=[x for x in cases if x['construction']==family]
        stp=sum(x['tp'] for x in subset); sfp=sum(x['fp'] for x in subset); sfn=sum(x['fn'] for x in subset)
        sp=stp/(stp+sfp) if stp+sfp else 0.0; sr=stp/(stp+sfn) if stp+sfn else 0.0
        groups[family]={'examples':len(subset),'exact_match':sum(x['exact'] for x in subset)/len(subset),
                        'span_f1':2*sp*sr/(sp+sr) if sp+sr else 0.0}
    return {'status':'development_diagnostic','probe_examples':len(cases),'span_precision':precision,
            'span_recall':recall,'span_f1':2*precision*recall/(precision+recall) if precision+recall else 0.0,
            'exact_match':sum(x['exact'] for x in cases)/len(cases),'by_construction':groups,
            'cases':cases,'training_performed':False,
            'probe_note':probe.get('note',''),
            'limitations':['This probe has flat non-overlapping spans, not phrase-structure trees.',
                           'It cannot measure nested parent-child structure, attachment, or semantic scope.',
                           'Because the probe has been inspected in prior analysis, it is a development set, not an untouched final test.',
                           'Scores apply only to this hand-authored probe and supplied annotation conventions.']}


def _stratified_subset(rows: list[dict[str, Any]], size: int, seed: int) -> list[dict[str, Any]]:
    """Deterministic proportional sample by construction family."""
    import random
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row.get('construction', 'unspecified')].append(row)
    if size < len(groups):
        raise InductionError(f'sample size {size} is smaller than construction-family count {len(groups)}')
    total=len(rows)
    raw={k:size*len(v)/total for k,v in groups.items()}
    counts={k:min(len(groups[k]), max(1, int(raw[k]))) for k in groups}
    while sum(counts.values()) > size:
        candidates=[k for k in counts if counts[k]>1]
        if not candidates: break
        k=max(candidates,key=lambda x: counts[x]-raw[x])
        counts[k]-=1
    while sum(counts.values()) < size:
        candidates=[k for k in groups if counts[k] < len(groups[k])]
        if not candidates: break
        k=max(candidates,key=lambda x: (raw[x]-counts[x], len(groups[x])-counts[x], x))
        counts[k]+=1
    rng=random.Random(seed)
    selected=[]
    for k in sorted(groups):
        selected.extend(rng.sample(groups[k], counts[k]))
    rng.shuffle(selected)
    return selected


def annotation_learning_curve(dataset: dict[str,Any], fractions=None, epochs=18,
                              sizes=None, repeats=5, seed=1729) -> dict[str,Any]:
    """Repeated, construction-stratified learning curve on one immutable holdout.

    This measures the current model at different annotation counts. It does not
    synthesize labels, extrapolate beyond observed data, or claim a 1k slope
    unless the supplied corpus actually spans at least 1,000 annotations.
    """
    import statistics
    rows=dataset.get('training',[]); hold=dataset.get('holdout',[])
    if not rows or not hold: raise InductionError('training and holdout required')
    checked_train=_valid_rows(rows,'training'); checked_hold=_valid_rows(hold,'holdout')
    train_ids={r['id'] for r in checked_train}; hold_ids={r['id'] for r in checked_hold}
    if train_ids & hold_ids: raise InductionError('training and fixed holdout IDs must be disjoint')
    fixed_oov_ids=_fixed_oov_ids(dataset,checked_hold,checked_train)
    if not isinstance(repeats,int) or not 1<=repeats<=100: raise InductionError('repeats must be in [1,100]')
    if not isinstance(seed,int): raise InductionError('seed must be an integer')
    if sizes is None:
        if fractions is None: fractions=(0.25,0.5,0.75,1.0)
        sizes=sorted({max(len({r['construction'] for r in checked_train}), min(len(rows), int(len(rows)*float(f)))) for f in fractions})
    sizes=sorted(set(int(n) for n in sizes))
    if not sizes or any(n<1 or n>len(rows) for n in sizes):
        raise InductionError(f'sizes must be between 1 and available training count ({len(rows)})')
    families=sorted({r['construction'] for r in checked_train})
    if any(n<len(families) for n in sizes):
        raise InductionError(f'each sample size must be at least {len(families)} to represent every construction family')
    runs=[]; curve=[]
    for size in sizes:
        bucket=[]
        for rep in range(repeats):
            subset=_stratified_subset(rows,size,seed + size*1009 + rep)
            part={'training':subset,'holdout':hold,'fixed_oov_ids':sorted(fixed_oov_ids)}
            if dataset.get('fixed_oov_reference_skeleton_ids') is not None:
                part['fixed_oov_reference_skeleton_ids']=dataset['fixed_oov_reference_skeleton_ids']
            if dataset.get('min_fixed_oov_unique_skeletons') is not None:
                part['min_fixed_oov_unique_skeletons']=dataset['min_fixed_oov_unique_skeletons']
            model=train_induced_language_model(part,epochs=epochs)
            e=model['evaluation']
            rec={'annotation_count':size,'repeat':rep,'seed':seed+size*1009+rep,
                 'span_f1':e['span_f1'],'exact_match':e['exact_match'],
                 'oov_span_f1':e['oov_span_f1'],
                 'skeleton_oov_span_f1':e['skeleton_oov_span_f1'],
                 'observed_skeleton_oov_span_f1':e['observed_skeleton_oov_span_f1'],
                 'fixed_oov_span_f1':e['fixed_oov_span_f1'],
                 'by_construction':e['by_construction'],
                 'training_ids':model['training_ids'],
                 'holdout_ids':model['holdout_ids']}
            bucket.append(rec); runs.append(rec)
        def mean_sd(key):
            vals=[x[key] for x in bucket if x[key] is not None]
            return {'mean':statistics.mean(vals) if vals else None,
                    'sd':statistics.stdev(vals) if len(vals)>1 else 0.0 if vals else None,
                    'runs':len(vals)}
        family_stats={}
        for fam in families:
            vals=[x['by_construction'].get(fam,{}).get('span_f1') for x in bucket]
            vals=[v for v in vals if v is not None]
            family_stats[fam]={'mean_span_f1':statistics.mean(vals) if vals else None,
                               'sd_span_f1':statistics.stdev(vals) if len(vals)>1 else 0.0 if vals else None}
        curve.append({'annotation_count':size,'repeats':repeats,
                      'span_f1':mean_sd('span_f1'),'exact_match':mean_sd('exact_match'),
                      'oov_span_f1':mean_sd('oov_span_f1'),
                      'skeleton_oov_span_f1':mean_sd('skeleton_oov_span_f1'),
                      'observed_skeleton_oov_span_f1':mean_sd('observed_skeleton_oov_span_f1'),
                      'fixed_oov_span_f1':mean_sd('fixed_oov_span_f1'),
                      'by_construction':family_stats})
    slope=None
    if max(sizes)>=1000 and min(sizes)<max(sizes):
        first=curve[0]['span_f1']['mean']; last=curve[-1]['span_f1']['mean']
        slope=(last-first)/((sizes[-1]-sizes[0])/1000)
    return {'status':'diagnostic','method':'repeated deterministic construction-stratified subsampling',
            'model_fixed':True,'holdout_fixed':True,'holdout_used_for_learning':False,
            'fixed_holdout_ids':[r['id'] for r in checked_hold],
            'fixed_oov_ids':sorted(fixed_oov_ids),
            'fixed_oov_protocol':'explicit holdout IDs with skeleton IDs absent from the complete training pool',
            'training_count_available':len(rows),'construction_families':families,
            'repeats_per_size':repeats,'random_seed':seed,'curve':curve,'runs':runs,
            'f1_gain_per_1000_annotations':slope,
            'limitations':['This is a subsampling curve over the supplied annotated corpus, not evidence about uncollected data.',
                           'Repeated subsets quantify sampling variability, not annotator disagreement.',
                           'A small fixed holdout yields high uncertainty; report its size alongside every score.',
                           'Character OOV is not structural OOV. Skeleton metrics require explicit, stable skeleton_id annotations.',
                           'Without fixed_oov_ids, fixed structural-OOV metrics are None rather than inferred from characters.',
                           'No synthetic labels or extrapolated performance estimates are used.']}



def revise_induced_language_model(dataset: dict[str, Any], feedback_examples: Any, *,
                                  epochs: int = 18, feature_profile: str = "base") -> dict[str, Any]:
    """Train a candidate from human-corrected examples without touching holdout.

    The caller supplies explicit span annotations. Feedback is appended only to
    the training split; exact-text duplicates, ID collisions, and any overlap
    with the predeclared holdout are rejected. The candidate is never promoted
    automatically: a separate decision requires non-regression and improvement
    on the unchanged holdout metrics.
    """
    if not isinstance(dataset, dict):
        raise InductionError("dataset must be an object")
    if isinstance(feedback_examples, dict):
        feedback_examples = feedback_examples.get("examples")
    if not isinstance(feedback_examples, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip()
        for row in feedback_examples
    ):
        raise InductionError("each feedback example requires an explicit non-empty id")
    feedback = _valid_rows(feedback_examples, "feedback")
    training = _valid_rows(dataset.get("training"), "training")
    holdout = _valid_rows(dataset.get("holdout"), "holdout")
    existing_ids = {row["id"] for row in training} | {row["id"] for row in holdout}
    feedback_ids = [row["id"] for row in feedback]
    if len(set(feedback_ids)) != len(feedback_ids):
        raise InductionError("feedback IDs must be unique")
    collisions = sorted(set(feedback_ids) & existing_ids)
    if collisions:
        raise InductionError(f"feedback IDs collide with existing train/holdout IDs: {collisions}")
    heldout_texts = {row["text"] for row in holdout}
    training_texts = {row["text"] for row in training}
    feedback_texts = [row["text"] for row in feedback]
    if len(set(feedback_texts)) != len(feedback_texts):
        raise InductionError("feedback contains duplicate texts")
    if set(feedback_texts) & heldout_texts:
        raise InductionError("feedback text overlaps the immutable holdout")
    if set(feedback_texts) & training_texts:
        raise InductionError("feedback text duplicates an existing training example")

    baseline = train_induced_language_model(dataset, epochs=epochs, feature_profile=feature_profile)
    original_holdout_snapshot = json.dumps(dataset["holdout"], ensure_ascii=False, sort_keys=True)
    candidate_dataset = json.loads(json.dumps(dataset, ensure_ascii=False))
    candidate_dataset["training"] = list(candidate_dataset["training"]) + [
        {"id": row["id"], "text": row["text"], "spans": row["spans"],
         **({"construction": row["construction"]} if row["construction"] != "unspecified" else {}),
         **({"skeleton_id": row["skeleton_id"]} if row["skeleton_id"] is not None else {})}
        for row in feedback
    ]
    candidate = train_induced_language_model(candidate_dataset, epochs=epochs, feature_profile=feature_profile)
    holdout_unchanged = (
        json.dumps(candidate_dataset["holdout"], ensure_ascii=False, sort_keys=True) == original_holdout_snapshot
        and candidate.get("holdout_ids") == baseline.get("holdout_ids")
        and candidate.get("evaluation", {}).get("holdout_used_for_learning") is False
    )
    metric_keys = ("span_f1", "exact_match", "oov_span_f1", "skeleton_oov_span_f1")
    baseline_metrics = {key: baseline["evaluation"].get(key) for key in metric_keys}
    candidate_metrics = {key: candidate["evaluation"].get(key) for key in metric_keys}
    comparisons = []
    for key in metric_keys:
        old, new = baseline_metrics[key], candidate_metrics[key]
        if isinstance(old, (int, float)) and isinstance(new, (int, float)):
            comparisons.append({"metric": key, "baseline": old, "candidate": new,
                                "non_regressed": new >= old - 1e-12,
                                "improved": new > old + 1e-12})
    non_regression = bool(comparisons) and all(item["non_regressed"] for item in comparisons)
    improvement = any(item["improved"] for item in comparisons)
    eligible = holdout_unchanged and non_regression and improvement
    return {
        "status": "candidate_promotable" if eligible else "candidate_not_promotable",
        "candidate_model": candidate,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "metric_comparisons": comparisons,
        "feedback_ids": feedback_ids,
        "training_count_before": len(training),
        "training_count_after": len(training) + len(feedback),
        "holdout_ids": [row["id"] for row in holdout],
        "holdout_unchanged": holdout_unchanged,
        "holdout_used_for_learning": False,
        "promotion_eligible": eligible,
        "automatic_promotion": False,
        "promotion_rule": "candidate must strictly improve at least one reported holdout metric and regress on none; fixed OOV metrics are included when available",
        "claim_scope": "A candidate trained with explicit human annotations and evaluated on the unchanged predeclared holdout. This is not proof of open-domain language understanding."
    }
