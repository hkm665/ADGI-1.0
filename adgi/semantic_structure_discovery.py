"""Discover bounded binary parse structures from unparenthesized contrastive observations.

This module deliberately searches a finite grammar (atoms, prefix negation, one
binary marker, ordered binary composition). It does not claim unrestricted syntax
induction. Repeated truth-condition observations constrain a parse forest; ambiguity
is retained whenever evidence cannot select one structure.
"""
from __future__ import annotations
from functools import lru_cache
from typing import Any
from .semantic_operators import induce_negation_operator
from .semantic_composition import induce_binary_connective

class StructureDiscoveryError(ValueError):
    pass

def _all_trees(terms: tuple[dict[str, Any], ...]):
    @lru_cache(maxsize=None)
    def build(lo: int, hi: int):
        if hi - lo == 1:
            return (terms[lo],)
        out=[]
        for split in range(lo+1, hi):
            for left in build(lo, split):
                for right in build(split, hi):
                    out.append({'kind':'binary','left':left,'right':right})
        return tuple(out)
    return list(build(0,len(terms)))

def _parse_forest(expression: str, atoms: set[str], neg: str, binary: str):
    if not isinstance(expression,str) or not expression.strip():
        raise StructureDiscoveryError('expression must be non-empty text')
    tokens=expression.split(); terms=[]; expect_term=True; pending_neg=False
    for token in tokens:
        if expect_term:
            if token==neg and not pending_neg:
                pending_neg=True; continue
            if token==binary or token==neg:
                raise StructureDiscoveryError('misplaced operator')
            if token not in atoms:
                raise StructureDiscoveryError(f'unknown token: {token}')
            node={'kind':'atom','name':token}
            if pending_neg: node={'kind':'not','child':node}
            terms.append(node); pending_neg=False; expect_term=False
        else:
            if token!=binary: raise StructureDiscoveryError(f'expected binary marker, got {token}')
            expect_term=True
    if expect_term or pending_neg: raise StructureDiscoveryError('expression ends with an operator')
    if len(terms)<2: raise StructureDiscoveryError('at least two terms are required for structure discovery')
    if len(terms)>8: raise StructureDiscoveryError('bounded search limit is eight terms')
    return _all_trees(tuple(terms))

def _eval(tree, values, table):
    k=tree['kind']
    if k=='atom':
        v=values.get(tree['name'])
        if not isinstance(v,bool): raise StructureDiscoveryError(f"missing boolean truth for {tree['name']}")
        return v
    if k=='not': return not _eval(tree['child'],values,table)
    return table[(_eval(tree['left'],values,table),_eval(tree['right'],values,table))]

def _signature(tree):
    if tree['kind']=='atom': return tree['name']
    if tree['kind']=='not': return ('not',_signature(tree['child']))
    return ('binary',_signature(tree['left']),_signature(tree['right']))

def _observations(row):
    obs=row.get('observations')
    if not isinstance(obs,list) or not obs: raise StructureDiscoveryError('each example requires non-empty observations')
    for i,o in enumerate(obs):
        if not isinstance(o,dict) or not isinstance(o.get('result'),bool) or not isinstance(o.get('atom_truths'),dict):
            raise StructureDiscoveryError(f'observations[{i}] requires atom_truths and boolean result')
    return obs

def discover_unparenthesized_structure(dataset: dict[str,Any]) -> dict[str,Any]:
    if not isinstance(dataset,dict) or not isinstance(dataset.get('atoms'),list): raise StructureDiscoveryError('atoms must be a list')
    atoms=dataset['atoms']
    if not atoms or len(set(atoms))!=len(atoms) or any(not isinstance(x,str) or not x for x in atoms): raise StructureDiscoveryError('atoms must be unique non-empty strings')
    nm=induce_negation_operator(dataset.get('negation_training',{})); bm=induce_binary_connective(dataset.get('connective_training',{}))
    if nm.get('status')!='operator_induced' or nm['operator'].get('position')!='prefix' or bm.get('status')!='connective_induced':
        return {'status':'operators_not_induced','negation_status':nm.get('status'),'connective_status':bm.get('status')}
    neg=nm['operator']['marker']; binary=bm['connective']['marker']
    table={(x['left'],x['right']):x['result'] for x in bm['connective']['truth_table']}
    def solve(row):
        forest=_parse_forest(row.get('expression'),set(atoms),neg,binary)
        observations=_observations(row)
        survivors=[]
        for tree in forest:
            try:
                if all(_eval(tree,o['atom_truths'],table) is o['result'] for o in observations): survivors.append(tree)
            except StructureDiscoveryError: continue
        # Deduplicate structurally identical candidates.
        unique={_signature(t):t for t in survivors}
        candidates=list(unique.values())
        if len(candidates)==1: status='unique_structure'
        elif len(candidates)>1: status='ambiguous_structure'
        else: status='no_consistent_structure'
        return {'status':status,'candidate_count':len(candidates),'candidate_structures':candidates,
                'candidate_signatures':[repr(x) for x in unique], 'observation_count':len(observations)}
    train=[]
    for i,row in enumerate(dataset.get('training',[])):
        result=solve(row); train.append({'id':row.get('id',str(i)),'expression':row.get('expression'),**result})
    hold=[]
    for i,row in enumerate(dataset.get('holdout',[])):
        try: result=solve(row)
        except StructureDiscoveryError as exc: result={'status':'unknown','reason':str(exc),'candidate_count':0}
        expected=row.get('expected_status','unique_structure')
        ok=result['status']==expected
        if ok and expected=='unique_structure' and 'expected_signature' in row:
            ok=result['candidate_signatures']==[row['expected_signature']]
        hold.append({'id':row.get('id',str(i)),'expression':row.get('expression'),'actual':result,'expected_status':expected,'passed':ok})
    tp=sum(x['status']=='unique_structure' for x in train)
    hp=sum(x['passed'] for x in hold)
    return {'status':'passed' if train and all(x['status'] in {'unique_structure','ambiguous_structure'} for x in train) and hold and hp==len(hold) else 'failed',
            'induced_markers':{'negation':neg,'binary':binary},
            'training':{'count':len(train),'uniquely_resolved':tp,'cases':train},
            'holdout':{'count':len(hold),'passed':hp,'accuracy':hp/len(hold) if hold else 0.0,'cases':hold},
            'search':{'grammar':'ordered binary trees over unparenthesized terms with optional prefix negation','maximum_terms':8,'candidate_count_per_n_terms':'Catalan(n-1) before evidence filtering'},
            'assurance':'bounded parse-forest induction from repeated truth-condition observations; no parentheses or gold parse trees supplied; finite grammar and externally supplied atom truth values; not unrestricted natural-language syntax understanding'}

def main():
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser(description='Discover bounded unparenthesized semantic structures')
    p.add_argument('dataset'); p.add_argument('--output',default='artifacts/semantic_structure_discovery_report.json'); a=p.parse_args()
    r=discover_unparenthesized_structure(json.loads(Path(a.dataset).read_text(encoding='utf-8')))
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':r['status'],'training':r.get('training',{}).get('uniquely_resolved'),'holdout':r.get('holdout',{}).get('passed'),'output':str(out)},ensure_ascii=False))
    if r['status']!='passed': raise SystemExit(1)
if __name__=='__main__': main()
