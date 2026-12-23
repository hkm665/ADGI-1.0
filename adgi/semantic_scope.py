"""Bounded recursive scope interpretation using previously induced semantic operators.

The parser handles an explicit fully-parenthesized expression grammar. It does not
claim to discover unrestricted syntax: marker identities/semantics are imported from
contrastive alpha.45/46 induction reports, while recursion and scope are evaluated
compositionally on unseen nested expressions.
"""
from __future__ import annotations
from typing import Any
from .semantic_operators import induce_negation_operator
from .semantic_composition import induce_binary_connective

class SemanticScopeError(ValueError):
    pass

class _Parser:
    def __init__(self, tokens: list[str], atoms: set[str], neg: str, binary: str):
        self.t, self.i, self.atoms, self.neg, self.binary = tokens, 0, atoms, neg, binary
    def peek(self): return self.t[self.i] if self.i < len(self.t) else None
    def pop(self):
        x = self.peek()
        if x is None: raise SemanticScopeError('unexpected end of expression')
        self.i += 1; return x
    def expr(self):
        token = self.pop()
        if token == self.neg:
            return {'kind':'not','child':self.expr()}
        if token == '(':
            left = self.expr()
            op = self.pop()
            if op != self.binary: raise SemanticScopeError('unknown or misplaced binary operator')
            right = self.expr()
            if self.pop() != ')': raise SemanticScopeError('missing closing parenthesis')
            return {'kind':'binary','operator':op,'left':left,'right':right}
        if token in self.atoms: return {'kind':'atom','name':token}
        raise SemanticScopeError(f'unknown token: {token}')
    def parse(self):
        tree = self.expr()
        if self.peek() is not None: raise SemanticScopeError('trailing tokens')
        return tree

def _eval(tree: dict[str, Any], values: dict[str, bool], table: dict[tuple[bool,bool],bool]) -> bool:
    if tree['kind']=='atom':
        if tree['name'] not in values or not isinstance(values[tree['name']], bool):
            raise SemanticScopeError(f"missing truth value for atom {tree['name']}")
        return values[tree['name']]
    if tree['kind']=='not': return not _eval(tree['child'], values, table)
    a = _eval(tree['left'], values, table); b = _eval(tree['right'], values, table)
    return table[(a,b)]

def _tokens(s: Any) -> list[str]:
    if not isinstance(s,str) or not s.strip(): raise SemanticScopeError('expression must be non-empty text')
    return s.split()

def evaluate_semantic_scope(dataset: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(dataset,dict) or not isinstance(dataset.get('atoms'),list): raise SemanticScopeError('atoms must be a list')
    atoms=set(dataset['atoms'])
    if not atoms or len(atoms)!=len(dataset['atoms']) or any(not isinstance(x,str) or not x for x in atoms): raise SemanticScopeError('atoms must be unique non-empty strings')
    neg_model=induce_negation_operator(dataset.get('negation_training',{}))
    bin_model=induce_binary_connective(dataset.get('connective_training',{}))
    if neg_model.get('status')!='operator_induced' or neg_model['operator']['position']!='prefix':
        return {'status':'operators_not_induced','negation':neg_model.get('status'),'connective':bin_model.get('status')}
    if bin_model.get('status')!='connective_induced':
        return {'status':'operators_not_induced','negation':neg_model.get('status'),'connective':bin_model.get('status')}
    neg=neg_model['operator']['marker']; binary=bin_model['connective']['marker']
    table={(x['left'],x['right']):x['result'] for x in bin_model['connective']['truth_table']}
    def run(row):
        tree=_Parser(_tokens(row.get('expression')),atoms,neg,binary).parse()
        value=_eval(tree,row.get('atom_truths',{}),table)
        return {'status':'interpreted','tree':tree,'truth':value}
    cases=[]
    for i,row in enumerate(dataset.get('training',[])):
        if not isinstance(row,dict): raise SemanticScopeError(f'training[{i}] must be an object')
        if not isinstance(row.get('expected_truth'),bool): raise SemanticScopeError(f'training[{i}] expected_truth must be boolean')
        actual=run(row); cases.append({'expression':row['expression'],'actual':actual,'passed':actual['truth'] is row['expected_truth']})
    hold=[]
    for i,row in enumerate(dataset.get('holdout',[])):
        if not isinstance(row,dict): raise SemanticScopeError(f'holdout[{i}] must be an object')
        try: actual=run(row)
        except SemanticScopeError as exc: actual={'status':'unknown','reason':str(exc)}
        expected_status=row.get('expected_status','interpreted')
        ok=(actual['status']=='unknown') if expected_status=='unknown' else (actual['status']=='interpreted' and actual['truth'] is row.get('expected_truth'))
        hold.append({'expression':row.get('expression'),'actual':actual,'expected_status':expected_status,'expected_truth':row.get('expected_truth'),'passed':ok})
    passed=sum(x['passed'] for x in hold)
    train_ok=all(x['passed'] for x in cases)
    return {'status':'passed' if train_ok and hold and passed==len(hold) else 'failed',
            'induced_markers':{'negation':neg,'binary':binary},'training':{'count':len(cases),'passed':sum(x['passed'] for x in cases),'cases':cases},
            'holdout':{'count':len(hold),'passed':passed,'accuracy':passed/len(hold) if hold else 0.0,'cases':hold},
            'assurance':'recursive interpretation of a bounded fully-parenthesized grammar using independently induced alpha.45/46 operators; atom truth values are externally supplied; no free-form syntax discovery, quantification, tense, modality, or real-world truth verification'}

def main():
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser(description='Run bounded recursive semantic scope evaluation')
    p.add_argument('dataset'); p.add_argument('--output',default='artifacts/semantic_scope_report.json'); a=p.parse_args()
    r=evaluate_semantic_scope(json.loads(Path(a.dataset).read_text(encoding='utf-8')))
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':r['status'],'training':r.get('training',{}).get('passed'),'holdout':r.get('holdout',{}).get('passed'),'output':str(out)},ensure_ascii=False))
    if r['status']!='passed': raise SystemExit(1)
if __name__=='__main__': main()
