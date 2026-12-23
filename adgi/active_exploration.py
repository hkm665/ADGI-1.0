"""Bounded active exploration over explicit affine hypotheses.

Unknown means not entailed by supplied equations. Discriminator witnesses are
simulated inputs, never real-world observations. All arithmetic is exact.
"""
from __future__ import annotations
import argparse, itertools, json
from fractions import Fraction
from pathlib import Path
from typing import Any
from .relation_reasoning import _frac, _solve, _rref, RelationReasoningError


def _prepare(data: dict[str, Any]):
    if not isinstance(data, dict): raise RelationReasoningError("input must be an object")
    vs, rels = data.get("variables"), data.get("relations")
    if not isinstance(vs,list) or not vs or any(not isinstance(v,str) or not v for v in vs) or len(set(vs)) != len(vs):
        raise RelationReasoningError("variables must be a non-empty list of unique names")
    if not isinstance(rels,list): raise RelationReasoningError("relations must be a list")
    rows=[]; ids=[]
    for i,r in enumerate(rels):
        if not isinstance(r,dict) or not isinstance(r.get("coefficients"),dict): raise RelationReasoningError(f"relations[{i}] malformed")
        c=r["coefficients"]
        if set(c)-set(vs): raise RelationReasoningError(f"relations[{i}] contains unknown variables")
        a=[_frac(c.get(v,0)) for v in vs]
        if not any(a): raise RelationReasoningError(f"relations[{i}] has all-zero coefficients")
        rows.append(a+[_frac(r.get("constant"))]); ids.append(str(r.get("id",f"r{i+1}")))
    rr,_=_rref(rows,len(vs)) if rows else ([],[])
    bad=any(all(x==0 for x in row[:-1]) and row[-1]!=0 for row in rr)
    return vs,rows,ids,bad


def _entailed(rows, coeff, constant):
    if not rows: return (not any(coeff) and constant==0, [])
    mat=[[rows[k][j] for k in range(len(rows))] for j in range(len(coeff)+1)]
    target=coeff+[constant]
    lam=_solve(mat,target,len(rows))
    return lam is not None,lam


def _value_determined(rows, coeff):
    if not rows: return False, None, None
    n=len(coeff)
    mat=[[rows[k][j] for k in range(len(rows))] for j in range(n)]
    lam=_solve(mat,coeff,len(rows))
    if lam is None: return False,None,None
    value=sum(lam[k]*rows[k][n] for k in range(len(rows)))
    return True,value,lam


def identify_unknowns(data: dict[str,Any], candidate_forms=None):
    vs,rows,ids,bad=_prepare(data)
    if bad: return {"status":"inconsistent_relation_set","unknowns":[]}
    forms=candidate_forms if candidate_forms is not None else [{"id":v,"coefficients":{v:1},"constant":0} for v in vs]
    if not isinstance(forms,list): raise RelationReasoningError("candidate_forms must be a list")
    unknown=[]; determined=[]
    for i,f in enumerate(forms):
        if not isinstance(f,dict) or not isinstance(f.get("coefficients"),dict): raise RelationReasoningError(f"candidate_forms[{i}] malformed")
        cm=f["coefficients"]
        if set(cm)-set(vs): raise RelationReasoningError(f"candidate_forms[{i}] contains unknown variables")
        coeff=[_frac(cm.get(v,0)) for v in vs]
        if not any(coeff): raise RelationReasoningError(f"candidate_forms[{i}] has all-zero coefficients")
        ok,value,proof=_value_determined(rows,coeff)
        item={"id":str(f.get("id",f"form_{i+1}")),"coefficients":{v:str(c) for v,c in zip(vs,coeff) if c}}
        if ok:
            item["forced_value"]=str(value)
            item["proof_relation_ids"]=[ids[k] for k,x in enumerate(proof or []) if x]
            determined.append(item)
        else: item["reason"]="target_linear_form_not_forced_by_current_relations"; unknown.append(item)
    return {"status":"ok","unknown_count":len(unknown),"unknowns":unknown,"determined_count":len(determined),"determined":determined,
            "provenance":{"method":"exact_affine_row_span_test","input_relation_ids":ids},
            "limitations":["Unknown means not entailed by supplied equations, not false or unknowable.","Conclusions are conditional on supplied premises and variable set."]}


def rank_exploration_questions(data: dict[str,Any], questions=None, weights=None):
    vs,rows,ids,bad=_prepare(data)
    if bad: return {"status":"inconsistent_relation_set","ranked_questions":[]}
    if questions is None: questions=[{"id":v,"coefficients":{v:1}} for v in vs]
    if not isinstance(questions,list): raise RelationReasoningError("questions must be a list")
    weights=weights or {"uncertainty":"1/2","impact":"3/10","cost":"1/5"}
    if not isinstance(weights,dict) or set(weights)-{"uncertainty","impact","cost"}: raise RelationReasoningError("invalid score weights")
    w={k:_frac(weights.get(k,d)) for k,d in (("uncertainty","1/2"),("impact","3/10"),("cost","1/5"))}
    if any(x<0 for x in w.values()) or sum(w.values())<=0: raise RelationReasoningError("weights must be non-negative with positive total")
    total=sum(w.values()); w={k:x/total for k,x in w.items()}; out=[]
    for i,q in enumerate(questions):
        if not isinstance(q,dict) or not isinstance(q.get("coefficients"),dict): raise RelationReasoningError(f"questions[{i}] malformed")
        cm=q["coefficients"]
        if set(cm)-set(vs): raise RelationReasoningError(f"questions[{i}] contains unknown variables")
        c=[_frac(cm.get(v,0)) for v in vs]
        if not any(c): raise RelationReasoningError(f"questions[{i}] has all-zero coefficients")
        ok,_,_=_value_determined(rows,c)
        if ok: continue
        touched=sum(bool(x) for x in c); impact=Fraction(touched,len(vs)); cost=Fraction(1,touched); uncertainty=Fraction(1)
        score=w["uncertainty"]*uncertainty+w["impact"]*impact-w["cost"]*cost
        out.append({"id":str(q.get("id",f"q{i+1}")),"coefficients":{v:str(x) for v,x in zip(vs,c) if x},
                    "uncertainty":str(uncertainty),"impact":str(impact),"cost_proxy":str(cost),"score":str(score),"score_decimal":float(score),
                    "score_explanation":"normalized weighted uncertainty + impact - structural cost proxy"})
    out.sort(key=lambda x:(-x["score_decimal"],x["id"]))
    return {"status":"ok","ranked_questions":out,"weights":{k:str(v) for k,v in w.items()},
            "provenance":{"method":"deterministic_heuristic_question_ranking","input_relation_ids":ids},
            "limitations":["Scores are transparent prioritization heuristics, not objective scientific value.","Cost is a structural proxy, not measured experiment cost.","Already entailed questions are excluded."]}


def find_discriminator(data: dict[str,Any]):
    if not isinstance(data,dict): raise RelationReasoningError("input must be an object")
    vs,models,domains=data.get("variables"),data.get("models"),data.get("domains")
    if not isinstance(vs,list) or not vs or any(not isinstance(v,str) or not v for v in vs) or len(set(vs))!=len(vs): raise RelationReasoningError("variables must be unique non-empty names")
    if not isinstance(models,list) or len(models)<2: raise RelationReasoningError("models must contain at least two affine models")
    if not isinstance(domains,dict) or set(domains)!=set(vs): raise RelationReasoningError("domains must define exactly every variable")
    ranges=[]
    for v in vs:
        d=domains[v]
        if not isinstance(d,dict) or set(d)!={"min","max"}: raise RelationReasoningError(f"domain for {v} must contain min and max")
        lo,hi=d["min"],d["max"]
        if type(lo)is not int or type(hi)is not int or lo>hi or hi-lo>10000: raise RelationReasoningError(f"invalid or oversized integer domain for {v}")
        ranges.append(range(lo,hi+1))
    parsed=[]
    for i,m in enumerate(models):
        if not isinstance(m,dict) or not isinstance(m.get("coefficients"),dict): raise RelationReasoningError(f"models[{i}] malformed")
        cm=m["coefficients"]
        if set(cm)-set(vs): raise RelationReasoningError(f"models[{i}] contains unknown variables")
        parsed.append({"id":str(m.get("id",f"model_{i+1}")),"coeff":[_frac(cm.get(v,0)) for v in vs],"constant":_frac(m.get("constant",0))})
    tested=0
    for tup in itertools.product(*ranges):
        state=dict(zip(vs,tup)); preds=[sum(c*state[v] for c,v in zip(m["coeff"],vs))+m["constant"] for m in parsed]; tested+=1
        if len(set(preds))>1:
            return {"status":"discriminator_found","witness_state":state,"predictions":{m["id"]:str(p) for m,p in zip(parsed,preds)},
                    "models":[m["id"] for m in parsed],"states_tested":tested,
                    "provenance":{"method":"exhaustive_integer_domain_enumeration","model_ids":[m["id"] for m in parsed],"domains":domains},
                    "evidence_status":"simulated_discriminator_not_real_world_observation",
                    "limitations":["Witness distinguishes predictions only at this bounded input.","No bounded witness does not prove global equivalence."]}
    return {"status":"no_discriminator_in_bounded_domain","states_tested":tested,"model_ids":[m["id"] for m in parsed],
            "provenance":{"method":"exhaustive_integer_domain_enumeration","domains":domains},
            "limitations":["No distinction found in searched finite domain.","This does not prove equivalence outside the domain."]}


def main():
    p=argparse.ArgumentParser(description="ADGI bounded active exploration")
    p.add_argument("dataset"); p.add_argument("--mode",choices=["unknowns","rank","discriminate"],default="unknowns")
    p.add_argument("--output",default="artifacts/active_exploration.json"); a=p.parse_args()
    data=json.loads(Path(a.dataset).read_text(encoding="utf-8"))
    result=identify_unknowns(data) if a.mode=="unknowns" else rank_exploration_questions(data,data.get("questions")) if a.mode=="rank" else find_discriminator(data)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"status":result["status"],"output":str(out),"items":len(result.get("unknowns",result.get("ranked_questions",[])))},ensure_ascii=False))
    if result["status"]=="inconsistent_relation_set": raise SystemExit(2)
if __name__=="__main__": main()
