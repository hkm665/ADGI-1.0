"""Exact bounded linear-relation reasoning over rational numbers.

This module combines explicitly supplied affine equations. It does not infer
that observations are universal laws; callers must preserve provenance and
validate transferred relations against the target context.
"""
from __future__ import annotations
import argparse
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

class RelationReasoningError(ValueError):
    pass

def _frac(value: Any) -> Fraction:
    if type(value) is int:
        return Fraction(value)
    if isinstance(value, str):
        try: return Fraction(value)
        except (ValueError, ZeroDivisionError): pass
    raise RelationReasoningError(f"coefficient/constant must be an integer or rational string: {value!r}")

def _rref(rows: list[list[Fraction]], nvars: int) -> tuple[list[list[Fraction]], list[int]]:
    a = [row[:] for row in rows]
    pivots: list[int] = []; r = 0
    for c in range(nvars):
        pivot = next((i for i in range(r, len(a)) if a[i][c]), None)
        if pivot is None: continue
        a[r], a[pivot] = a[pivot], a[r]
        scale = a[r][c]; a[r] = [v / scale for v in a[r]]
        for i in range(len(a)):
            if i != r and a[i][c]:
                factor = a[i][c]
                a[i] = [x - factor*y for x,y in zip(a[i],a[r])]
        pivots.append(c); r += 1
        if r == len(a): break
    return a, pivots

def _solve(matrix: list[list[Fraction]], rhs: list[Fraction], nvars: int) -> list[Fraction] | None:
    if not matrix: return [Fraction(0)] * nvars if all(v == 0 for v in rhs) else None
    aug = [row[:] + [b] for row,b in zip(matrix,rhs)]
    rr,pivots = _rref(aug, nvars)
    for row in rr:
        if all(v == 0 for v in row[:nvars]) and row[nvars] != 0: return None
    solution = [Fraction(0)] * nvars
    for i,p in enumerate(pivots):
        if p < nvars: solution[p] = rr[i][nvars]
    return solution

def reason_affine_relations(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data,dict): raise RelationReasoningError("input must be an object")
    variables=data.get("variables")
    relations=data.get("relations")
    queries=data.get("queries",[])
    if not isinstance(variables,list) or not variables or len(set(variables)) != len(variables) or not all(isinstance(v,str) and v for v in variables):
        raise RelationReasoningError("variables must be a non-empty list of unique names")
    if not isinstance(relations,list) or not relations: raise RelationReasoningError("relations must be a non-empty list")
    if not isinstance(queries,list): raise RelationReasoningError("queries must be a list")
    n=len(variables); rows=[]; ids=[]
    for i,item in enumerate(relations):
        if not isinstance(item,dict) or not isinstance(item.get("coefficients"),dict): raise RelationReasoningError(f"relations[{i}] malformed")
        coeff=item["coefficients"]
        if set(coeff)-set(variables): raise RelationReasoningError(f"relations[{i}] contains unknown variables")
        row=[_frac(coeff.get(v,0)) for v in variables]
        if not any(row): raise RelationReasoningError(f"relations[{i}] has all-zero coefficients")
        rows.append(row+[_frac(item.get("constant"))]); ids.append(str(item.get("id",f"r{i+1}")))
    rr,_=_rref(rows,n)
    inconsistent=any(all(v==0 for v in row[:n]) and row[n]!=0 for row in rr)
    if inconsistent:
        return {"status":"inconsistent_relation_set","variables":variables,"conflict":"equations imply 0 = nonzero",
                "input_relation_ids":ids,"derived_relations":[],"queries":[],"limitations":["Exact algebraic inconsistency does not identify which source relation is false."]}
    derived=[]
    # Pairwise sums/differences are deliberately generated as candidate consequences.
    for i in range(len(variables)):
        for j in range(i+1,len(variables)):
            for sign in (1,-1):
                coeff=[Fraction(0)]*n; coeff[i]=1; coeff[j]=Fraction(sign)
                q=coeff+[Fraction(0)]
                # Solve transpose(rows) * lambda = q; constants are part of the target vector.
                mat=[[rows[k][col] for k in range(len(rows))] for col in range(n)]
                lam=_solve(mat,q[:n],len(rows))
                if lam is not None:
                    const=sum(lam[k]*rows[k][n] for k in range(len(rows)))
                    label=f"{variables[i]} {'+' if sign==1 else '-'} {variables[j]} = {const}"
                    derived.append({"relation":label,"coefficients":{variables[i]:1,variables[j]:sign},
                                    "constant":str(const),"source_relation_ids":ids,
                                    "derivation_coefficients":{ids[k]:str(v) for k,v in enumerate(lam) if v}})
    query_results=[]
    for i,q in enumerate(queries):
        if not isinstance(q,dict) or not isinstance(q.get("coefficients"),dict): raise RelationReasoningError(f"queries[{i}] malformed")
        if set(q["coefficients"])-set(variables): raise RelationReasoningError(f"queries[{i}] contains unknown variables")
        target=[_frac(q["coefficients"].get(v,0)) for v in variables]+[_frac(q.get("constant"))]
        mat=[[rows[k][col] for k in range(len(rows))] for col in range(n+1)]
        lam=_solve(mat,target,len(rows))
        query_results.append({"id":q.get("id",f"q{i+1}"),"implied":lam is not None,
            "derivation_coefficients":({ids[k]:str(v) for k,v in enumerate(lam) if v} if lam is not None else None),
            "reason":"linear_combination_of_input_relations" if lam is not None else "not_implied_by_input_relations"})
    return {"status":"consistent_relation_set","variables":variables,"input_relation_ids":ids,
            "derived_relations":derived,"queries":query_results,
            "provenance":{"method":"exact_fraction_linear_combination","source":data.get("source","unspecified"),"requires_contextual_validation":True},
            "limitations":["Only exact affine equalities are combined.","No causal or real-world validity is inferred.","A consistent set may still be incomplete or based on false premises."]}

def validate_transfer(relation: dict[str, Any], target_states: list[dict[str, Any]], variables: list[str]) -> dict[str, Any]:
    coeff=relation.get("coefficients",{})
    if set(coeff)-set(variables): raise RelationReasoningError("transfer relation uses variables absent from target context")
    constant=_frac(relation.get("constant")); checks=[]
    for i,state in enumerate(target_states):
        if not isinstance(state,dict) or set(state)!=set(variables): raise RelationReasoningError(f"target_states[{i}] keys do not match variables")
        try: value=sum(_frac(coeff.get(v,0))*_frac(state[v]) for v in variables)
        except RelationReasoningError: raise
        checks.append({"state_index":i,"value":str(value),"expected":str(constant),"passed":value==constant})
    return {"status":"supported_on_target_observations" if checks and all(c["passed"] for c in checks) else "rejected_or_unverified",
            "checks":checks,"passed":bool(checks) and all(c["passed"] for c in checks),
            "warning":"Passing finite target observations does not prove universal transfer."}

def main():
    p=argparse.ArgumentParser(description="Exact affine relation composition and transfer checks")
    p.add_argument("dataset"); p.add_argument("--output",default="artifacts/relation_reasoning.json")
    a=p.parse_args(); data=json.loads(Path(a.dataset).read_text(encoding="utf-8")); result=reason_affine_relations(data)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"status":result["status"],"derived_count":len(result.get("derived_relations",[])),"queries":result.get("queries",[]),"output":str(out)},ensure_ascii=False,indent=2))
    if result["status"]!="consistent_relation_set": raise SystemExit(2)
if __name__=="__main__": main()
