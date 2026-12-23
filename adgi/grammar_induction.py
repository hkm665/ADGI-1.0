"""Bounded unsupervised sequence-grammar induction using an MDL objective.

This is a distributional grammar learner, not a natural-language parser. It
learns reusable contiguous chunks from raw token sequences without gold spans,
parse trees, or semantic labels. Training/holdout separation is explicit.
"""
from __future__ import annotations
from collections import Counter
from typing import Any

class GrammarInductionError(ValueError):
    pass

def _tokens(sequence: Any, index: int) -> list[str]:
    if isinstance(sequence, str):
        out = sequence.split()
    elif isinstance(sequence, list) and all(isinstance(x, str) and x for x in sequence):
        out = list(sequence)
    else:
        raise GrammarInductionError(f"sequences[{index}] must be text or a non-empty-token list")
    if not out:
        raise GrammarInductionError(f"sequences[{index}] is empty")
    return out

def _non_overlapping_positions(seq: list[str], phrase: tuple[str, ...]) -> list[int]:
    positions=[]; i=0; n=len(phrase)
    while i <= len(seq)-n:
        if tuple(seq[i:i+n]) == phrase:
            positions.append(i); i += n
        else: i += 1
    return positions

def _replace(seq: list[str], phrase: tuple[str, ...], symbol: str) -> list[str]:
    out=[]; i=0; n=len(phrase)
    while i < len(seq):
        if tuple(seq[i:i+n]) == phrase:
            out.append(symbol); i += n
        else:
            out.append(seq[i]); i += 1
    return out

def _mdl_cost(sequences: list[list[str]], rules: list[dict[str, Any]]) -> int:
    # Unit-cost code: corpus symbols plus rule RHS symbols and one rule header.
    return sum(map(len, sequences)) + sum(1 + len(r["rhs"]) for r in rules)

def induce_sequence_grammar(dataset: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(dataset, dict): raise GrammarInductionError("dataset must be an object")
    raw_train=dataset.get("training")
    raw_hold=dataset.get("holdout")
    if not isinstance(raw_train,list) or not raw_train: raise GrammarInductionError("training must be a non-empty list")
    if not isinstance(raw_hold,list) or not raw_hold: raise GrammarInductionError("holdout must be a non-empty list")
    train=[_tokens(x,i) for i,x in enumerate(raw_train)]
    hold=[_tokens(x,i) for i,x in enumerate(raw_hold)]
    max_len=dataset.get("max_phrase_length",5)
    max_rules=dataset.get("max_rules",32)
    if not isinstance(max_len,int) or max_len<2 or max_len>12: raise GrammarInductionError("max_phrase_length must be 2..12")
    if not isinstance(max_rules,int) or max_rules<1 or max_rules>256: raise GrammarInductionError("max_rules must be 1..256")
    encoded=[list(s) for s in train]; rules=[]; baseline=sum(map(len,encoded)); trace=[]
    for _ in range(max_rules):
        counts=Counter()
        for seq in encoded:
            for n in range(2,min(max_len,len(seq))+1):
                counts.update(tuple(seq[i:i+n]) for i in range(len(seq)-n+1))
        candidates=[]
        for phrase,freq in counts.items():
            if freq<2: continue
            occurrences=sum(len(_non_overlapping_positions(seq,phrase)) for seq in encoded)
            if occurrences<2: continue
            # Net savings versus literal sequence: each replacement saves n-1;
            # a new rule costs one header plus n RHS symbols.
            gain=occurrences*(len(phrase)-1)-(len(phrase)+1)
            if gain>0: candidates.append((gain,occurrences,len(phrase),phrase))
        if not candidates: break
        candidates.sort(key=lambda x:(x[0],x[1],x[2],x[3]),reverse=True)
        gain,occurrences,n,phrase=candidates[0]
        symbol=f"NT{len(rules)+1}"
        before=_mdl_cost(encoded,rules)
        encoded=[_replace(seq,phrase,symbol) for seq in encoded]
        rules.append({"symbol":symbol,"rhs":list(phrase),"training_occurrences":occurrences,"estimated_gain":gain})
        after=_mdl_cost(encoded,rules)
        trace.append({"symbol":symbol,"before_mdl_cost":before,"after_mdl_cost":after,"measured_reduction":before-after})
        if after>=before:
            # Defensive rollback; a candidate must improve the actual objective.
            rules.pop(); break
    final_cost=_mdl_cost(encoded,rules)
    def encode(seq):
        out=list(seq)
        for rule in rules: out=_replace(out,tuple(rule["rhs"]),rule["symbol"])
        return out
    hold_results=[]
    for i,seq in enumerate(hold):
        encoded_seq=encode(seq)
        hold_results.append({"id":str(i),"input":seq,"encoded":encoded_seq,
                             "covered_by_learned_rules":any(x.startswith("NT") for x in encoded_seq),
                             "compression_ratio":len(encoded_seq)/len(seq)})
    compressed=sum(len(x["encoded"]) for x in hold_results)
    total=sum(len(x) for x in hold)
    return {"status":"passed" if rules and final_cost<baseline else "no_compressible_grammar",
            "algorithm":"greedy repeated-subsequence induction with minimum-description-length acceptance",
            "training":{"sequence_count":len(train),"literal_symbol_count":baseline,
                        "encoded_symbol_count":sum(map(len,encoded)),"mdl_cost_before":baseline,
                        "mdl_cost_after":final_cost,"rules_learned":len(rules),"encoded_sequences":encoded},
            "grammar":{"rules":rules,"induction_trace":trace},
            "holdout":{"sequence_count":len(hold),"literal_symbol_count":total,
                       "encoded_symbol_count":compressed,"compression_ratio":compressed/total,
                       "covered_sequence_count":sum(x["covered_by_learned_rules"] for x in hold_results),"cases":hold_results},
            "assurance":"Unsupervised repeated-chunk induction over token sequences; no gold spans, parse trees, or semantic labels. MDL uses an explicit unit-cost coding approximation and greedy search, not globally optimal grammar inference. Holdout is never used to induce rules. Repeated chunks are distributional regularities, not proven syntactic constituents or meanings."}

def main():
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser(description="Induce reusable sequence grammar under an MDL objective")
    p.add_argument("dataset"); p.add_argument("--output",default="artifacts/grammar_induction_report.json")
    a=p.parse_args(); result=induce_sequence_grammar(json.loads(Path(a.dataset).read_text(encoding="utf-8")))
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":result["status"],"rules":result["grammar"]["rules"],"holdout_coverage":result["holdout"]["covered_sequence_count"],"output":str(out)},ensure_ascii=False))
    if result["status"]!="passed": raise SystemExit(1)
if __name__=="__main__": main()
