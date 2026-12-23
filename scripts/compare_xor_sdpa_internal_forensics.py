"""Compare exact internal RoPE/SDPA tensor traces across XOR replicas."""
from __future__ import annotations
import argparse,json
from pathlib import Path

def compare_payloads(payloads):
    names=sorted(payloads)
    if len(names)<2: raise ValueError("at least two replicas are required")
    expected=sorted(int(x) for x in payloads[names[0]]["seed_ids"])
    rows={}
    for name,p in payloads.items():
        if sorted(int(x) for x in p["seed_ids"])!=expected: raise ValueError("replicas must use identical seed IDs")
        if not p["summary"]["within_runner_exact_all"]: raise ValueError(f"{name}: within-runner exactness failed")
        rows[name]={int(x["seed"]):x for x in p["per_seed"]}
        if sorted(rows[name])!=expected: raise ValueError(f"{name}: per-seed rows do not match seed_ids")
    pairs=[]
    for i,left in enumerate(names):
        for right in names[i+1:]:
            counts={}; details={}
            for seed in expected:
                a,b=rows[left][seed]["repeat_1"],rows[right][seed]["repeat_1"]
                if a["initial"]!=b["initial"]:
                    stage="initial_checkpoint_or_batch"
                else:
                    order_a=a.get("trace_order",list(a["trace"]))
                    order_b=b.get("trace_order",list(b["trace"]))
                    stage=None
                    limit=max(len(order_a),len(order_b))
                    for index in range(limit):
                        if index>=len(order_a) or index>=len(order_b) or order_a[index]!=order_b[index]:
                            stage=f"trace_order.{index}"
                            break
                        key=order_a[index]
                        if a["trace"].get(key,{}).get("sha256")!=b["trace"].get(key,{}).get("sha256"):
                            stage=key
                            break
                    if stage is None and a["loss_hex"]!=b["loss_hex"]: stage="loss"
                    if stage is None and a["gradient_sha256"]!=b["gradient_sha256"]: stage="all_parameter_gradients"
                if stage is not None: counts[stage]=counts.get(stage,0)+1
                details[str(seed)]={"first_mismatch_stage":stage,"exact":stage is None}
            pairs.append({"replica_a":left,"replica_b":right,"seed_count":len(expected),
                "mismatch_seed_count":sum(not x["exact"] for x in details.values()),
                "first_mismatch_stage_counts":counts,"per_seed":details})
    return {"experiment":"XOR RoPE/SDPA internal tensor pairwise comparison","seed_ids":expected,
      "replica_count":len(names),"replicas":{n:payloads[n]["environment"] for n in names},
      "pairwise":pairs,"summary":{"pair_count":len(pairs),"all_pairs_exact":all(not p["mismatch_seed_count"] for p in pairs)},
      "claim_boundary":"First unequal tensor in the recorded execution order only; internal fused-kernel arithmetic and causal attribution remain unresolved."}

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica-dir",required=True); parser.add_argument("--output",required=True)
    args=parser.parse_args(argv); payloads={}
    for path in sorted(Path(args.replica_dir).glob("adgi-xor-sdpa-internal-*/sdpa_*.json")):
        name=path.parent.name.removeprefix("adgi-xor-sdpa-internal-")
        payloads[name]=json.loads(path.read_text(encoding="utf-8"))
    result=compare_payloads(payloads)
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\\n",encoding="utf-8")
    print("SDPA_FORENSIC_SUMMARY="+json.dumps(result["summary"],sort_keys=True))
    for pair in result["pairwise"]:
        print("SDPA_PAIRWISE="+json.dumps({"a":pair["replica_a"],"b":pair["replica_b"],
          "mismatch_seed_count":pair["mismatch_seed_count"],"first_mismatch_stage_counts":pair["first_mismatch_stage_counts"]},sort_keys=True))
    return 0
if __name__=="__main__": raise SystemExit(main())
