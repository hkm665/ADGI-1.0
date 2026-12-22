"""Compare two independently hosted XOR seed reproducibility artifacts."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def compare(a,b):
    if sorted(a["seed_ids"]) != sorted(b["seed_ids"]):
        raise ValueError("replicas must contain exactly the same seed IDs")
    amap={int(x["seed"]):x for x in a["per_seed"]}
    bmap={int(x["seed"]):x for x in b["per_seed"]}
    ids=sorted(amap)
    rows=[]
    for seed in ids:
        x,y=amap[seed],bmap[seed]
        rows.append({
            "seed":seed,
            "cross_host_repeat1_exact":x["repeat_1_sha256"]==y["repeat_1_sha256"],
            "cross_host_repeat2_exact":x["repeat_2_sha256"]==y["repeat_2_sha256"],
            "parent_fingerprints_match":x["repeat_1"]["parent_fingerprints"]==y["repeat_1"]["parent_fingerprints"],
            "final_loss_delta_a":x["repeat_1"]["final_loss_delta_rollback_minus_keep"],
            "final_loss_delta_b":y["repeat_1"]["final_loss_delta_rollback_minus_keep"],
            "final_accuracy_delta_a":x["repeat_1"]["final_accuracy_delta_rollback_minus_keep"],
            "final_accuracy_delta_b":y["repeat_1"]["final_accuracy_delta_rollback_minus_keep"],
        })
    return {
        "experiment":"cross-host XOR reproducibility comparison",
        "seed_ids":ids,
        "replica_a_environment":a["environment"],
        "replica_b_environment":b["environment"],
        "summary":{
            "seed_count":len(ids),
            "cross_host_repeat1_exact_count":sum(x["cross_host_repeat1_exact"] for x in rows),
            "cross_host_repeat2_exact_count":sum(x["cross_host_repeat2_exact"] for x in rows),
            "parent_fingerprint_match_count":sum(x["parent_fingerprints_match"] for x in rows),
            "all_cross_host_repeat1_exact":all(x["cross_host_repeat1_exact"] for x in rows),
            "all_parent_fingerprints_match":all(x["parent_fingerprints_match"] for x in rows),
        },
        "per_seed":rows,
        "claim_boundary":"Compares identical seeds across two CI replicas. Differences identify a reproducibility gap, not its cause."
    }

def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("--replica-a",required=True)
    p.add_argument("--replica-b",required=True)
    p.add_argument("--output",required=True)
    args=p.parse_args(argv)
    a=json.loads(Path(args.replica_a).read_text())
    b=json.loads(Path(args.replica_b).read_text())
    result=compare(a,b)
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(result["summary"],indent=2,sort_keys=True))
    return 0
if __name__=="__main__":
    raise SystemExit(main())
