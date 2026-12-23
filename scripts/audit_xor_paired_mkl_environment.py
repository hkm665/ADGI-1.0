"""Paired same-host A/B/A and B/A/B MKL environment audit."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path

MODES = (("default_a1","default"),("compatible_b1","compatible"),("default_a2","default"),
         ("compatible_b2","compatible"),("default_a3","default"),("compatible_b3","compatible"))

def run_arm(name, mode, output, seeds):
    env=os.environ.copy()
    if mode=="compatible": env["MKL_CBWR"]="COMPATIBLE"
    else: env.pop("MKL_CBWR",None)
    command=[sys.executable,"scripts/audit_xor_first_update_forensics.py","--output",str(output),
             "--seeds",*[str(seed) for seed in seeds]]
    done=subprocess.run(command,env=env,text=True,capture_output=True)
    if done.returncode:
        raise RuntimeError(f"{name} failed ({done.returncode})\\n{done.stdout}\\n{done.stderr}")
    payload=json.loads(output.read_text(encoding="utf-8"))
    if not payload.get("summary",{}).get("within_runner_exact_all"):
        raise RuntimeError(f"{name}: within-process repeatability failed")
    return payload

def seed_rows(payload):
    return {int(row["seed"]):row for row in payload["per_seed"]}

def initial_fingerprint(row):
    repeat=row["repeat_1"]
    return {"initial":repeat["initial"],"batch_sha256":repeat["batch_sha256"]}

def update_fingerprint(row):
    raw=json.dumps(row["repeat_1"]["first_update"],sort_keys=True,separators=(",",":"))
    return hashlib.sha256(raw.encode()).hexdigest()

def compare_arms(arms,seeds):
    rows={name:seed_rows(payload) for name,payload in arms.items()}
    for name,per_seed in rows.items():
        if sorted(per_seed)!=sorted(seeds): raise ValueError(f"{name}: seed set mismatch")
    baseline=rows["default_a1"]
    for name,per_seed in rows.items():
        for seed in seeds:
            if initial_fingerprint(per_seed[seed])!=initial_fingerprint(baseline[seed]):
                raise ValueError(f"FAIL_CLOSED: {name} seed {seed} initial model/optimizer/RNG/batch mismatch")
    comparisons=[]
    plan=(
      ("default_repeatability","default_a1","default_a2"),
      ("default_repeatability_2","default_a1","default_a3"),
      ("compatible_repeatability","compatible_b1","compatible_b2"),
      ("compatible_repeatability_2","compatible_b1","compatible_b3"),
      ("paired_treatment_A_then_B","default_a1","compatible_b1"),
      ("paired_treatment_B_then_A","default_a2","compatible_b2"),
      ("paired_treatment_A_then_B_second","default_a3","compatible_b3"))
    for label,left,right in plan:
        exact=sum(update_fingerprint(rows[left][seed])==update_fingerprint(rows[right][seed]) for seed in seeds)
        comparisons.append({"comparison":label,"left":left,"right":right,"seed_count":len(seeds),
                            "exact_seed_count":exact,"mismatch_seed_count":len(seeds)-exact,
                            "all_exact":exact==len(seeds)})
    return {"seed_ids":seeds,
      "arms":{name:{"mode":mode,"environment":arms[name]["environment"],
                    "within_process_repeatable":arms[name]["summary"]["within_runner_exact_all"]}
              for name,mode in MODES},
      "initial_state_and_batch_fingerprints_equal_across_all_arms":True,
      "comparisons":comparisons,
      "summary":{"comparison_count":len(comparisons),
        "all_within_mode_repeats_exact":all(x["all_exact"] for x in comparisons if "repeatability" in x["comparison"]),
        "all_paired_treatment_exact":all(x["all_exact"] for x in comparisons if "paired_treatment" in x["comparison"])},
      "claim_boundary":"Same-host sequential environment-variable contrast only. MKL_CBWR does not prove active PyTorch kernels use MKL; interpret only alongside recorded backend diagnostics. No CPU-vendor or production determinism claim."}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    parser.add_argument("--seeds",type=int,nargs="+",required=True)
    args=parser.parse_args()
    root=Path(args.output); root.mkdir(parents=True,exist_ok=True)
    arms={}
    for name,mode in MODES: arms[name]=run_arm(name,mode,root/f"{name}.json",args.seeds)
    result=compare_arms(arms,args.seeds)
    (root/"paired_mkl_comparison.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\\n",encoding="utf-8")
    print("PAIRED_MKL_SUMMARY="+json.dumps(result["summary"],sort_keys=True))
    return 0
if __name__=="__main__": raise SystemExit(main())
