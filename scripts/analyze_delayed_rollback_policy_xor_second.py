"""Analyze the frozen rollback policy on the second XOR transfer batch."""
from scripts import analyze_delayed_rollback_policy as base
EXPECTED_SEEDS=list(range(20261329,20261345))
def analyze(payload,resamples=10000,seed=20261222):
    ids=sorted(int(x["seed"]) for x in payload.get("seeds",[]))
    if ids!=EXPECTED_SEEDS:
        raise ValueError(f"expected exactly second XOR transfer seeds {EXPECTED_SEEDS}, got {ids}")
    result=base.analyze(payload,resamples,seed)
    result["claim_boundary"]="Second independent 16-seed replication on the same XOR task with frozen zero threshold; no general language-model or production rollback claim."
    result["expected_seed_ids"]=EXPECTED_SEEDS
    return result
