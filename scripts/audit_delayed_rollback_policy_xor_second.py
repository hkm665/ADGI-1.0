"""Strict independent audit for the second predeclared XOR seed batch."""
from scripts import audit_delayed_rollback_policy as base_module
EXPECTED_SEEDS=list(range(20261329,20261345))
def audit(payload,resamples=10000,seed=20261222):
    records=payload.get("seeds",[])
    ids=sorted(int(x["seed"]) for x in records)
    if ids!=EXPECTED_SEEDS:
        raise ValueError(f"expected exactly second XOR transfer seeds {EXPECTED_SEEDS}, got {ids}")
    base_module.EXPECTED_SEEDS=EXPECTED_SEEDS
    result=base_module.audit(payload,resamples,seed)
    result["expected_seed_ids"]=EXPECTED_SEEDS
    result["claim_boundary"]="Second independent 16-seed replication of the frozen zero-threshold policy on the same XOR task; not a broad task or production claim."
    return result
