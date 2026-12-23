"""Strict independent audit for the predeclared XOR transfer seed batch."""
from scripts import audit_delayed_rollback_policy as base_module
EXPECTED_SEEDS=list(range(20261313,20261329))
def audit(payload,resamples=10000,seed=20261222):
    records=payload.get("seeds",[])
    ids=sorted(int(x["seed"]) for x in records)
    if ids!=EXPECTED_SEEDS:
        raise ValueError(f"expected exactly XOR transfer seeds {EXPECTED_SEEDS}, got {ids}")
    # Reuse the independently tested audit implementation, binding it to this
    # predeclared, disjoint seed set before evaluating any observed outcomes.
    base_module.EXPECTED_SEEDS=EXPECTED_SEEDS
    result=base_module.audit(payload,resamples,seed)
    result["expected_seed_ids"]=EXPECTED_SEEDS
    result["claim_boundary"]="Frozen zero-threshold policy on one independent XOR task batch only; not a general language-model or production claim."
    return result
