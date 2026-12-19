"""Paired synthetic benchmark for dependent action execution/dynamics validity."""
import json
from pcse_joint_action_reliability import JointActionReliabilityCalibrator


def model():
    return JointActionReliabilityCalibrator(
        trusted_execution_sources={"actuator_audit"},
        trusted_dynamics_sources={"dynamics_lab"}, min_pairs=30)


def insert(m, prefix, e, d, partition="calibration", **kw):
    args = dict(
        pair_id=prefix, event_time=len(m._pairs),
        execution_success=e, dynamics_valid=d,
        execution_source="actuator_audit", dynamics_source="dynamics_lab",
        execution_evidence_domain="actuator_audit_store",
        dynamics_evidence_domain="dynamics_validation_lab",
        diagnosed_execution_failure_domain="plant_controller",
        diagnosed_dynamics_failure_domain="physics_model",
        execution_independently_verified=True,
        dynamics_independently_verified=True,
        partition=partition, regime_id="default",
        leakage_group=f"{partition}-only", label_status="final")
    args.update(kw)
    return m.add_pair(**args)


def run_pattern(name, counts):
    m = model()
    idx = 0
    for (e, d), count in counts.items():
        for _ in range(count):
            insert(m, f"{name}-cal-{idx}", e, d)
            idx += 1
    calibration = m.posterior()
    # Held-out paired observations preserve the same joint distribution,
    # while using distinct pair IDs and a disjoint validation group.
    valid_idx = 0
    for (e, d), count in counts.items():
        valid_count = count // 10
        for _ in range(valid_count):
            insert(m, f"{name}-valid-{valid_idx}", e, d, partition="validation")
            valid_idx += 1
    validation = m.score_validation()
    final = m.posterior()
    assert final["sample_count"] == calibration["sample_count"]
    assert final["category_counts"] == calibration["category_counts"]
    return {"case": name, "calibration": calibration,
            "validation": validation,
            "validation_did_not_update": final["sample_count"] == calibration["sample_count"]}


def main():
    cases = [
        run_pattern("independent-90x90", {(1, 1): 810, (1, 0): 90,
                                          (0, 1): 90, (0, 0): 10}),
        run_pattern("positively-correlated-common-cause", {(1, 1): 900,
                                                           (0, 0): 100}),
        run_pattern("negatively-correlated-tradeoff", {(1, 0): 500,
                                                       (0, 1): 500}),
    ]

    bad = model()
    insert(bad, "shared-source", 1, 1, dynamics_source="actuator_audit")
    insert(bad, "shared-domain", 1, 1,
           dynamics_evidence_domain="actuator_audit_store")
    shared = bad.diagnostics()

    drift = model()
    insert(drift, "old-1", 1, 1)
    insert(drift, "old-2", 1, 1)
    before = drift.posterior()
    drift.set_regime("after-mechanism-shift")
    after = drift.posterior()

    result = {
        "benchmark": "pcse_joint_action_reliability_v1",
        "synthetic_only": True,
        "cases": cases,
        "negative_controls": {
            "shared_measurement_source_accepted": shared["posterior"]["sample_count"],
            "shared_measurement_domain_accepted": shared["posterior"]["sample_count"],
            "quarantined_pairs": len(shared["quarantined_pairs"]),
            "regime_before_count": before["sample_count"],
            "regime_after_count": after["sample_count"],
            "decision_eligible_after_regime_change": after["decision_eligible"],
        },
    }
    assert cases[0]["calibration"]["decision_eligible"]
    assert abs(cases[0]["calibration"]["dependence_delta"]) < .02
    assert cases[1]["calibration"]["joint_success_probability"] > cases[1]["calibration"]["independence_product"] + .05
    assert cases[2]["calibration"]["joint_success_probability"] < cases[2]["calibration"]["independence_product"] - .1
    assert shared["posterior"]["sample_count"] == 0
    assert len(shared["quarantined_pairs"]) == 2
    assert after["sample_count"] == 0 and not after["decision_eligible"]
    with open("pcse_joint_action_reliability_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
