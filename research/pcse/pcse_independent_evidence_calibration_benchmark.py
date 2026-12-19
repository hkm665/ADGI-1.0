"""Synthetic held-out evaluation of independent action-evidence calibration."""
import json
from pcse_independent_evidence_calibration import IndependentEvidenceCalibrator


def run_case(name, success_rate, *, seed, source="actuator_audit",
             failure_domain="audit_store", verified=True, regime="default"):
    model = IndependentEvidenceCalibrator(
        trusted_sources={"actuator_audit", "dynamics_holdout"}, min_samples=20)
    # Deterministic pseudo-random stream, isolated train and validation groups.
    state = seed
    def bit():
        nonlocal state
        state = (1103515245 * state + 12345) % (2**31)
        return 1 if state / (2**31) < success_rate else 0
    for i in range(200):
        model.add_record(
            record_id=f"{name}-train-{i}", target="execution_success",
            event_time=i, outcome=bit(), source=source,
            partition="calibration", regime_id=regime,
            independently_verified=verified, failure_domain=failure_domain,
            diagnosed_failure_domain="plant_controller",
            leakage_group="train-only", label_status="final")
    for i in range(200):
        model.add_record(
            record_id=f"{name}-dynamics-train-{i}", target="dynamics_validity",
            event_time=i, outcome=bit(), source="dynamics_holdout",
            partition="calibration", regime_id=regime,
            independently_verified=verified, failure_domain=failure_domain,
            diagnosed_failure_domain="plant_controller",
            leakage_group="dynamics-train-only", label_status="final")
    train = model.posterior("execution_success")
    dynamics_train = model.posterior("dynamics_validity")
    # Independent validation group is scored only after fitting is complete.
    for i in range(200):
        model.add_record(
            record_id=f"{name}-valid-{i}", target="execution_success",
            event_time=200+i, outcome=bit(), source="actuator_audit",
            partition="validation", regime_id=regime,
            independently_verified=True, failure_domain="audit_store",
            diagnosed_failure_domain="plant_controller",
            leakage_group="heldout-only", label_status="final")
    for i in range(200):
        model.add_record(
            record_id=f"{name}-dynamics-valid-{i}", target="dynamics_validity",
            event_time=200+i, outcome=bit(), source="dynamics_holdout",
            partition="validation", regime_id=regime,
            independently_verified=True, failure_domain="validation_lab",
            diagnosed_failure_domain="plant_controller",
            leakage_group="dynamics-heldout-only", label_status="final")
    score = model.score_validation("execution_success")
    dynamics_score = model.score_validation("dynamics_validity")
    return {"case": name, "truth_rate": success_rate,
            "posterior": train, "dynamics_posterior": dynamics_train,
            "validation": score, "dynamics_validation": dynamics_score,
            "effective_intervention": model.effective_intervention(),
            "posterior_count_after_validation": model.posterior("execution_success")["sample_count"]}


def main():
    rows = [
        run_case("healthy-95", .95, seed=101),
        run_case("degraded-60", .60, seed=202),
        run_case("failed-10", .10, seed=303),
        run_case("untrusted-source", .95, seed=404, source="model_self_report"),
        run_case("shared-failure-domain", .95, seed=505, failure_domain="plant_controller"),
        run_case("unverified-telemetry", .95, seed=606, verified=False),
    ]
    # A regime change must make the old calibration ineligible.
    drift = IndependentEvidenceCalibrator(
        trusted_sources={"actuator_audit"}, min_samples=20)
    for i in range(200):
        drift.add_record(record_id=f"old-{i}", target="execution_success",
                         event_time=i, outcome=1, source="actuator_audit",
                         partition="calibration", independently_verified=True,
                         failure_domain="audit_store",
                         diagnosed_failure_domain="plant_controller",
                         leakage_group="old-train")
    before = drift.posterior("execution_success")
    drift.set_regime("execution_success", "after-drift")
    after = drift.posterior("execution_success")
    result = {
        "benchmark": "pcse_independent_evidence_calibration_v1",
        "synthetic_only": True, "seeded_cases": rows,
        "regime_drift": {"before_count": before["sample_count"],
                         "after_count": after["sample_count"],
                         "decision_eligible_after": after["decision_eligible"]},
        "negative_controls": {
            "untrusted_source_updates": rows[3]["posterior"]["sample_count"],
            "shared_failure_domain_updates": rows[4]["posterior"]["sample_count"],
            "unverified_telemetry_updates": rows[5]["posterior"]["sample_count"],
            "validation_leakage": all(
                r["posterior_count_after_validation"] == r["posterior"]["sample_count"]
                for r in rows),
        },
    }
    assert rows[0]["posterior"]["sample_count"] == 200
    assert rows[1]["posterior"]["sample_count"] == 200
    assert rows[2]["posterior"]["sample_count"] == 200
    assert rows[0]["dynamics_posterior"]["sample_count"] == 200
    assert all(r["posterior"]["sample_count"] == 0 for r in rows[3:])
    assert rows[3]["dynamics_posterior"]["sample_count"] == 200
    assert all(r["dynamics_posterior"]["sample_count"] == 0 for r in rows[4:])
    assert rows[0]["effective_intervention"]["decision_eligible"]
    assert not rows[3]["effective_intervention"]["decision_eligible"]
    assert result["negative_controls"]["validation_leakage"]
    assert after["sample_count"] == 0 and not after["decision_eligible"]
    with open("pcse_independent_evidence_calibration_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
