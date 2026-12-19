"""Independent-evidence calibration for PCSE action constraints.

Only externally verified, source-allowlisted calibration records update Beta
posteriors. Validation records are scored but never update the posterior.
Records sharing a declared failure domain with the diagnosed signal are
quarantined. Regime changes create a new calibration epoch; old evidence is
retained for audit but is not pooled into the new regime.
"""
import math


class IndependentEvidenceCalibrator:
    TARGETS = ("execution_success", "dynamics_validity")

    def __init__(self, *, trusted_sources, alpha=1.0, beta=1.0,
                 min_samples=8):
        if not trusted_sources or alpha <= 0 or beta <= 0 or min_samples < 1:
            raise ValueError("trusted_sources, positive priors and min_samples required")
        self.trusted_sources = set(trusted_sources)
        self.alpha, self.beta = float(alpha), float(beta)
        self.min_samples = int(min_samples)
        self._records = {}
        self._regime = {target: "default" for target in self.TARGETS}
        self._history = []

    def set_regime(self, target, regime_id):
        self._check_target(target)
        if not regime_id:
            raise ValueError("regime_id is required")
        if self._regime[target] != regime_id:
            self._history.append({"target": target, "old_regime": self._regime[target],
                                  "new_regime": regime_id, "reason": "regime_change"})
            self._regime[target] = regime_id

    def _check_target(self, target):
        if target not in self.TARGETS:
            raise ValueError("unknown calibration target")

    def add_record(self, *, record_id, target, event_time, outcome,
                   source, partition, regime_id="default",
                   independently_verified=False, failure_domain,
                   diagnosed_failure_domain=None, leakage_group=None,
                   label_status="final"):
        self._check_target(target)
        if not record_id or record_id in self._records:
            raise ValueError("record_id must be unique")
        if outcome not in (0, 1) or partition not in ("calibration", "validation"):
            raise ValueError("outcome must be binary and partition calibration/validation")
        if not isinstance(event_time, (int, float)):
            raise ValueError("event_time must be numeric")
        reasons = []
        if source not in self.trusted_sources:
            reasons.append("untrusted_source")
        if not independently_verified:
            reasons.append("not_independently_verified")
        if label_status != "final":
            reasons.append("label_not_final")
        if not failure_domain or failure_domain == diagnosed_failure_domain:
            reasons.append("shared_or_unknown_failure_domain")
        if regime_id != self._regime[target]:
            reasons.append("stale_regime")
        if leakage_group is None:
            reasons.append("missing_leakage_group")
        else:
            overlaps = [
                prior for prior in self._records.values()
                if prior["target"] == target
                and prior["regime_id"] == regime_id
                and prior["leakage_group"] == leakage_group
                and prior["partition"] != partition
            ]
            if overlaps:
                reasons.append("cross_partition_leakage_group")
                # Retroactively quarantine both sides so insertion order cannot
                # leak validation outcomes into a calibration posterior.
                for prior in overlaps:
                    prior["accepted"] = False
                    prior["scored"] = False
                    if "cross_partition_leakage_group" not in prior["quarantine_reasons"]:
                        prior["quarantine_reasons"].append("cross_partition_leakage_group")
        accepted = not reasons and partition == "calibration"
        scored = not reasons and partition == "validation"
        row = {
            "record_id": record_id, "target": target, "event_time": event_time,
            "outcome": int(outcome), "source": source, "partition": partition,
            "regime_id": regime_id, "failure_domain": failure_domain,
            "leakage_group": leakage_group, "accepted": accepted,
            "scored": scored, "quarantine_reasons": reasons,
        }
        self._records[record_id] = row
        return dict(row)

    def posterior(self, target):
        self._check_target(target)
        rows = [r for r in self._records.values()
                if r["target"] == target and r["accepted"]
                and r["regime_id"] == self._regime[target]]
        successes = sum(r["outcome"] for r in rows)
        failures = len(rows) - successes
        a, b = self.alpha + successes, self.beta + failures
        n = len(rows)
        mean = a / (a + b)
        # 95% Wilson interval: stable even at all-success/all-failure boundaries.
        z = 1.96
        denom = 1 + z*z/n if n else 1
        center = (mean + z*z/(2*n)) / denom if n else mean
        radius = (z * math.sqrt(mean*(1-mean)/n + z*z/(4*n*n)) / denom
                  if n else 0.0)
        return {
            "target": target, "regime_id": self._regime[target],
            "alpha": a, "beta": b, "successes": successes, "failures": failures,
            "sample_count": n, "mean": mean,
            "interval_95": [max(0.0, center-radius), min(1.0, center+radius)],
            "calibrated": n >= self.min_samples,
            "decision_eligible": n >= self.min_samples,
            "warning": None if n >= self.min_samples else "insufficient_independent_calibration_evidence",
        }

    def effective_intervention(self):
        """Return a gated product; never substitute an uncalibrated point guess."""
        execution = self.posterior("execution_success")
        dynamics = self.posterior("dynamics_validity")
        eligible = execution["decision_eligible"] and dynamics["decision_eligible"]
        lo = execution["interval_95"][0] * dynamics["interval_95"][0]
        hi = execution["interval_95"][1] * dynamics["interval_95"][1]
        return {
            "decision_eligible": eligible,
            "effective_probability": (
                execution["mean"] * dynamics["mean"] if eligible else None
            ),
            "conservative_interval_95": [lo, hi] if eligible else None,
            "execution_sample_count": execution["sample_count"],
            "dynamics_sample_count": dynamics["sample_count"],
            "reason": None if eligible else "both_independent_calibrators_must_meet_min_samples",
            "assumption": "execution and dynamics validity are modeled as separate factors; dependence is not estimated",
        }

    def score_validation(self, target):
        posterior = self.posterior(target)
        rows = [r for r in self._records.values()
                if r["target"] == target and r["scored"]
                and r["regime_id"] == self._regime[target]]
        if not rows:
            return {"target": target, "count": 0, "brier": None, "log_loss": None}
        p = min(1-1e-12, max(1e-12, posterior["mean"]))
        brier = sum((p-r["outcome"])**2 for r in rows) / len(rows)
        loss = -sum(r["outcome"]*math.log(p)+(1-r["outcome"])*math.log(1-p)
                    for r in rows) / len(rows)
        return {"target": target, "count": len(rows), "brier": brier,
                "log_loss": loss, "prediction": p,
                "validation_groups": sorted({r["leakage_group"] for r in rows})}

    def diagnostics(self):
        return {
            "regimes": dict(self._regime),
            "posteriors": {t: self.posterior(t) for t in self.TARGETS},
            "accepted_calibration_records": sum(r["accepted"] for r in self._records.values()),
            "scored_validation_records": sum(r["scored"] for r in self._records.values()),
            "quarantined_records": [
                {"record_id": r["record_id"], "reasons": list(r["quarantine_reasons"])}
                for r in self._records.values() if not r["accepted"] and not r["scored"]
            ],
            "regime_history": list(self._history),
        }
