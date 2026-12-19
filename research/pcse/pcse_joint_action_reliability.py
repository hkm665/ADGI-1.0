"""Joint calibration of PCSE action execution and dynamics validity.

Unlike multiplying two marginal probabilities, this module estimates the
paired probability P(execution succeeds AND dynamics are valid) directly.
The pair labels may be statistically dependent; their measurement provenance
must nevertheless be independently verified and separated from diagnosed
failure domains.
"""
import math


class JointActionReliabilityCalibrator:
    CATEGORIES = ((1, 1), (1, 0), (0, 1), (0, 0))

    def __init__(self, *, trusted_execution_sources, trusted_dynamics_sources,
                 prior=1.0, min_pairs=30):
        if (not trusted_execution_sources or not trusted_dynamics_sources
                or prior <= 0 or min_pairs < 1):
            raise ValueError("trusted sources, positive prior and min_pairs required")
        self.trusted_execution_sources = set(trusted_execution_sources)
        self.trusted_dynamics_sources = set(trusted_dynamics_sources)
        self.prior = float(prior)
        self.min_pairs = int(min_pairs)
        self._pairs = {}
        self._regime = "default"
        self._history = []

    def set_regime(self, regime_id):
        if not regime_id:
            raise ValueError("regime_id is required")
        if regime_id != self._regime:
            self._history.append({"old_regime": self._regime,
                                  "new_regime": regime_id,
                                  "reason": "regime_change"})
            self._regime = regime_id

    def add_pair(self, *, pair_id, event_time, execution_success,
                 dynamics_valid, execution_source, dynamics_source,
                 execution_evidence_domain, dynamics_evidence_domain,
                 diagnosed_execution_failure_domain,
                 diagnosed_dynamics_failure_domain,
                 execution_independently_verified,
                 dynamics_independently_verified,
                 partition, regime_id="default", leakage_group,
                 label_status="final"):
        if not pair_id or pair_id in self._pairs:
            raise ValueError("pair_id must be unique")
        if execution_success not in (0, 1) or dynamics_valid not in (0, 1):
            raise ValueError("paired outcomes must be binary")
        if partition not in ("calibration", "validation"):
            raise ValueError("partition must be calibration or validation")
        if not isinstance(event_time, (int, float)):
            raise ValueError("event_time must be numeric")

        reasons = []
        if execution_source not in self.trusted_execution_sources:
            reasons.append("untrusted_execution_source")
        if dynamics_source not in self.trusted_dynamics_sources:
            reasons.append("untrusted_dynamics_source")
        if execution_source == dynamics_source:
            reasons.append("shared_evidence_source")
        if not execution_independently_verified:
            reasons.append("execution_not_independently_verified")
        if not dynamics_independently_verified:
            reasons.append("dynamics_not_independently_verified")
        if label_status != "final":
            reasons.append("label_not_final")
        if (not execution_evidence_domain or not dynamics_evidence_domain
                or execution_evidence_domain == dynamics_evidence_domain):
            reasons.append("shared_or_unknown_measurement_failure_domain")
        if execution_evidence_domain == diagnosed_execution_failure_domain:
            reasons.append("execution_evidence_shares_diagnosed_failure_domain")
        if dynamics_evidence_domain == diagnosed_dynamics_failure_domain:
            reasons.append("dynamics_evidence_shares_diagnosed_failure_domain")
        if regime_id != self._regime:
            reasons.append("stale_regime")
        if not leakage_group:
            reasons.append("missing_leakage_group")
        else:
            overlaps = [
                prior for prior in self._pairs.values()
                if prior["regime_id"] == regime_id
                and prior["leakage_group"] == leakage_group
                and prior["partition"] != partition
            ]
            if overlaps:
                reasons.append("cross_partition_leakage_group")
                for prior in overlaps:
                    prior["accepted"] = False
                    prior["scored"] = False
                    if "cross_partition_leakage_group" not in prior["quarantine_reasons"]:
                        prior["quarantine_reasons"].append("cross_partition_leakage_group")

        accepted = not reasons and partition == "calibration"
        scored = not reasons and partition == "validation"
        row = {
            "pair_id": pair_id, "event_time": event_time,
            "execution_success": int(execution_success),
            "dynamics_valid": int(dynamics_valid),
            "partition": partition, "regime_id": regime_id,
            "leakage_group": leakage_group, "accepted": accepted,
            "scored": scored, "quarantine_reasons": reasons,
        }
        self._pairs[pair_id] = row
        return dict(row)

    def _active(self, *, validation=False):
        flag = "scored" if validation else "accepted"
        return [r for r in self._pairs.values()
                if r[flag] and r["regime_id"] == self._regime]

    @staticmethod
    def _wilson(successes, n):
        if n == 0:
            return [0.0, 1.0]
        z = 1.959963984540054
        p = successes / n
        den = 1 + z*z/n
        center = (p + z*z/(2*n)) / den
        radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
        return [max(0.0, center-radius), min(1.0, center+radius)]

    def posterior(self):
        rows = self._active()
        counts = {category: 0 for category in self.CATEGORIES}
        for row in rows:
            counts[(row["execution_success"], row["dynamics_valid"])] += 1
        params = {category: self.prior + counts[category]
                  for category in self.CATEGORIES}
        total = sum(params.values())
        probs = {f"{e}{d}": params[(e, d)] / total
                 for e, d in self.CATEGORIES}
        p_exec = probs["11"] + probs["10"]
        p_dyn = probs["11"] + probs["01"]
        p_joint = probs["11"]
        covariance = p_joint - p_exec*p_dyn
        denom = math.sqrt(max(0.0, p_exec*(1-p_exec)*p_dyn*(1-p_dyn)))
        correlation = covariance / denom if denom > 0 else None
        n = len(rows)
        both = counts[(1, 1)]
        joint_alpha = params[(1, 1)]
        joint_beta = total - joint_alpha
        return {
            "regime_id": self._regime, "sample_count": n,
            "joint_beta_alpha": joint_alpha,
            "joint_beta_beta": joint_beta,
            "category_counts": {f"{e}{d}": counts[(e, d)] for e, d in self.CATEGORIES},
            "category_probabilities": probs,
            "execution_marginal": p_exec,
            "dynamics_marginal": p_dyn,
            "joint_success_probability": p_joint,
            "independence_product": p_exec*p_dyn,
            "dependence_delta": covariance,
            "dependence_correlation": correlation,
            "frechet_bounds_from_marginals": [
                max(0.0, p_exec+p_dyn-1.0), min(p_exec, p_dyn)],
            "joint_success_wilson_95": self._wilson(both, n),
            "decision_eligible": n >= self.min_pairs,
            "effective_intervention_probability": p_joint if n >= self.min_pairs else None,
            "warning": None if n >= self.min_pairs else "insufficient_independently_verified_paired_evidence",
            "interpretation": "joint paired estimate; no execution/dynamics independence assumption",
        }

    def score_validation(self):
        rows = self._active(validation=True)
        if not rows:
            return {"count": 0, "joint_brier": None, "joint_log_loss": None}
        pred = self.posterior()["category_probabilities"]
        joint_brier = sum(
            sum((pred[f"{e}{d}"] - int((r["execution_success"], r["dynamics_valid"]) == (e, d)))**2
                for e, d in self.CATEGORIES)
            for r in rows) / len(rows)
        log_loss = -sum(math.log(max(1e-12, pred[f'{r["execution_success"]}{r["dynamics_valid"]}']))
                        for r in rows) / len(rows)
        return {"count": len(rows), "joint_brier": joint_brier,
                "joint_log_loss": log_loss}

    def diagnostics(self):
        return {
            "posterior": self.posterior(),
            "validation": self.score_validation(),
            "quarantined_pairs": [
                {"pair_id": r["pair_id"], "reasons": list(r["quarantine_reasons"])}
                for r in self._pairs.values() if not r["accepted"] and not r["scored"]],
            "regime_history": list(self._history),
        }
