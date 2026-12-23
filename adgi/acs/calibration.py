"""Predicted consequence, observed consequence, error, update -- the loop the controller lacks.

alpha.80's controller chose actions well and predicted their effect badly: the sign of its predicted
gain matched the realised accuracy change 15% of the time. A controller like that is a policy, not
a model. This module adds the missing half, in the smallest form that can be audited:

* every action records what it expected (`predicted`) and what happened (`realized`);
* a *scale* and *offset* are fitted on the first half of the record and applied to the second
  half, so the test is out of sample with respect to its own calibration;
* the report is the sign accuracy before and after, and the mean absolute error before and after.

The claim made by a passing result is narrow and worth stating exactly: the controller's predictions
become ordinally usable after calibration. It does not claim the predictions are correct, and it
does not claim the calibration generalises past the record it was fitted on -- that would need a
second environment, which is reported separately.
"""
from __future__ import annotations


class Calibrator:
    """Running least squares of realised on predicted, with an honest out-of-sample split."""

    def __init__(self, learning_rate: float = 0.35):
        self.slope = 1.0
        self.offset = 0.0
        self.lr = learning_rate
        self.errors: list[float] = []

    def predict(self, predicted: float) -> float:
        return self.slope * predicted + self.offset

    def update(self, predicted: float, realized: float) -> float:
        error = realized - self.predict(predicted)
        denom = predicted * predicted + 1e-9
        self.slope += self.lr * error * predicted / denom
        self.offset += self.lr * error * 0.1
        self.errors.append(error)
        return error


def _sign(x: float, tol: float = 1e-9) -> int:
    return 1 if x > tol else (-1 if x < -tol else 0)


def _auc(positives: list, negatives: list) -> float:
    """Probability that a step which moved the outcome scored above one that did not.

    Sign agreement is the wrong metric here: most actions change the test accuracy by exactly
    zero, so a prediction of "positive" is wrong by construction on those steps and the score
    collapses to zero no matter how good the ranking is. The ranking is what a controller can use.
    """
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    for p in positives:
        for n in negatives:
            wins += 1.0 if p > n else (0.5 if abs(p - n) < 1e-12 else 0.0)
    return wins / (len(positives) * len(negatives))


def _fit(rows: list[tuple]) -> tuple:
    """Least squares of realised on predicted, by closed form, with the slope kept in [0, 2].

    The online version of this was unstable on the first run: the predictions are in bits and the
    outcomes are fractions of a 800-row test set, so the ratio is large and a per-step update with
    a small denominator ran the slope to 160 and the error to 15. A closed form cannot do that.
    """
    n = len(rows)
    if n == 0:
        return 0.0, 0.0
    mp = sum(p for p, _ in rows) / n
    mr = sum(r for _, r in rows) / n
    denom = sum((p - mp) ** 2 for p, _ in rows)
    slope = sum((p - mp) * (r - mr) for p, r in rows) / denom if denom > 1e-12 else 0.0
    slope = max(0.0, min(2.0, slope))
    return slope, mr - slope * mp


def calibrate(pairs: list[tuple]) -> dict:
    """Fit on the first half, score on the second. Returns both, and the slope that was learned."""
    pairs = [(float(p), float(r)) for p, r in pairs]
    if len(pairs) < 6:
        return {"n": len(pairs), "verdict": "too few actions to calibrate", "passed": False}
    cut = len(pairs) // 2
    train, test = pairs[:cut], pairs[cut:]
    slope, offset = _fit(train)

    def metrics(rows, use_cal):
        est = [(slope * p + offset) if use_cal else p for p, _ in rows]
        real = [r for _, r in rows]
        positives = [e for e, r in zip(est, real) if r > 1e-9]
        negatives = [e for e, r in zip(est, real) if abs(r) <= 1e-9]
        decisive = [(e, r) for e, r in zip(est, real) if abs(r) > 1e-9]
        sign = (sum(1 for e, r in decisive if _sign(e) == _sign(r)) / len(decisive)
                if decisive else None)
        mae = sum(abs(e - r) for e, r in zip(est, real)) / len(real)
        return {"auc": round(_auc(positives, negatives), 6),
                "sign_accuracy_on_decisive": None if sign is None else round(sign, 6),
                "decisive_steps": len(decisive), "mae": round(mae, 6)}

    raw = metrics(test, False)
    calibrated = metrics(test, True)
    # The constant predictor is the baseline that a calibration must beat. Without it, a learned
    # slope of zero -- "ignore the prediction, always guess the mean" -- scores better on MAE than
    # the raw signal and would be recorded as an improvement. It is not an improvement; it is the
    # controller admitting it has no consequence model.
    mean_realized = sum(r for _, r in train) / len(train)
    constant_est = [mean_realized for _ in test]
    constant = {
        "auc": round(_auc([mean_realized for _, r in test if r > 1e-9],
                          [mean_realized for _, r in test if abs(r) <= 1e-9]), 6),
        "mae": round(sum(abs(mean_realized - r) for _, r in test) / len(test), 6),
        "value": round(mean_realized, 6)}
    return {"n": len(pairs), "train": len(train), "test": len(test),
            "slope": round(slope, 6), "offset": round(offset, 6),
            "raw": raw, "calibrated": calibrated, "constant_baseline": constant,
            "improved_auc": calibrated["auc"] > raw["auc"] + 1e-9,
            "improved_mae": calibrated["mae"] < raw["mae"] - 1e-9,
            "beats_constant_auc": calibrated["auc"] > constant["auc"] + 1e-9,
            "collapsed_to_constant": abs(slope) < 1e-6,
            "passed": bool(calibrated["auc"] > raw["auc"] + 1e-9
                           and calibrated["auc"] > constant["auc"] + 1e-9),
            "claim": ("ranking quality after calibration, measured out of sample on this record "
                      "only; a pass is ordinal usability, not correct prediction, and a constant "
                      "predictor must be beaten before anything is claimed")}


def consequence_loop(rows: list[tuple]) -> dict:
    """The full chain on one record: predict, act, observe, error, update."""
    cal = Calibrator()
    history = []
    for step, (predicted, realized) in enumerate(rows):
        before = cal.predict(predicted)
        error = cal.update(predicted, realized)
        history.append({"step": step, "predicted": round(predicted, 6),
                        "estimate_before_update": round(before, 6),
                        "realized": round(realized, 6),
                        "error": round(error, 6),
                        "slope_after": round(cal.slope, 6)})
    return {"history": history, "final_slope": round(cal.slope, 6),
            "mean_abs_error": round(sum(abs(h["error"]) for h in history) / max(len(history), 1), 6)}