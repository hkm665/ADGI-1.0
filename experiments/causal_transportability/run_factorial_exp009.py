"""ADGI-CT-EXP-009: factorial nuisance correctness and independent cross-fitting."""
from __future__ import annotations
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np

FOLDS = 5
SCENARIOS = {
    "moderate": {"target_cov": "moderate", "n_source": 2400, "n_target": 2400},
    "severe": {"target_cov": "severe", "n_source": 2400, "n_target": 2400},
    "severe_small_source": {"target_cov": "severe", "n_source": 700, "n_target": 2400},
}

def _cov(kind):
    if kind == "base":
        c = np.full((4, 4), .35); np.fill_diagonal(c, 1.0); return c
    if kind == "moderate":
        c = np.full((4, 4), .45); np.fill_diagonal(c, [1.2, .9, 1.1, .8]); return c
    if kind == "severe":
        c = np.full((4, 4), .30); np.fill_diagonal(c, [1.8, .65, 1.5, .7]); return c
    raise ValueError(kind)

def _basis(x, kind):
    x = np.asarray(x); a, b, c, d = x.T
    linear = np.column_stack([np.ones(len(x)), a, b, c, d])
    if kind == "linear": return linear
    if kind == "quadratic":
        return np.column_stack([linear, a*a, b*b, c*c, d*d, a*b, a*c, a*d, b*c, b*d, c*d])
    raise ValueError(kind)

def _sigmoid_stable(eta):
    eta = np.asarray(eta, dtype=float)
    out = np.empty_like(eta)
    positive = eta >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-eta[positive]))
    exp_eta = np.exp(eta[~positive])
    out[~positive] = exp_eta / (1.0 + exp_eta)
    return out

def _fit_logit(z, y):
    beta = np.zeros(z.shape[1]); penalty = np.eye(z.shape[1]) * 1e-3; penalty[0, 0] = 0
    for _ in range(120):
        p = _sigmoid_stable(z @ beta)
        w = np.maximum(p * (1-p), 1e-8)
        h = z.T @ (w[:, None] * z) + penalty
        g = z.T @ (y-p) - penalty @ beta
        step = np.linalg.solve(h, g); beta += step
        if np.max(np.abs(step)) < 1e-8: break
    return beta

def _fit_outcome(x, a, y, kind):
    z = _basis(x, kind); models = []
    for arm in (0, 1):
        m = a == arm
        if m.sum() <= z.shape[1]: raise np.linalg.LinAlgError("insufficient arm rows")
        penalty = np.eye(z.shape[1]) * 1e-3; penalty[0, 0] = 0
        models.append(np.linalg.solve(z[m].T @ z[m] + penalty, z[m].T @ y[m]))
    return models

def _folds(n, rng, groups=None):
    groups = np.arange(n) if groups is None else np.asarray(groups)
    _, inv = np.unique(groups, return_inverse=True)
    k = int(inv.max()) + 1
    order = rng.permutation(k); group_fold = np.empty(k, dtype=int)
    group_fold[order] = np.arange(k) % FOLDS
    return group_fold[inv]

def _ratio_weights(xs, xt, kind, crossfit, rng, sg=None, tg=None):
    ns, nt = len(xs), len(xt)
    z = _basis(np.vstack([xs, xt]), kind); labels = np.r_[np.zeros(ns), np.ones(nt)]
    # Logistic domain odds are exp(eta) directly. Computing them from eta avoids
    # probability clipping/rounding; overflow is an explicit estimator failure.
    if not crossfit:
        beta = _fit_logit(z, labels)
        eta_source = z[:ns] @ beta
        prior_correction = np.full(ns, ns / nt, dtype=float)
    else:
        fs = _folds(ns, rng, sg); ft = _folds(nt, rng, tg)
        eta_source = np.empty(ns)
        prior_correction = np.empty(ns, dtype=float)
        for k in range(FOLDS):
            train_s, train_t = fs != k, ft != k
            train = np.r_[train_s, train_t]
            test_s = fs == k
            beta = _fit_logit(z[train], labels[train])
            eta_source[test_s] = _basis(xs[test_s], kind) @ beta
            # The domain-classifier posterior odds use the empirical class
            # prior in this fold's training subset, not the full-sample prior.
            prior_correction[test_s] = train_s.sum() / train_t.sum()
    with np.errstate(over="raise", invalid="raise"):
        weights = np.exp(eta_source) * prior_correction
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise FloatingPointError("non-finite or non-positive raw density-ratio weight")
    return weights

def _outcome_predictions(xs, a, y, xt, kind, crossfit, rng, sg=None, tg=None):
    ns, nt = len(xs), len(xt)
    if not crossfit:
        b0, b1 = _fit_outcome(xs, a, y, kind)
        zs, zt = _basis(xs, kind), _basis(xt, kind)
        return zs @ b0, zs @ b1, zt @ b0, zt @ b1
    fs = _folds(ns, rng, sg); ft = _folds(nt, rng, tg)
    m0s, m1s, m0t, m1t = (np.empty(ns), np.empty(ns), np.empty(nt), np.empty(nt))
    for k in range(FOLDS):
        b0, b1 = _fit_outcome(xs[fs != k], a[fs != k], y[fs != k], kind)
        ss, tt = fs == k, ft == k
        zs, zt = _basis(xs[ss], kind), _basis(xt[tt], kind)
        m0s[ss], m1s[ss] = zs @ b0, zs @ b1
        m0t[tt], m1t[tt] = zt @ b0, zt @ b1
    return m0s, m1s, m0t, m1t

def _estimate(xs, a, y, xt, estimator, ratio_kind, outcome_kind, ratio_cf, outcome_cf, rng, sg=None, tg=None):
    w = _ratio_weights(xs, xt, ratio_kind, ratio_cf, rng, sg, tg)
    ess = float(w.sum()**2 / np.sum(w*w)); maxw = float(np.max(w))
    if estimator == "IPW":
        treated = a == 1; control = a == 0
        val = float(np.sum(w[treated]*y[treated])/np.sum(w[treated]) -
                    np.sum(w[control]*y[control])/np.sum(w[control]))
        return val, ess, maxw
    m0s, m1s, m0t, m1t = _outcome_predictions(xs, a, y, xt, outcome_kind, outcome_cf, rng, sg, tg)
    val = float(np.mean(m1t-m0t) + np.mean(w*(a*(y-m1s)/.5 - (1-a)*(y-m0s)/.5)))
    return val, ess, maxw

def _tau(x):
    a, b, c, _ = np.asarray(x).T
    return .18 + .12*a*a + .10*b*b + .14*a*b + .08*c

def _draw(seed, cfg):
    rng = np.random.default_rng(seed)
    xs = rng.multivariate_normal(np.zeros(4), _cov("base"), cfg["n_source"])
    xt = rng.multivariate_normal(np.zeros(4), _cov(cfg["target_cov"]), cfg["n_target"])
    a = rng.binomial(1, .5, len(xs))
    y = 1 + .2*xs[:, 0] - .1*xs[:, 1] + .3*xs[:, 2] + a*_tau(xs) + rng.normal(0, 1, len(xs))
    oracle_rng = np.random.default_rng(900000 + seed % 997)
    oracle = oracle_rng.multivariate_normal(np.zeros(4), _cov(cfg["target_cov"]), 250000)
    return xs, a, y, xt, float(np.mean(_tau(oracle)))

def _one(seed, cfg, estimator, ratio_kind, outcome_kind, ratio_cf, outcome_cf, B, variant_seed, data=None):
    # Reuse the exact same outer-replicate dataset/oracle across factorial cells.
    # This is computationally cheaper and makes paired cell comparisons exact.
    xs, a, y, xt, truth = _draw(seed, cfg) if data is None else data
    rng = np.random.default_rng(variant_seed)
    try:
        est, ess, maxw = _estimate(xs, a, y, xt, estimator, ratio_kind, outcome_kind, ratio_cf, outcome_cf, rng)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        return {"truth": truth, "estimate": None, "bias": None, "raw_ess": None,
                "max_raw_weight": None, "ci": [None, None], "bootstrap_success": 0,
                "bootstrap_failures": B, "point_estimator_success": False}
    br = np.random.default_rng(variant_seed + 7919)
    vals, failures = [], 0
    for _ in range(B):
        si = br.integers(0, len(xs), len(xs)); ti = br.integers(0, len(xt), len(xt))
        try:
            v, _, _ = _estimate(xs[si], a[si], y[si], xt[ti], estimator, ratio_kind, outcome_kind,
                                ratio_cf, outcome_cf, br, si, ti)
            if np.isfinite(v): vals.append(v)
            else: failures += 1
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            failures += 1
    ci = np.quantile(vals, [.025, .975]).tolist() if len(vals) >= max(20, B//2) else [None, None]
    return {"truth": truth, "estimate": est, "bias": est-truth, "raw_ess": ess, "max_raw_weight": maxw,
            "point_estimator_success": True, "ci": ci, "bootstrap_success": len(vals), "bootstrap_failures": failures}

def _variants():
    out = []
    for ratio in ("linear", "quadratic"):
        for rcf in (False, True):
            out.append({"estimator":"IPW", "ratio_model":ratio, "outcome_model":"NOT_USED",
                        "ratio_crossfit":rcf, "outcome_crossfit":False})
            for outcome in ("linear", "quadratic"):
                for ocf in (False, True):
                    out.append({"estimator":"AIPW", "ratio_model":ratio, "outcome_model":outcome,
                                "ratio_crossfit":rcf, "outcome_crossfit":ocf})
    return out

def _summarize_cell(rows, bootstraps):
    """Keep all outer replicates in availability and coverage denominators."""
    point_ok = np.asarray([r["estimate"] is not None for r in rows], dtype=bool)
    errors = np.asarray([r["bias"] if ok else 0.0 for r, ok in zip(rows, point_ok)], dtype=float)
    if np.any(point_ok):
        bias = float(np.mean(errors[point_ok]))
        rmse = float(np.sqrt(np.mean(errors[point_ok] ** 2)))
    else:
        bias = rmse = None
    ess_ok = np.asarray([r["raw_ess"] is not None for r in rows], dtype=bool)
    ess_values = np.asarray([r["raw_ess"] if ok else 0.0 for r, ok in zip(rows, ess_ok)], dtype=float)
    maxw_values = [r["max_raw_weight"] for r in rows if r["max_raw_weight"] is not None]
    valid_ci = np.asarray([point and r["ci"][0] is not None and r["ci"][1] is not None
                           for r, point in zip(rows, point_ok)], dtype=bool)
    covered = np.zeros(len(rows), dtype=bool)
    if np.any(valid_ci):
        for i, (row, valid) in enumerate(zip(rows, valid_ci)):
            if valid:
                covered[i] = row["ci"][0] <= row["truth"] <= row["ci"][1]
        widths = [r["ci"][1] - r["ci"][0] for r, valid in zip(rows, valid_ci) if valid]
        mean_width = float(np.mean(widths))
    else:
        mean_width = None
    return {
        "bias_given_point_success": bias,
        "rmse_given_point_success": rmse,
        "point_estimator_success_rate": float(np.mean(point_ok)),
        # Any unavailable point estimate or interval counts as noncoverage.
        "coverage95_unconditional": float(np.mean(covered)),
        "ci_valid_rate": float(np.mean(valid_ci)),
        "mean_ci_width_valid_only": mean_width,
        "ess_valid_rate": float(np.mean(ess_ok)),
        "median_raw_ess_valid_only": float(np.median(ess_values[ess_ok])) if np.any(ess_ok) else None,
        "max_raw_weight_median_valid_only": float(np.median(maxw_values)) if maxw_values else None,
        "ess_lt_100_rate_valid_only": float(np.mean(ess_values[ess_ok] < 100)) if np.any(ess_ok) else None,
        "bootstrap_success_rate": float(np.mean([r["bootstrap_success"] / bootstraps for r in rows])),
    }

def run(reps=30, bootstraps=30, seed=20261230):
    if reps < 30 or bootstraps < 30: raise ValueError("formal run requires >=30 outer and bootstrap replicates")
    variants = _variants(); scenarios = {}; raw_rows = []
    for sidx, (name, cfg) in enumerate(SCENARIOS.items()):
        cells = {}
        for rep in range(reps):
            data_seed = seed + sidx*100000 + rep
            shared_data = _draw(data_seed, cfg)
            for vidx, v in enumerate(variants):
                fit_seed = seed + sidx*100000 + rep*1000 + vidx*17
                row = _one(data_seed, cfg, v["estimator"], v["ratio_model"], v["outcome_model"],
                           v["ratio_crossfit"], v["outcome_crossfit"], bootstraps, fit_seed,
                           data=shared_data)
                row.update({"scenario":name, "replicate":rep, **v})
                raw_rows.append(row)
                cells_key = f'{v["estimator"]}|{v["ratio_model"]}|{v["outcome_model"]}|Rcf={int(v["ratio_crossfit"])}|Ocf={int(v["outcome_crossfit"])}'
                cells.setdefault(cells_key, []).append(row)
        for v in variants:
            key = f'{v["estimator"]}|{v["ratio_model"]}|{v["outcome_model"]}|Rcf={int(v["ratio_crossfit"])}|Ocf={int(v["outcome_crossfit"])}'
            rows = cells[key]
            cell_summary = _summarize_cell(rows, bootstraps)
            cells[f'{v["estimator"]}|{v["ratio_model"]}|{v["outcome_model"]}|Rcf={int(v["ratio_crossfit"])}|Ocf={int(v["outcome_crossfit"])}'] = cell_summary
        scenarios[name] = {"n_source":cfg["n_source"], "n_target":cfg["n_target"], "cells":cells}
    summary = {"experiment":"ADGI-CT-EXP-009","seed":seed,"outer_replicates":reps,"bootstrap_resamples":bootstraps,
               "folds":FOLDS,"runtime":{"python":sys.version.split()[0],"numpy":np.__version__,"platform":platform.platform()},
               "runner":{"path":str(Path(__file__).resolve()),"sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
               "scenarios":scenarios,
               "interpretation":"Synthetic factorial benchmark. AIPW cells distinguish ratio/outcome nuisance correctness; IPW is ratio-dependent. Cross-fitting factors are independent. ESS<100 is benchmark-only."}
    return summary, raw_rows

def main():
    p=argparse.ArgumentParser(); p.add_argument("--replicates",type=int,default=30); p.add_argument("--bootstraps",type=int,default=30)
    p.add_argument("--seed",type=int,default=20261230); p.add_argument("--output",type=Path,default=Path("artifacts/causal_transportability/ct_exp_009_summary.json"))
    p.add_argument("--rows",type=Path,default=Path("artifacts/causal_transportability/ct_exp_009_rows.json"))
    a=p.parse_args(); summary, rows=run(a.replicates,a.bootstraps,a.seed); a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    a.rows.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:{"cells":len(v["cells"])} for k,v in summary["scenarios"].items()},indent=2))
if __name__=="__main__": main()
