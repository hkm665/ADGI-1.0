import unittest
from unittest.mock import patch
import numpy as np
from experiments.causal_transportability.run_factorial_exp009 import (
    _cov, _basis, _folds, _sigmoid_stable, _ratio_weights, _outcome_predictions, _estimate, _one, _summarize_cell, SCENARIOS
)

class FactorialNuisanceTests(unittest.TestCase):
    def test_covariance_matrices_are_positive_definite(self):
        for kind in ("base", "moderate", "severe"):
            self.assertGreater(float(np.linalg.eigvalsh(_cov(kind)).min()), 0.0)

    def test_quadratic_basis_represents_gaussian_log_density_ratio(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(200, 4))
        cs, ct = _cov("base"), _cov("severe")
        q = .5 * (np.linalg.inv(cs) - np.linalg.inv(ct))
        log_ratio = np.array([-.5*np.linalg.slogdet(ct)[1] + .5*np.linalg.slogdet(cs)[1] + v@q@v for v in x])
        z = _basis(x, "quadratic")
        beta, *_ = np.linalg.lstsq(z, log_ratio, rcond=None)
        self.assertLess(float(np.max(np.abs(z@beta-log_ratio))), 1e-9)
        self.assertEqual(_basis(x, "linear").shape[1], 5)

    def test_duplicate_bootstrap_units_stay_in_one_fold(self):
        groups = np.array([1,1,1,2,2,3,3,3,4,4,5,5])
        folds = _folds(len(groups), np.random.default_rng(9), groups)
        for group in np.unique(groups):
            self.assertEqual(len(np.unique(folds[groups == group])), 1)

    def test_stable_sigmoid_handles_extreme_logits_without_clipping(self):
        p = _sigmoid_stable(np.array([-1000.0, -5.0, 0.0, 5.0, 1000.0]))
        self.assertEqual(p[0], 0.0)
        self.assertEqual(p[2], 0.5)
        self.assertEqual(p[-1], 1.0)

    def test_density_ratio_overflow_is_failure_not_silent_clipping(self):
        rng = np.random.default_rng(121)
        xs = rng.normal(size=(20,4)); xt = rng.normal(size=(20,4))
        with patch("experiments.causal_transportability.run_factorial_exp009._fit_logit",
                   return_value=np.array([1000.0,0,0,0,0])):
            with self.assertRaises(FloatingPointError):
                _ratio_weights(xs, xt, "linear", False, rng)

    def test_ratio_crossfit_weights_are_positive_and_finite(self):
        rng = np.random.default_rng(12)
        xs = rng.multivariate_normal(np.zeros(4), _cov("base"), 500)
        xt = rng.multivariate_normal(np.zeros(4), _cov("severe"), 500)
        w = _ratio_weights(xs, xt, "quadratic", True, rng)
        self.assertEqual(len(w), len(xs))
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertTrue(np.all(w > 0))


    def test_crossfit_density_ratio_uses_each_training_fold_prior(self):
        ns, nt, seed = 23, 41, 771
        xs = np.zeros((ns,4)); xt = np.zeros((nt,4))
        expected_rng = np.random.default_rng(seed)
        fs = _folds(ns, expected_rng)
        ft = _folds(nt, expected_rng)
        expected = np.empty(ns)
        for k in range(5):
            expected[fs == k] = np.sum(fs != k) / np.sum(ft != k)
        with patch("experiments.causal_transportability.run_factorial_exp009._fit_logit",
                   return_value=np.zeros(5)):
            weights = _ratio_weights(xs, xt, "linear", True, np.random.default_rng(seed))
        np.testing.assert_allclose(weights, expected, rtol=0, atol=1e-12)
        self.assertGreater(float(np.ptp(expected)), 0.0)

    def test_outcome_crossfit_returns_out_of_fold_predictions(self):
        rng = np.random.default_rng(13)
        xs = rng.multivariate_normal(np.zeros(4), _cov("base"), 800)
        xt = rng.multivariate_normal(np.zeros(4), _cov("severe"), 300)
        a = rng.binomial(1, .5, len(xs))
        y = 1 + .2*xs[:,0] + a*(.18 + .12*xs[:,0]**2) + rng.normal(size=len(xs))
        pred = _outcome_predictions(xs, a, y, xt, "quadratic", True, rng)
        self.assertEqual([len(pred[0]),len(pred[1]),len(pred[2]),len(pred[3])],[800,800,300,300])
        self.assertTrue(all(np.all(np.isfinite(v)) for v in pred))

    def test_ratio_and_outcome_crossfit_flags_are_independent(self):
        rng = np.random.default_rng(14)
        xs = rng.normal(size=(100,4)); xt = rng.normal(size=(80,4))
        a = rng.binomial(1,.5,100); y = rng.normal(size=100)
        for rcf in (False, True):
            for ocf in (False, True):
                with patch("experiments.causal_transportability.run_factorial_exp009._ratio_weights", return_value=np.ones(100)) as rw, \
                     patch("experiments.causal_transportability.run_factorial_exp009._outcome_predictions",
                           return_value=(np.zeros(100),np.ones(100),np.zeros(80),np.ones(80))) as op:
                    _estimate(xs,a,y,xt,"AIPW","linear","quadratic",rcf,ocf,rng)
                    self.assertEqual(rw.call_args.args[3], rcf)
                    self.assertEqual(op.call_args.args[5], ocf)

    def test_one_reuses_supplied_outer_replicate_data(self):
        xs = np.zeros((20,4)); xt = np.zeros((15,4)); a = np.tile([0,1],10); y = np.zeros(20)
        data = (xs,a,y,xt,.25)
        with patch("experiments.causal_transportability.run_factorial_exp009._draw",
                   side_effect=AssertionError("shared replicate data must be reused")):
            with patch("experiments.causal_transportability.run_factorial_exp009._estimate",
                       return_value=(.3,12.,1.5)):
                result = _one(17, SCENARIOS["moderate"], "IPW", "linear", "NOT_USED",
                              False, False, 30, 71, data=data)
        self.assertAlmostEqual(result["truth"], .25)
        self.assertAlmostEqual(result["estimate"], .3)


    def test_unavailable_bootstrap_intervals_count_as_noncoverage(self):
        rows = [
            {"bias":0.0,"truth":0.0,"estimate":0.0,"ci":[-1.0,1.0],"raw_ess":100.0,"max_raw_weight":2.0,"bootstrap_success":30},
            {"bias":0.0,"truth":0.0,"estimate":0.0,"ci":[None,None],"raw_ess":80.0,"max_raw_weight":4.0,"bootstrap_success":10},
        ]
        summary = _summarize_cell(rows, 30)
        self.assertEqual(summary["coverage95_unconditional"], 0.5)
        self.assertEqual(summary["ci_valid_rate"], 0.5)
        self.assertAlmostEqual(summary["mean_ci_width_valid_only"], 2.0)
        self.assertAlmostEqual(summary["bootstrap_success_rate"], 2/3)

    def test_all_unavailable_intervals_produce_json_safe_null_width(self):
        rows = [{"bias":0.2,"truth":0.0,"estimate":0.2,"ci":[None,None],"raw_ess":10.0,"max_raw_weight":20.0,"bootstrap_success":0} for _ in range(3)]
        summary = _summarize_cell(rows, 30)
        self.assertEqual(summary["coverage95_unconditional"], 0.0)
        self.assertEqual(summary["ci_valid_rate"], 0.0)
        self.assertIsNone(summary["mean_ci_width_valid_only"])


    def test_point_estimator_failure_is_retained_as_outer_replicate(self):
        data = (np.zeros((20,4)), np.tile([0,1],10), np.zeros(20), np.zeros((15,4)), .25)
        with patch("experiments.causal_transportability.run_factorial_exp009._estimate",
                   side_effect=FloatingPointError("raw ratio overflow")):
            result = _one(17, SCENARIOS["moderate"], "IPW", "linear", "NOT_USED",
                          False, False, 30, 71, data=data)
        self.assertIsNone(result["estimate"])
        self.assertFalse(result["point_estimator_success"])
        self.assertEqual(result["bootstrap_failures"], 30)

    def test_point_failure_counts_against_unconditional_coverage(self):
        rows = [
            {"bias":0.0,"truth":0.0,"estimate":0.0,"ci":[-1.0,1.0],"raw_ess":100.0,
             "max_raw_weight":2.0,"bootstrap_success":30},
            {"bias":None,"truth":0.0,"estimate":None,"ci":[None,None],"raw_ess":None,
             "max_raw_weight":None,"bootstrap_success":0},
        ]
        summary = _summarize_cell(rows, 30)
        self.assertEqual(summary["point_estimator_success_rate"], 0.5)
        self.assertEqual(summary["coverage95_unconditional"], 0.5)
        self.assertEqual(summary["ess_valid_rate"], 0.5)

    def test_bootstrap_preserves_estimator_and_both_fit_modes(self):
        for rcf in (False, True):
            for ocf in (False, True):
                with patch("experiments.causal_transportability.run_factorial_exp009._estimate",
                           return_value=(.2,100.,2.)) as estimator:
                    _one(17, SCENARIOS["moderate"], "AIPW", "linear", "quadratic", rcf, ocf, 30, 71)
                    self.assertEqual(estimator.call_count, 31)
                    for call in estimator.call_args_list:
                        self.assertEqual(call.args[7], rcf)
                        self.assertEqual(call.args[8], ocf)

if __name__ == "__main__":
    unittest.main()
