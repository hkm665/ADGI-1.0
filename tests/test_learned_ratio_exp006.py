import unittest
import numpy as np
from experiments.causal_transportability.run_learned_ratio_exp006 import _ratio_fit, _features, _group_fold_assignments

class LearnedRatioTests(unittest.TestCase):
    def test_feature_dimension_and_intercept(self):
        z=_features(np.array([0.2,0.8]),4)
        self.assertEqual(z.shape,(2,5))
        np.testing.assert_array_equal(z[:,0],np.ones(2))

    def test_crossfit_ratio_is_finite_positive(self):
        rng=np.random.default_rng(42)
        xs=rng.beta(2,2,300); xt=rng.beta(4,2,300)
        w=_ratio_fit(xs,xt,4,True,rng)
        self.assertEqual(len(w),300)
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertTrue(np.all(w>0))

    def test_bootstrap_duplicate_units_share_density_ratio_fold(self):
        groups=np.array([10,10,10,20,20,30,30,30,40,40])
        fold=_group_fold_assignments(len(groups),np.random.default_rng(99),groups)
        for group in np.unique(groups):
            self.assertEqual(len(np.unique(fold[groups==group])),1)

    def test_ratio_uses_sample_prior_correction(self):
        rng=np.random.default_rng(7)
        xs=rng.beta(2,2,240); xt=rng.beta(4,2,480)
        w=_ratio_fit(xs,xt,4,False,rng)
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertGreater(float(np.mean(w)),0)

if __name__=="__main__": unittest.main()
